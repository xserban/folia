# Electrical activation of the heart

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm11-electrical-activation/ · Version 0.19 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liu and Cherry 2015, 1. Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture describes the electrical wave that starts each heartbeat. It explains how one cell responds to a stimulus, why the wave has a constant speed, where it starts, which model is sufficient for which question, and how a wave can circle. Lecture 1 is enough to follow this lecture. The pull of the muscle that follows the wave is the subject of Lecture 7, and the mesh and time step for the wave that of Lecture 10. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

Before the heart contracts, an electrical wave runs through its muscle. It has to reach every part of the two ventricles within a fraction of a second, because the parts should pull together. The muscle alone would be slow. In the left ventricle of our adult, a wave that starts at one tip of the chamber and moves with 0.6 m/s needs at least 166 ms to reach the opposite end of the inner surface. The heart is much faster than its muscle alone could be [Liu and Cherry 2015, 1. Introduction], because a network of special fibres distributes the wave first.

> **Calculation.** From one tip of the full chamber to the other: Half of a circle with the inner radius of 31.7 mm: π × 31.7 = 99.6 mm; At 0.6 m/s, which is 0.6 mm per ms: 99.6 ÷ 0.6 = 166 ms

This lecture follows the wave from one cell to the whole ventricle. It asks how a cell answers a stimulus, what sets the speed of the wave, where the wave starts, which model of it is sufficient for which question, and how a wave can come back and excite the same muscle again. The result needed most often is a map of *arrival times*: the time at which the wave reaches each place. In Lecture 7 this time starts the pull of the muscle fibres.

**Running example.** The left ventricle of our made-up adult holds 134 mL when it is full, as calculated in Lecture 3 §4. Its wall contains 140 mL of muscle, a value of our choice. For estimates by hand it is a sphere with an inner radius of 31.7 mm and a wall of 8.5 mm. The electrical values are assumed for this lecture: the wave runs with 0.6 m/s along the muscle fibres and with 3 m/s in the network, and tissue that has just been excited needs 250 ms before it can carry a new wave.

> **Calculation.** Sphere of our adult when full: Inner radius: (3 × 134 ÷ 4π)^(1/3) = 3.17 cm; Outer radius with 134 + 140 = 274 mL: 4.03 cm, so the wall is 8.5 mm, with unrounded radii

A convenient unit is used throughout: 1 m/s is 1 mm per ms.

**Outline.** §1 describes one cell, with its threshold and its slow recovery. §2 connects cells and derives the speed of the front. §3 turns to the network that starts the wave. §4 goes from the full equations to a map of arrival times and asks what is lost at each step. §5 examines a wave that circles, and tests with a small model of our own when a simple rule for it holds.

**To remember.** The mechanical question of the next lectures needs one result from this one: the time at which each part of the muscle starts to contract. The speed of the wave and the places where it starts decide this.

## Background

**In short.** At rest, the inside of a heart cell has a lower voltage than the outside. Excitation is a sudden rise of this voltage, followed by a slow return. Neighbouring cells are connected, so that a rise in one cell raises the voltage in the next.

**The voltage of a cell.** The membrane of a cell separates charges. The voltage of the inside minus that of the outside is the *transmembrane potential* $V$. In this lecture “voltage” always means this difference. At rest it is about −80 mV [Sali 2016, thesis, Section 1.1 Functioning of the heart], and during the excitation it rises to about 20 mV. The values depend on the part of the heart and the species, among others [Sali 2016, thesis, Section 1.1 Functioning of the heart]. Two models of human ventricle cells, compared in §1, rest at −89 and −85 mV [Ten Tusscher and Tomek model comparison 2025, Ion currents and action potential morphology] and rise to about 33 and 41 mV.

**Currents.** Charged atoms, called ions, pass the membrane through channels that open and close. The sum of these currents changes $V$. How strongly it does so depends on the *capacitance* of the membrane, the charge that is needed for a change of one volt.

**Connection between cells.** Channels between neighbouring cells, called *gap junctions*, let ions pass from one cell to the next. The voltage therefore spreads through the tissue, in the same way in which heat spreads through a solid. Such spreading is called *diffusion*, and its strength is given by a diffusion coefficient $D$ in mm²/ms. Diffusion alone would smooth out every signal over a short distance. The wave survives because each cell renews it.

**Fibres.** Heart muscle cells are long and lie in fibres. Because of their form and their parallel order, the excitation runs faster along the cells than in the other directions [Sali 2016, thesis, Section 1.1 Functioning of the heart]. A property that depends on the direction is called *anisotropic*. In the wall of the ventricle the direction of the fibres turns from the inner to the outer surface, which is described in Lecture 7.

**Parts of the heart.** The two *atria* are the smaller chambers that fill the ventricles. The *septum* is the wall between the two ventricles. A *scar* is tissue that has replaced dead muscle, for example after the blockage of a coronary artery, an *infarction*.

**Signals from outside.** The *electrocardiogram*, or ECG, records small voltages on the skin. The sharp deflection that belongs to the excitation of the ventricles is the *QRS complex*. In a hospital, a thin wire inside the heart can record where and when the wave passes. The result is an *electroanatomical map*.

**To remember.** A wave in the heart transports a state and not a substance. Each cell passes the excitation on and supplies the energy for it anew.

## 1. One cell

**In short.** A heart cell ignores a small stimulus and answers a larger one with a complete signal of its own. The strength of the stimulus hardly changes this signal. Afterwards the cell needs time to recover. A stimulus that comes too early finds no response or a shortened one. Two equations are enough to describe this behaviour. Models with many ionic currents are needed when a drug, calcium, or a change in one channel is the question.

### A threshold and a slow recovery

A small push on the voltage of a resting cell fades. A push beyond a *threshold* opens channels, and the currents through them drive the voltage up on their own. It remains high for a few hundred milliseconds and then returns to rest. This sequence is the action potential. A system with a stable state of rest and such a threshold is called *excitable*.

During and shortly after the action potential the cell is refractory: a further push has little or no effect. We call the time until a new wave can pass the *recovery time* $T_r$. Two properties of the wave follow from it. A second wave cannot follow immediately behind the first. Two waves that meet head-on both end, because each runs into tissue that the other has just excited.

### Two equations

The simplest description has a wave of excitation followed by a region that cannot be excited [Herrero Martin et al. 2022, 2.1. Biophysical Models of Cardiac Electrophysiology], and it needs at least two quantities [Herrero Martin et al. 2022, 2.1. Biophysical Models of Cardiac Electrophysiology]. The first is the voltage, scaled to $v = 0$ at rest and $v = 1$ at the peak. The scale is $V = 100\,v - 80$ in mV [Syomin et al. 2021, Electrophysiology and mechano-electrical feedback]. The second, $w$, describes the recovery. It rises slowly after the voltage has risen and pulls the voltage down again:

$$
\frac{\mathrm dv}{\mathrm dt} = k\,v\,(v-v_\text{th})(1-v) - \frac{v\,w}{\tau} .
$$

The first term contains the threshold $v_\text{th}$. Below it the term is negative, and $v$ returns to 0. Above it the term is positive, and $v$ rises towards 1. The rate $k$ says how fast this happens. The second term is the effect of the recovery, with a time $\tau$. The equation for $w$ stands in the first box below. Together the two equations form the *Aliev–Panfilov model*. With a published set of constants the threshold is 0.1 [Syomin et al. 2021, Electrophysiology and mechano-electrical feedback, ‘The list of the model parameters’], which corresponds to −70 mV, and the rate is 0.62 per ms.

**Figure 1.** **A push below the threshold fades, and a second push soon after the first gives a shorter signal.** The voltage $v$ (teal) and the recovery $w$ (ochre) of one cell after two equal pushes, marked by triangles. *Try:* lower the size of the pushes to 0.09, and then return to 0.30 and move the second push from 440 to 380 and to 340 ms. *Simplified:* two equations with one published set of constants, and one cell without neighbours.

A push to 0.09 fades. A push to 0.15 and one to 0.30 both lead to a signal that reaches 0.99. It lasts 330 ms after the smaller push and 350 ms after the larger one. Doubling the push thus changes the signal little.

A second push of 0.30 after 440 ms starts a signal of only 193 ms, 55% of the first (Figure 1). The voltage had returned to rest about 90 ms before, but the recovery had not. A cell that is excited at short intervals therefore answers with shorter signals. Whether it answers at all also depends on the strength of the push: 380 ms after the first one, a push of 0.30 starts a new signal, whereas one of 0.20 fades. The shorter signals become important in §5. All numbers of this paragraph and the previous one come from our own calculation with the two equations.

**To remember.** The state of a cell is not given by its voltage alone. Two cells with the same resting voltage can answer the same push differently, because one of them was excited a short time ago.

### Models with many currents

The constants of the simple model reproduce the form of the signal, and they stand for no single channel. An ionic model replaces the two terms by the sum of the currents that were measured in cells. It also follows the state of the channels and the concentrations of the ions, among them calcium, which starts the contraction. One such model of human ventricle cells rests on data from more than 100 healthy human hearts [O’Hara et al. 2011, ¶12].

More detail does not mean that two models agree. One group compared two ionic models of human ventricle cells. Their action potentials lasted 306 and 272 ms [Ten Tusscher and Tomek model comparison 2025, Ion currents and action potential morphology]. In simulated sheets of tissue, a circling wave stayed in place with one model [Ten Tusscher and Tomek model comparison 2025, Reentry dynamics in the TT2 model]. With the other it changed its form and place with the time step of the calculation [Ten Tusscher and Tomek model comparison 2025, Reentry dynamics in the Tomek model], and in some runs it broke into several waves [Ten Tusscher and Tomek model comparison 2025, Reentry dynamics in the Tomek model]. The authors add that the edge of the sheet may have contributed [Ten Tusscher and Tomek model comparison 2025, Reentry dynamics in the Tomek model] to this behaviour, so that not all of the difference must come from the cells. All of these are results of simulations.

| Question                                               | Smallest model of the cell that can answer it    |
|:-------------------------------------------------------|:-------------------------------------------------|
| When does the wave arrive, in tissue at rest?          | No model of the cell. A speed is sufficient (§4) |
| Does a second wave pass, and does a wave circle?       | Two quantities, voltage and recovery             |
| What does a drug that blocks one channel do?           | An ionic model that contains this channel        |
| How strongly does the muscle pull after an early beat? | An ionic model with calcium (see Lecture 7 §5)   |

Choice of the cell model (our summary).

**To remember.** Choose the model of the cell by the question. If the form of the recovery decides the answer, repeat the simulation with a second model before trusting it.

The recovery equation and its constants

The second equation of the model is

$$
\frac{\mathrm dw}{\mathrm dt} = \frac{1}{\tau}\Big(\varepsilon_0 + \frac{\mu_1 w}{\mu_2 + v}\Big)\big[-w - k\tau\,v\,(v - v_\text{th} - 1)\big] .
$$

For a constant voltage $v$ between 0 and 1, the bracket drives $w$ towards the positive value $k\tau\,v\,(1 + v_\text{th} - v)$. The factor before it is small as long as $w$ is small, so the recovery begins slowly and then accelerates. When $v$ has returned to 0, $w$ decays, and the rest of it shortens the next signal.

The constants are $v_\text{th} = 0.1$, $k\tau = 8$, $\varepsilon_0 = 0.01$, $\mu_1 = 0.2$, $\mu_2 = 0.3$, and $\tau = 12.9$ ms [Syomin et al. 2021, Electrophysiology and mechano-electrical feedback, ‘The list of the model parameters’]. Hence $k = 8 \div 12.9 = 0.62$ per ms. The model goes back to Aliev and Panfilov, whose paper we could not read. A later paper calls it a model of the ventricle of dogs [Herrero Martin et al. 2022, 2.1. Biophysical Models of Cardiac Electrophysiology].

**To remember.** The constant $\tau$ sets the time scale of the whole signal. With $k\tau$ fixed, a change of $\tau$ makes the rise and the recovery faster or slower together.

## 2. A front that travels

**In short.** Excited cells raise the voltage of their neighbours above the threshold. The excitation therefore moves as a front with a constant speed, which grows with the square root of the diffusion coefficient. With conductivities from a widely used test case, we calculate that the front moves 2.75 times as fast along the fibres as across them. Speeds measured in patients have a similar size and scatter widely.

### The simplest front

Consider a strip of tissue that is excited on the left and at rest on the right. The voltage spreads from left to right by diffusion. Where it passes the threshold, the currents of the cell take over and lift it to 1. This place then raises its own right neighbour. During the short rise the recovery has not yet begun, so that $w = 0$ and one equation is sufficient:

$$
\frac{\partial v}{\partial t} = \frac{\partial}{\partial x}\Big(D\,\frac{\partial v}{\partial x}\Big) + k\,v\,(v-v_\text{th})(1-v) .
$$

It has an exact solution, a front that keeps its form and moves with the speed

$$
\vartheta = \sqrt{\frac{k D}{2}}\,(1 - 2 v_\text{th}) .
$$

The second box below derives it. Three statements can be read from the formula.

- **The speed grows with the square root of $D$.** If the response of the cells stays the same, doubling the speed requires four times the diffusion coefficient.
- **It grows with the square root of the rate $k$** at which the cells respond. Cells whose fast channels are partly blocked or not yet recovered carry a slower wave.
- **A lower threshold makes the wave faster.** At a threshold of one half the front stands still. Above this value it moves backwards, and the excited region shrinks.

### Along and across the fibres

The conductivity of the tissue says how easily a current flows through it. A comparison of eleven programs, which Lecture 10 §4 uses for the mesh, gives conductivities inside and outside the cells [Niederer et al. 2011, Table 3]. From them follow $D = 0.095$ mm²/ms along the fibres and 0.0126 mm²/ms across them. The rate $k$ is chosen so that the front moves with 0.6 m/s along the fibres. This requires 11.8 per ms. The same equation then gives 0.22 m/s across the fibres.

> **Calculation.** Diffusion coefficients: Along: 0.17 × 0.62 ÷ (0.17 + 0.62) = 0.1334 S/m, divided by 140 per mm × 0.01 µF/mm² = 0.095 mm²/ms; Across: 0.019 × 0.24 ÷ (0.019 + 0.24) = 0.0176 S/m, in the same way 0.0126 mm²/ms

> **Calculation.** Speed of the front: Along: √(11.8 × 0.095 ÷ 2) × (1 − 2 × 0.1) = 0.60 mm/ms = 0.60 m/s; Across: √(11.8 × 0.0126 ÷ 2) × 0.8 = 0.22 m/s; Ratio: √(0.0953 ÷ 0.0126) = 2.75

In our adult the wave crosses the 8.5 mm of the full wall in 39 ms, because the fibres lie parallel to the surface and the way through the wall is a way across them. Along the fibres it covers the same distance in 14 ms.

> **Calculation.** Time through 8.5 mm of wall: Across the fibres: 8.5 ÷ 0.218 = 39 ms; The same distance along the fibres: 8.5 ÷ 0.6 = 14 ms

The front also has a thickness. In this example the voltage rises from 10 to 90% over 0.56 mm along the fibres and over only 0.20 mm across them. A simulation needs a mesh that is clearly finer than this, or its front runs with a wrong speed. The direction across the fibres is affected first.

A wave that starts at one point is close to an ellipse, because its speed depends on the direction. Figure 2 shows it in a flat sheet.

**Figure 2.** **The wave spreads as an ellipse that is stretched along the fibres.** A model that knows only two speeds gives the same form and arrives somewhat too early. A sheet of 80 × 40 mm with horizontal fibres, started in a small region at the left edge. Left: the excited part (teal) and the front of the eikonal model of §4 (magenta). Right: lines of equal arrival time in both models. *Try:* move the time to 100 ms and compare the fronts, then go to 400 ms and watch the tissue return to rest. *Simplified:* straight fibres in one direction, and a front that is about twenty times wider than the 0.56 mm of the text (first box below), which exaggerates the difference between the two models.

### What has been measured

The speed of 0.6 m/s is an assumption, and it can be compared with measurements in people. In one hospital, conduction speeds were calculated from maps of the inner surface of the left ventricle during the normal rhythm [Aronis et al. 2020, Study Participants]. The study included eleven patients [Aronis et al. 2020, Patient Characteristics], five of them without a visible scar.

| Tissue, inner surface of the left ventricle | Median speed                                           | Range of 90% of the values                                     |
|:--------------------------------------------|:-------------------------------------------------------|:---------------------------------------------------------------|
| 5 patients without a scar                   | 0.65 m/s [Aronis et al. 2020, Patient Characteristics] | 0.09 to 1.98 m/s [Aronis et al. 2020, Patient Characteristics] |
| 6 patients with a scar after an infarction  | 0.41 m/s [Aronis et al. 2020, Patient Characteristics] | 0.09 to 2.17 m/s [Aronis et al. 2020, Patient Characteristics] |

Speeds from maps in patients. The patients without a scar were treated for a disturbed rhythm as well and are not a healthy group.

In the patients with a scar, the speed fell from 0.5 to 0.3 m/s [Aronis et al. 2020, CV slowing is proportional to LGE intensity on CMR in patients with ICM] from the quarter of the points with the least to the quarter with the most scar in the image. Muscle without a visible scar had similar speeds in both groups [Aronis et al. 2020, CV of non-fibrotic myocardium is similar between patients with ICM and controls]. The lower median of the second row therefore probably comes from the scar and not from all muscle of these patients.

These values support the size of the assumed 0.6 m/s, but they do not confirm it. The method compares arrival times at the corners of triangles with a typical edge of 10.6 mm [Aronis et al. 2020, Patient Characteristics]. At the median speed the wave needs only 16 ms for this distance, so that small errors in the times change the result noticeably. The direction of the fibres was not separated, and beneath the inner surface lies the fast network of §3, which can raise the apparent speed. A value of 2 m/s in this table is therefore no proof that muscle conducts so fast.

> **Calculation.** Time between two corners of a triangle: 10.6 mm ÷ 0.65 mm/ms = 16 ms; An error of 2 ms in one of the two times is 12% of it

Models are no independent confirmation either. In the ionic model built on human data, the wave runs with 0.45 m/s at one beat per second and with 0.70 m/s after a rest [O’Hara et al. 2011, ¶42]. But its fast current was adjusted with the help of the speed [O’Hara et al. 2011, ¶42]. The authors find the higher value consistent with measurements in human hearts without heart failure [O’Hara et al. 2011, ¶42], which we could not read. The speed is thus partly an input of this model.

**To remember.** A conduction speed belongs to a direction, to a state of the tissue, and to a method of measurement. If a simulation reports a realistic speed, ask whether the conductivity or a channel was adjusted to reach it.

Two ways to reach the measured speed, and why the figures use the wrong one

The cell of §1 with the diffusion coefficient of the test case gives a front that is four times too slow. One can raise either $D$ or $k$ until the speed is 0.6 m/s.

| Setting                 | $D$ (mm²/ms) | $k$ (per ms) | Speed    | Thickness of the front | Duration of the rise |
|:------------------------|:-----------------|:-----------------|:---------|:-----------------------|:---------------------|
| Constants of §1         | 0.095            | 0.62             | 0.14 m/s | 2.4 mm                 | 17.7 ms              |
| $D$ raised 19 times | 1.81             | 0.62             | 0.60 m/s | 10.6 mm                | 17.7 ms              |
| $k$ raised 19 times | 0.095            | 11.8             | 0.60 m/s | 0.56 mm                | 0.9 ms               |

Front of the simple equation, along the fibres (ours). The thickness is the distance over which the voltage rises from 10 to 90%.

In tissue, the front is thin. A thesis gives a size in the order of millimetres [Sali 2016, thesis, Section 4.1 The need for coupling]. A paper on simulations gives about 0.1 mm [Pezzuto et al. 2017, 4.2. Sources of differences between models] along the fibres and less across them. Neither names a measurement. The third row lies between the two values, and Lecture 10 §4 uses this setting. With the full cell, however, a rate raised 19 times would also change the plateau and the recovery. An ionic model solves the conflict with a separate fast current for the rise.

The figures of this lecture include the recovery and use the second row. The speed and the recovery of the wave are then those of the model of §1 with a speed of 0.6 m/s. Its front is about twenty times wider than in the third row, which matters near a small stimulus and wherever the front is strongly curved.

**To remember.** The right speed can be reached with a wrong front. A model with a front that is too wide is suitable for arrival times only where the front is nearly straight. It is unsuitable near a small stimulus, where it delays the wave (most of the 17 ms in Figure 2), and at a narrow gap in a scar.

Derivation of the speed

Look for a solution that keeps its form, $v(x,t) = U(z)$ with $z = x - \vartheta t$. The equation becomes $-\vartheta U' = D U'' + k\,U(U - v_\text{th})(1-U)$. Suppose that the slope depends on the voltage as $U' = -b\,U(1-U)$ with a constant $b$. Then $U'' = b^2\,U(1-U)(1-2U)$. Insert both and divide by $U(1-U)$:

$$
\vartheta b = D b^2 (1 - 2U) + k\,(U - v_\text{th}) .
$$

This must hold for every $U$. The terms with $U$ give $2Db^2 = k$, that is $b = \sqrt{k/2D}$. The remaining terms give $\vartheta b = Db^2 - k v_\text{th} = k\,(\tfrac12 - v_\text{th})$, and division by $b$ gives the speed in the text.

The form of the front is $U = 1/(1 + e^{b z})$. It rises from 10 to 90% over the length $2\ln 9 / b = 4.4\sqrt{2D/k}$. A direction with a smaller $D$ thus has a slower and also a thinner front.

**To remember.** Speed and thickness both grow with $\sqrt D$, and they react in opposite ways to the rate $k$.

## 3. Where the wave starts

**In short.** A network of fast fibres beneath the inner surface carries the wave to many places of both ventricles at almost the same time. The muscle then only has to conduct it through the wall. In our adult, by an estimate with assumed speeds, this shortens the activation from at least 166 ms to about 72 ms. The network cannot be imaged in a living heart, so that models draw one by rules or replace it by a fast layer.

### The conduction network

In a normal beat the wave enters the ventricles at one place only. The *atrioventricular node* is the only place where the excitation can pass from the atria to the ventricles [Precision medicine in human heart modeling, Motivation]. From there a bundle leads into the septum and branches into the *Purkinje network*, which lies directly under the inner surface [Precision medicine in human heart modeling, Motivation]. Its fibres conduct with 1.5 to 4 m/s, against 0.3 to 0.5 m/s in muscle, according to the introduction of a thesis [Coupling data measured in operating theatre with patient-spe, Section 1.1.1 Electrical activation of the myocardium], which names neither a measurement nor a species for these values. Our assumed 0.6 m/s along the fibres lies above this range for muscle and near the median of 0.65 m/s in §2.

The network passes the wave to the muscle at its ends, called *junctions*. From each junction a wave spreads into the wall, and neighbouring waves meet and merge. The activation thus runs mainly from the inner to the outer surface.

In our adult, the network needs 33 ms to carry the wave from one tip of the chamber to the other at an assumed 3 m/s. The way through the wall takes 39 ms. If the junctions lie close together, the whole ventricle is active after about 72 ms. Without the network, the same muscle needs at least 166 ms, even if the wave could run along fibres all the way.

> **Calculation.** Activation with the network: Over the inner surface: 99.6 mm ÷ 3 mm/ms = 33 ms; Through the wall, across the fibres: 39 ms; Together 72 ms

The estimate leaves out the delay at the junctions and the winding course of the fibres. It also shows which value matters. At 1.5 to 4 m/s the way over the inner surface takes 66 to 25 ms. The 39 ms through the wall come from the muscle and remain the same.

> **Calculation.** Over the inner surface at the two ends of the range: 99.6 ÷ 1.5 = 66 ms and 99.6 ÷ 4 = 25 ms

For comparison, one study constructed a single simulated case with a last activation at 161 ms [Naghavi et al. 2026, Application case: CRT patient simulation], to represent a heart in which the left branch of the network is blocked. The heart shape and the values differ from ours, so that this supports only the size of our number.

### How models replace the network

There is no method that images these cells in a living heart [Precision medicine in human heart modeling, Discussion]. Models use one or more of four substitutes.

1.  **A network drawn by rules.** One model of the human heart lets a random tree grow over the inner surface, with 1,868 branches and 1,046 ends [Precision medicine in human heart modeling, Simulation]. Without a fast system, the same group writes, a simulation cannot reproduce the sharp QRS complex [Precision medicine in human heart modeling, Discussion].
2.  **A network traced from a dissected heart.** One group traced the stained fibres by hand on photographs [Liu and Cherry 2015, 2.1.1. Purkinje Network Photographs] of a left and a right ventricle of dogs [Liu and Cherry 2015, 2.1.1. Purkinje Network Photographs] and laid them over models of a rabbit and a dog heart. Small fibres may be missing [Liu and Cherry 2015, 3.3. Limitations], and in the right ventricle some connections were cut during the dissection [Liu and Cherry 2015, 2.1.1. Purkinje Network Photographs]. In the rabbit model, four shifts of the network by about 1 mm changed the total activation time by no more than about 5 ms [Liu and Cherry 2015, 3.3. Limitations]. The differences were most noticeable near the junctions and on the inner surface [Liu and Cherry 2015, 3.3. Limitations].
3.  **A fast layer.** The inner layer of the wall receives a higher speed that imitates the network [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy].
4.  **Start points with start times.** The model is given the places and times at which the wave enters the muscle. The study just cited combines such points with its fast layer, and its parameters were adjusted until a measured map and ECG are reproduced [Pezzuto et al. 2017, 2.5. Model geometries]. The learned models of this kind belong to the lecture “Electrical activation and arrhythmia” of the series on physics-informed learning.

### When the details of the network matter

For the normal direction of the wave, the fine connections of an invented network probably change the result little, if its main branches and its ends are right. In a simulation of one human pair of ventricles without disease, the small connections between the fibres near the ends of the network were removed, while the main branches and the junctions stayed the same [Bayer et al. 2025, Introduction]. The total activation time of the muscle grew by 1 ms [Bayer et al. 2025, Anterograde activation, ‘TABLE 1’]. When the wave was started in the muscle and entered the network from its ends, the same change cost 11 ms [Bayer et al. 2025, Retrograde activation].

In the same simulation, the fine connections also changed how long a circling wave lasted (box below). Such waves are the subject of §5.

**To remember.** For arrival times in a normal beat, the places and times at which the wave enters the muscle matter more than the fine branches. If the wave runs backwards into the network or circles, the branches become part of the path and may no longer be invented freely.

The network and circling waves in one simulated heart

Whether a circling wave could be started by a single early stimulus hardly depended on the fine connections [Bayer et al. 2025, Results]. How long such a wave lasted did depend on them. After a start by a series of fast stimuli, the wave lasted for all 20 s that were observed with the connections [Bayer et al. 2025, Arrhythmia maintenance], less than 9 s without them, and less than 4 s without any network [Bayer et al. 2025, Arrhythmia maintenance]. The authors had made the network prone to such waves on purpose [Bayer et al. 2025, Limitations]. The result is one simulated heart, and it says nothing about a treatment.

**To remember.** Whether a circling wave starts and how long it lasts are two questions. In this simulation the fine connections mattered for the second and hardly for the first.

## 4. From two voltages to arrival times

**In short.** The full model calculates the voltage inside and outside the cells. As long as no current is applied outside the cells, one voltage is enough, with an error that is small for the conductivities of our test case. If only the arrival times count, a map of speeds with the places and times of the start replaces the voltage. This last model needs far less computing time, and it cannot describe tissue that is still recovering.

### Three models of the same wave

**Two voltages.** The tissue is described as two spaces that both fill the whole volume [Sali 2016, thesis, Section 2.1 The Monodomain Model], the inside of all cells and the outside. Each has its own voltage and its own conductivities along and across the fibres. Current that leaves one space through the membranes enters the other. In a normal beat it runs forward inside the cells and returns outside them. A current from an electrode or an electric shock is different, because it enters the outside space only. This description with two spaces is the bidomain model. Its second equation contains no rate of change and has to be solved for the whole tissue at each time step. One estimate for a heartbeat is a million core-seconds [Pezzuto et al. 2017, 1. Introduction], or 280 core-hours, hours of work of one processor core .

> **Calculation.** Computing time of one heartbeat: 1,000,000 core-seconds ÷ 3,600 = 278 core-hours

**One voltage.** If the voltage outside always follows the voltage across the membrane in a fixed proportion, only the latter remains. The result is the monodomain model, the equation of §2 with the recovery of §1:

$$
\frac{\partial v}{\partial t} = \nabla\cdot(\mathbf D\,\nabla v) + k\,v\,(v-v_\text{th})(1-v) - \frac{v\,w}{\tau} ,
$$

or with an ionic model in place of the last two terms. The symbol $\mathbf D$ stands for the diffusion coefficients along and across the fibres at each place.

**Arrival times.** A thin front moves at every place with the speed that belongs to its direction there. Let $t_a$ be the arrival time. In tissue with the same speed $\vartheta$ in all directions, neighbouring lines of equal time that are 1 ms apart lie $\vartheta$ times 1 ms from each other. This is the eikonal equation:

$$
\vartheta\,\lvert\nabla t_a\rvert = 1 .
$$

With fibres, $\vartheta$ depends on the direction of the front (first box below). The equation needs the start points, their times, the fibre directions, and two speeds.

### From two voltages to one

The step is exact under two conditions. The conductivities inside and outside have the same ratio of along to across [Pezzuto et al. 2017, 2.1. Reference model], and no current is applied outside the cells or leaves the tissue at its edges. The first condition is not fulfilled in heart muscle. In the test case of §2 the ratio is 8.9 inside and 2.6 outside.

> **Calculation.** Ratio along to across: Inside: 0.17 ÷ 0.019 = 8.9; Outside: 0.62 ÷ 0.24 = 2.6

The step is nevertheless a good approximation. The monodomain model is described as a very good approximation even then [Pezzuto et al. 2017, 2.1. Reference model]. For a straight front in uniform tissue we can check this. The speed is right along and across the fibres. In between it is too low, with the conductivities of the test case by 2.2% at most, for a front that moves at 65° to the fibres (our calculation). With other conductivities the error can be larger. It reaches 11% in a constructed example with 0.2 S/m along and 0.02 S/m across the fibres inside, and 0.2 S/m in all directions outside.

The second condition is the more important one. The simplification is accurate if no current is injected outside the cells [Pagani et al. 2017, 2. A parametrized monodomain model for cardiac electrophysiology]. For stimulation by an electrode and for defibrillation [Scholars Academic Journal of Biosciences (SAJB), CONCLUSION], an electric shock that ends a chaotic rhythm, the bidomain model is the usual choice.

### From one voltage to arrival times

The eikonal model treats the front as a surface without thickness. It drops everything behind the front. The arrival time varies much more slowly in space than the voltage, and the equation contains no time steps. A mesh of 1 mm in place of 0.1 mm [Pezzuto et al. 2017, 1. Introduction] is therefore possible.

For the block of the eleven programs, 20 × 7 × 3 mm, the calculation can be done by hand and compared with the monodomain model. The wave starts in a cube of 1.5 mm at one corner. With the speeds of 0.61 and 0.22 m/s that follow from another study’s constant, the opposite corner is reached after

$$
t_a = \sqrt{\Big(\frac{18.5}{0.61}\Big)^2 + \Big(\frac{5.5}{0.22}\Big)^2 + \Big(\frac{1.5}{0.22}\Big)^2}\ \text{ms} = 40\ \text{ms} .
$$

Three of the eleven programs were also run on a finer mesh of 0.05 mm, and they point to a value between 42.5 and 43 ms [Niederer et al. 2011, (a). Converging simulations]. The simple calculation is 6 to 7% early. It leaves out the start of the wave and the curvature of its front, and its constant was found with another model of the cell.

> **Calculation.** Arrival at the far corner: Remaining distances: 20 − 1.5, 7 − 1.5, and 3 − 1.5 mm. Speeds: 19.61 × √(0.1334 ÷ 140) = 0.605 and 19.61 × √(0.0176 ÷ 140) = 0.220 mm/ms; √((18.5 ÷ 0.605)² + (5.5 ÷ 0.220)² + (1.5 ÷ 0.220)²) = 40 ms; Against 42.5 and 43 ms: 6 and 7% early

The group that proposed this constant compared both models in more detail, with its own method. In a slab of tissue, the arrival times differed by less than 2 ms at 95% of the points [Pezzuto et al. 2017, 3.2. Comparison to bidomain with a tissue slab]. The other comparison concerns the hearts of six patients [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy]. All of them were ill and candidates for a pacemaker treatment that makes the ventricles contract together [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy], and in all six models the left branch of the network was assumed to be blocked [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy]. The difference was below 10 ms at 90% of the points [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy], on average. In one of the six hearts, the mesh of 1 mm reproduced a thin bundle of muscle poorly, so that the activation ended earlier than in the monodomain model [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy]. The authors attribute most of the difference between the two models to numerical errors [Pezzuto et al. 2017, 4.2. Sources of differences between models] in both calculations, and they add that the causes are hard to separate [Pezzuto et al. 2017, 4.2. Sources of differences between models].

### Comparison with a map in one patient

These are comparisons of a model with a model. For one of the six patients the same study also gives the difference from a map that was recorded inside the heart. The arrival times of the monodomain model were off by 11 ± 8 ms, those of the eikonal model by 14 ± 8 ms [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy].

This does not show that the models predict the activation of a patient to within 11 or 14 ms. The conductivities of each patient had been adjusted to the measured ECG and to the recorded sequence of activation [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy]. The adjustment was made with the monodomain model [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy], which may explain a part of its smaller difference. The eikonal model has two further values that had to be adjusted, the start times and the constant of the speed. The start times were shifted to imitate the delay in the monodomain model [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy]. In the slab of tissue the constant came from the monodomain model as well. To what it was adjusted for the patients is not stated. The two numbers describe how well adjusted models reproduce a map, in one patient and not in a healthy heart. One adjusted case does not show which of the two models is closer to a map in general.

**To remember.** Before a difference between a model and a measured map is read as an error of prediction, ask whether the map was used to adjust the model. A test needs a second map, for example one with the heart stimulated at another place.

### What arrival times leave out

The eikonal model gives no form of the front [Sali 2016, thesis, Section 4.1 The need for coupling] and assumes that the wave runs into tissue at rest [Sali 2016, thesis, Section 2.2 The Eikonal Model]. At a scar, where the voltage spreads without being renewed, it cannot be used alone [Sali 2016, thesis, Section 4.1 The need for coupling]. Partly recovered tissue is outside its reach, and circling waves are very difficult [Pezzuto et al. 2017, 4.1. Appropriateness of the eikonal model]. Extended versions exist for some of these cases.

| Question                                                      | Sufficient model                                                            | Reason                               |
|:--------------------------------------------------------------|:----------------------------------------------------------------------------|:-------------------------------------|
| When does each part of a healthy ventricle start to contract? | eikonal                                                                     | tissue ahead of the wave is at rest  |
| What does the ECG look like while the ventricles recover?     | monodomain with an ionic model                                              | needs the voltage behind the front   |
| Does a wave pass through a narrow gap in a scar?              | monodomain, with a front of the right thickness and a mesh that resolves it | the thickness of the front decides   |
| Does a wave circle?                                           | monodomain, compared with a second model of the cell                        | the recovery decides                 |
| What does an electric shock do?                               | bidomain                                                                    | current is applied outside the cells |

Choice of the tissue model (our summary of the sources in this section).

**To remember.** Choose the simplest model that contains the reason for the event in question. For the time at which a healthy heart contracts, arrival times are enough. As soon as the wave can meet tissue that has not recovered, the voltage and the recovery are needed.

The equations of the reduction

Let $\mathbf K_i$ and $\mathbf K_e$ be the conductivities inside and outside, $\phi_e$ the voltage outside, $\chi$ the area of membrane in a unit volume of tissue, $C_m$ the capacitance of a unit area of membrane, and $I_\text{ion}$ the current through it.

| Model      | Equation             |
|:-----------|:---------------------|
| Bidomain   | $\chi\,(C_m\,\partial_t V + I_\text{ion}) = \nabla\cdot\big(\mathbf K_i\nabla(V+\phi_e)\big)$, and $\nabla\cdot\big((\mathbf K_i+\mathbf K_e)\nabla\phi_e\big) = -\nabla\cdot(\mathbf K_i\nabla V)$ |
| Monodomain | $\chi\,(C_m\,\partial_t V + I_\text{ion}) = \nabla\cdot(\mathbf K_m\nabla V)$              |
| Eikonal    | $\dfrac{\alpha^2}{\chi}\;\nabla t_a\cdot\mathbf K_m\nabla t_a = 1$              |

The three models. Each row keeps less of the voltage than the row above.

**To one voltage.** Assume $\mathbf K_e = q\,\mathbf K_i$ with one number $q$. The second equation of the bidomain model is then solved by $\phi_e = -V/(1+q)$, if the edges are insulated. Inserted in the first equation, this gives

$$
\mathbf K_m = \frac{q}{1+q}\,\mathbf K_i = \mathbf K_i\,(\mathbf K_i+\mathbf K_e)^{-1}\,\mathbf K_e .
$$

This is the rule for two resistors in series. The current flows forward in one space and returns in the other. Division by $\chi C_m$ gives $\mathbf D = \mathbf K_m/(\chi C_m)$, which was used in §2.

**To arrival times.** By §2 the speed grows with the square root of the conductivity. In the direction $\mathbf n$ it is $\vartheta(\mathbf n) = \alpha\sqrt{\mathbf n\cdot\mathbf K_m\mathbf n/\chi}$, where the constant $\alpha$ contains the response of the membrane. For the simple equation $\alpha = (1-2v_\text{th})\sqrt{k/2C_m}$. The gradient of $t_a$ points in the direction $\mathbf n$ and has the length $1/\vartheta$, which gives the last row of the table. The calculation in the text uses $\alpha = 1.961$ cm ms⁻¹ mS⁻¹ᐟ² [Pezzuto et al. 2017, 3.2. Comparison to bidomain with a tissue slab], found by the authors with an ionic model on a line.

**One warning about $\chi$.** The test case uses 140 per mm, and the study with the constant $\alpha$ 100 per mm [Pezzuto et al. 2017, 3.2. Comparison to bidomain with a tissue slab]. Conductivity and $\chi$ belong together, because only their ratio determines the speed. A value of $\chi$ from one paper must not be combined with the conductivities of another without a new check of the speed.

**To remember.** Each step removes a quantity and adds a condition: first the voltage outside, then the voltage itself.

Curved fronts

At a front that bulges forward, each excited cell has to supply more resting neighbours than at a straight one. The front is slower there. For a front with the radius $\varrho$ the speed falls by about $D/\varrho$ in a flat sheet and by $2D/\varrho$ for a sphere, if $D$ is the same in all directions and the front is thin compared with $\varrho$. This is standard knowledge, for which we cite no source.

The length $D/\vartheta$ measures the effect. With the conductivities of the test case it is 0.16 mm, much smaller than most distances in the heart. In Figure 2 it is 3.0 mm, because the diffusion coefficient was raised. The point that lies 60 mm along the fibres is reached there after 104 ms, against 87 ms in the eikonal model. Most of this delay comes from the curvature near the start, and in tissue it would be much smaller.

> **Calculation.** Length that measures the effect of curvature: Conductivities of the block: 0.095 ÷ 0.6 = 0.16 mm; Raised for the figures: 1.81 ÷ 0.6 = 3.0 mm

If the radius falls to about $D/\vartheta$, the speed falls to zero. A stimulated region that is too small therefore starts no wave.

**To remember.** Curvature matters at the start of a wave, at the exit of a narrow channel, and around the tip of a turning wave. Elsewhere in a large heart it can usually be left out.

## 5. A wave that circles

**In short.** A wave can return to its starting point and excite it again if it runs in one direction only and the way around takes longer than the recovery of the tissue. In our small model, this rule predicts the shortest ring for a new wave in tissue at rest to about 12%, for stimulated pieces of 10 to 40 mm. The recovery time depends on the rhythm. A value measured after a rest is too long for tissue that was excited at a fast rate, and for a wave that is already circling. In a large sheet a wave can turn around its own end. There is then no given path to which the rule could be applied.

### A rule for a ring

In a normal beat the wave ends by itself. All of the muscle is excited, and nothing is left that could be excited. Under some conditions, however, a part of the wave finds a way back to muscle that has recovered. This is called *re-entry*. The heart then no longer follows its natural pacemaker. In the ventricles the result is a fast rhythm called *ventricular tachycardia*. When it is caused by a scar, it is in most cases such a circling wave [Nishimura and Tung 2025, 1. Introduction].

Two conditions are needed. The wave must be blocked in one direction, because two waves that run around a ring in opposite directions meet and end. And the tissue at the starting point must have recovered when the wave returns. On a ring of length $L$ in uniform tissue, the second condition is

$$
L > \vartheta\,T_r .
$$

The product $\vartheta T_r$ is the length of the tissue behind the front that has not yet recovered. It is often called the *wavelength*. It is not the wavelength of the pressure pulse in Lecture 1 §5.

In our adult this length is 0.6 m/s × 250 ms = 150 mm along the fibres and 54 mm across them. The way around the inner surface of the full chamber is 199 mm. Even for a wave that follows the fibres all the way, where the recovering piece is longest, this path would be long enough by the rule. A normal beat nevertheless does not circle, because the network starts the wave in many places at once and no direction is blocked. The length of the path is only one of the two conditions.

> **Calculation.** Length of tissue that is still recovering: Along the fibres: 0.6 mm/ms × 250 ms = 150 mm; Across: 0.218 × 250 = 54 mm, with the unrounded speed

> **Calculation.** Around the inner surface of the full chamber: 2 × 3.14 × 31.7 mm = 199 mm

The rule also shows why slow conduction favours circling waves. A lower speed shortens $\vartheta T_r$, so that the wave fits on a shorter path. If a path consists of two parts with different speeds, the times add up, and the condition becomes $L_1/\vartheta_1 + L_2/\vartheta_2 > T_r$. The lecture “Electrical activation and arrhythmia” of the series on physics-informed learning applies this to a channel in a scar.

### Our test with the simple model

We test the rule with the two equations of §1 on a closed ring. The diffusion coefficient is raised so that a single wave moves with 0.6 m/s (first box of §2).

First, speed and recovery were calculated on a straight strip and without a ring. The front moves with 0.591 m/s on the mesh used. A second strong stimulus sends a wave along the strip if it comes at least 387 ms after the first. Because the tissue was at rest before the first stimulus, we call this value the recovery time after a rest. By the rule, the shortest ring has 229 mm. A single wave was then started in one direction on rings of different length.

> **Calculation.** Shortest ring by the rule: 0.591 mm/ms × 387 ms = 229 mm

| Test                                                            | Shortest ring in the simulation       | Prediction by the rule, with the recovery time after a rest |
|:----------------------------------------------------------------|:--------------------------------------|:------------------------------------------------------------|
| Wave started in resting tissue                                  | 230 mm                                | 229 mm                                                      |
| The same, with a strip of 30 mm in which the speed is a quarter | about 135 mm                          | 139 mm                                                      |
| Wave that is already circling, ring shortened step by step      | about 130 mm                          | 229 mm                                                      |
| Flat sheet of 120 × 120 mm without a ring                       | no path given, the wave keeps turning | none                                                        |

Our simulations with one simple model of the cell. The ratios of the lengths do not depend on the assumed speed, if everything is scaled with it (last box).

**The rule holds for the start.** The first row agrees almost exactly, but this is partly chance. The simulation excites 20 mm of the ring at once. If it excites 10 to 40 mm, the shortest ring has 219 to 256 mm, so the rule is right to about 12% in this range. With 60 mm the shortest ring has 277 mm, 21% more than the rule asks for. With the slow strip, the rule asks for about 4 mm too much.

> **Calculation.** Rule with a slow strip: 30 mm at 0.148 mm/ms: 203 ms. The rest needs 387 − 203 = 184 ms; At 0.591 mm/ms this is 109 mm, so the ring has 139 mm

**The recovery time has to belong to the rhythm.** If the tissue was excited eight times at intervals of 600 or 400 ms before the new wave is started, the shortest ring has only 186 or 158 mm. On the strip, the recovery time falls to 314 or 270 ms after such a series. With these values the rule gives 186 or 160 mm and holds again, whereas the 387 ms after a rest would ask for 229 mm.

**With the recovery time after a rest, the rule fails for a wave that is already circling.** We let a wave circle on a ring of 240 mm and then removed 10 mm of the ring at a time. The wave survived down to 130 mm, 57% of the length that a new wave needs. One turn then took about 270 ms, clearly less than the 387 ms of the measured recovery. The reason was visible in Figure 1. A cell that is excited at short intervals gives shorter signals and recovers earlier. At the same time the front runs into tissue that is only partly recovered, and its speed fell from 0.59 to 0.48 m/s. Both changes shorten the product $\vartheta T_r$.

> **Calculation.** Shortened ring against the rule: 130 ÷ 230 = 0.57; One turn: 130 mm ÷ 0.48 mm/ms = 271 ms, against 387 ms

**Figure 3.** **In our model, a wave started in tissue at rest needs a ring of 230 mm, but a wave that is already circling survives on much shorter rings.** Left: the voltage along the ring, cut open and laid flat, with time running downwards. A wave that keeps circling draws slanted bands without end. Right: the ring at the time of the magenta line. *Try:* shorten the ring to 220 mm, where the new wave ends. Then choose the wave that was circling before, and shorten the ring until this one ends as well. The picture covers 1.5 seconds, and at 120 mm the wave ends shortly after them. *Simplified:* uniform tissue, one simple model of the cell, a new wave that is always started by exciting 20 mm, and a front that is much wider than in the heart.

**In a sheet no path is given.** We stimulated a square sheet at its left edge and, 400 ms later, a quarter of it once more. The second wave could not enter the part that had not yet recovered. It broke, and its free end curled into a *spiral wave*. This wave turned around its own end for the 4 seconds of the simulation, with one turn in about 335 ms. There was no scar and no hole, and the time of one turn was shorter than the recovery time after a rest. The rule for the ring cannot be applied, because the wave itself chooses the path. In a sheet that was too small, the wave ended (last box).

**To remember.** Path length against speed times recovery time is a rule for starting a wave on a given path in uniform tissue. Use it with the recovery time at the rate at which the tissue was excited before. A value measured after a rest does not exclude a circling wave. In our model, a path that was too short by this value still carried a wave after a fast rhythm, and also one that circled already.

### What other simulations and patients show

**In a published simulation, the shortest wavelength produced the most circling waves only in the thinnest tissue.** A model of a thin piece of the atrial wall contained a region in which many connections between the cells were cut at random, as in fine scarring. Three states of the cells were compared, with products of speed and duration of the signal [Alonso et al. 2016, Excitability and level of remodeling] that became smaller step by step. In a single layer of cells, the state with the shortest product had the highest probability [Alonso et al. 2016, The probability of reentry depends on the thickness]. In a piece of 0.5 mm thickness, a circling wave arose in up to 90% of the runs, in the middle state [Alonso et al. 2016, The probability of reentry depends on the thickness]. In thicker pieces with 20 layers of cells, the state with the shortest product produced none [Alonso et al. 2016, The probability of reentry depends on the thickness]. Close to the point where the tissue stops conducting, whether a wave gets through depends on the connections, and an average speed does not describe this.

**In patients the outer part of the path set the pace.** A review reports measurements during 54 tachycardias from scars [Nishimura and Tung 2025, 3. VT Circuit Analysis Using High-Density Mapping]. The size of the narrow channel in the scar, the *isthmus*, was not related to the time of one turn. This time was determined mainly by the speed in the outer part of the loop [Nishimura and Tung 2025, 3. VT Circuit Analysis Using High-Density Mapping]. The path is also seldom flat. Of 83 mapped circuits, only 17% stayed within one surface of the wall [Nishimura and Tung 2025, 4. 3D Structural Insights Into Scar-Related VT Circuits]. A map of the inner surface alone then misses a part of the path, and the length $L$ in the rule is unknown.

**The border of the channel is not always a fixed wall.** The review calls the question debated. Some studies, a part of them in animals, suggest a border that exists only during the fast rhythm [Nishimura and Tung 2025, 5. Mechanism of VT Isthmus Boundaries], and others suggest a fixed block [Nishimura and Tung 2025, 5. Mechanism of VT Isthmus Boundaries]. In the first case the path belongs to the wave and cannot be read from an image of the scar.

A model of a patient’s circling wave should therefore be checked in three respects.

1.  It contains the recovery at the rate of the fast rhythm, and not only after a rest.
2.  Its result remains when the model of the cell or the time step is changed. §1 gave an example in which it did not.
3.  The path is known in all three dimensions.

**To remember.** A simulation in which a wave circles shows that this is possible with the chosen tissue and cells. A simulation in which none circles does not show the opposite. It depends on the stimuli that were tried and on the state from which they started.

How the ring was calculated

The ring has cells of 1 mm, a time step of 0.1 ms, and the constants of §1 with $D = 1.81$ mm²/ms. To start a wave in one direction, 20 mm are excited, and the 40 mm behind them receive a high recovery variable, so that they cannot be excited at first. A wave counts as sustained if it still runs after 4 seconds.

- **Shortest ring for a new wave.** 229 mm fails and 230 mm succeeds. With cells of 0.5 mm the limit lies between 230 and 232 mm, and the front moves with 0.594 m/s. The length of the piece that is excited at the start matters more: 219 mm with 10 mm, 244 mm with 30 mm, and 256 mm with 40 mm.
- **Slow strip.** The front in the strip is four times thinner and needs smaller cells. The limit is 129 mm with cells of 1 mm, 134 mm with 0.5 mm, and 135 mm with 0.25 mm. The rule gives 139 mm. It assumes that the speed changes abruptly at the ends of the strip and that nothing else changes there.
- **Recovery time.** It was found by halving the interval between two stimuli at the end of a strip of 260 mm. The second wave has to pass a point at 200 mm. Cells of 1 and of 0.5 mm give the same value. The 387 ms belong to a strong second stimulus, which lifts 20 mm of the strip to the peak. If it raises the voltage by only 0.2, the limit is 422 ms.
- **After a fast rhythm.** The whole ring was excited eight times at intervals of 600 or 400 ms. The new wave was started one interval after the last excitation. The strip received nine stimuli at these intervals before the one that was tested.
- **Other speeds.** The speed grows with the square root of the diffusion coefficient. If the slow strip, the stimulated piece, the blocked piece behind it, and the cells are lengthened in proportion to the speed, the first three lengths of the table and the products $\vartheta T_r$ grow in the same proportion.
- **Shortened ring.** After every 1,000 ms, 10 mm were removed at the place where the tissue changed least. At 130 mm the wave still ran after 10 further seconds. At 120 mm it ended after about 2 seconds. With smaller steps of 2 mm the limit was similar, at 118 and 120 mm with cells of 1 and 0.5 mm, observed for 2 seconds each.
- **Sheet.** Cells of 1 mm, the same $D$ in both directions, second stimulus after 400 ms. With a second stimulus after 340 to 380 ms the wave ended, and after 400 to 440 ms it turned. With the stimulus after 400 ms, the wave kept turning for the 3 seconds observed on 80 × 80 mm, and it ended on 60 × 60 mm.

The numbers belong to this model of the cell. Another one shortens its recovery by a different amount at a fast rate, and the second limit shifts accordingly.

**To remember.** The size of the gap between the two limits, 230 and 130 mm, belongs to our model. That there is a gap follows from the shorter recovery and the slower front at a fast rate.

## 6. Summary

**In short.** A cell has a threshold and a slow recovery. Coupled cells carry a front whose speed grows with the square root of the diffusion coefficient. A fast network starts this front in many places at once. For the arrival times in healthy tissue, a map of speeds with the places and times of the start is enough. Circling waves need the voltage and the recovery, and the rule of path length against speed times recovery time covers only the start on a given path, with the recovery time that belongs to the rhythm before it.

- **One cell.** Two equations reproduce the threshold, the signal, and the recovery. After a first signal of 350 ms, a second push after 440 ms gave one of 193 ms (our calculation).
- **The front.** The speed is $\sqrt{kD/2}\,(1-2v_\text{th})$. With the conductivities of a test case and a chosen rate it is 0.60 m/s along and 0.22 m/s across the fibres (our calculation). In maps of eleven patients, the median was 0.65 m/s without and 0.41 m/s with a scar, with a wide scatter.
- **The start.** The left ventricle of our adult is active after about 72 ms with the network, and after 166 ms at the earliest without it (our estimate). The network of a living heart cannot be imaged. In one simulation its fine connections changed a normal activation by 1 ms, and an activation in the reverse direction by 11 ms.
- **The models.** With the conductivities of the test case, the step from two voltages to one costs at most 2.2% of the speed of a straight front (our calculation). The step to arrival times was 6 to 7% early in a block of tissue, in our calculation by hand with a constant from another study. In one patient the two simpler models differed from a map by 11 ± 8 and 14 ± 8 ms, after an adjustment that had used the recorded sequence. This patient was ill, and the left branch of the network was assumed to be blocked.
- **The circling wave.** In our model, the rule $L > \vartheta T_r$ predicted the shortest ring for a new wave in tissue at rest to about 12%: 229 mm, against 219 to 256 mm for stimulated pieces of 10 to 40 mm. After a fast rhythm a new wave needed only 158 mm, because the recovery was shorter. A wave that was circling already survived on 130 mm, and in a large enough sheet a wave circled without a given path.

|                                   | Two voltages (bidomain)                                                                                 | One voltage (monodomain)                                                                                                                | Arrival times (eikonal)                                                                                                    |
|:----------------------------------|:--------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------|
| **What does it calculate?**       | Voltage inside and outside the cells at every place and moment                                          | Voltage across the membrane at every place and moment                                                                                   | Time at which the wave arrives at each place                                                                               |
| **What does it leave out?**       | Single cells and the gaps between them                                                                  | The different ratios of along to across inside and outside the cells, currents that leave the tissue at its edges, and applied currents | Voltage, recovery, and the thickness of the front                                                                          |
| **Which data does it need?**      | Conductivities inside and outside, fibre directions, a model of the cell, places and times of the start | One conductivity along and one across, fibre directions, a model of the cell, places and times of the start                             | Two speeds, fibre directions, places and times of the start                                                                |
| **When is a simpler one enough?** | If no current is applied outside: one voltage                                                           | If only arrival times in tissue at rest are asked for, away from scars and narrow gaps: eikonal                                         | If only the total duration is asked for, and the longest path and its speeds are known: distance divided by speed, by hand |

The four questions of the series for the three models of the tissue.

## 7. Open questions

- **How fast does the wave run in a healthy human heart, along and across the fibres?** The maps that we read come from patients with a disturbed rhythm, cover the inner surface, and do not separate the directions.
- **Where does the network of a given person deliver the wave?** Without an image it has to be inferred from the ECG or a map. Several networks can fit the same recording equally well, and it is open how often this changes a clinical answer.
- **How far does a model that was adjusted to one activation predict another?** For this a second map of the same patient is needed, with another place of stimulation. In the papers that we hold, we found no such test for a comparison of the three models.
- **How does the recovery of human tissue shorten at a fast rate, and near a scar?** The length of a sustained circling wave depends on it. Two ionic models of the same human cells already give different circling waves.

## 8. Check yourself

**Explain**

1.  Why does a wave in the heart not become weaker with the distance, although the voltage spreads by diffusion?
2.  A wave starts at one point of a ring and runs in both directions. Why does it not circle, even if the ring is very long?

**Estimate**

3.  A scar lowers the diffusion coefficient to one quarter and leaves the cells unchanged. How fast is the wave along the fibres, and how long does it take for 30 mm?
4.  In our adult, a wave passes a channel of 30 mm with 0.15 m/s. How long must the rest of the path be, at 0.6 m/s, so that the wave can circle by the rule? Use the recovery time of 250 ms.
5.  The network of a ventricle is blocked, and the wave starts at one place of the inner surface. By about which factor is the activation of our adult prolonged by these values?

**Diagnose**

6.  A simulation of a ventricle shows the right arrival times on the inner surface, but the wave reaches the outer surface twice as late as expected. The mesh has a spacing of 0.4 mm. What do you suspect first?
7.  A paper reports that its eikonal model agrees with the maps of ten patients within 10 ms. What do you look for in the methods?
8.  A model of a patient’s scar contains a path of 100 mm. The authors multiply a speed of 0.5 m/s by a recovery time of 300 ms, measured at rest, and conclude that no wave can circle there. What do you object?

**Decide**

9.  You need the start of the contraction for each part of a healthy ventricle, for many hearts. Which model do you take, and which inputs do you check most carefully?
10. A colleague wants to use the same model to test whether a fast rhythm can arise near a scar. What do you advise?

**Research**

11. Design a test that shows whether a model of a patient’s activation predicts more than the map to which it was adjusted.

Answers

1.  Each cell that passes the threshold produces its own complete signal. Diffusion only has to bring the next cell to the threshold (§1, §2).
2.  The two waves meet on the opposite side. Each runs into tissue that the other has just excited, and both end. A block in one direction is needed (§5).
3.  The speed grows with the square root of the diffusion coefficient, so it is halved to 0.3 m/s. The 30 mm take 100 ms in place of 50 ms (§2).
4.  The channel takes 30 ÷ 0.15 = 200 ms. The rest has to take more than 50 ms, which is 30 mm at 0.6 m/s. The whole path then has only 60 mm. This is the length for the start of a wave, and one that circles already may need less (§5).
5.  The activation takes about 72 ms with the network and at least 166 ms without it, a factor of about 2.3 by these values. Both times are too short: the 166 ms leave out the parts of the path across the fibres, and the 72 ms the delay at the junctions and the winding course of the network. The factor also depends on the assumed speed of the network. At 1.5 m/s the activation with it takes 66 + 39 = 105 ms, and the factor is 1.6 (§3).
6.  The mesh. The way to the outer surface runs across the fibres, where the front is thinnest, 0.20 mm in the example of §2. A mesh of 0.4 mm cannot resolve it, and in many programs the front is then too slow in this direction (see Lecture 10 §4). A conductivity across the fibres that is too small would look the same, and a run with a finer mesh separates the two causes (§2).
7.  Whether the same maps were used to adjust the start points, the start times, or the speeds. If so, the 10 ms describe the quality of the adjustment. Also the number of points, the surface that was mapped, and the scatter in the map itself (§4).
8.  The product is 150 mm, longer than the path. With a recovery time measured at rest, the rule applies only to a wave that starts in uniform, rested tissue. At a fast rate the recovery is shorter, a slow part near the scar shortens the necessary path, and the path in three dimensions may be longer than the one in the image. The conclusion does not follow (§5).
9.  An eikonal model with a fast layer or start points for the network. The start points and times come first, because they shift the whole map, then the speed across the fibres, which sets the time through the wall, and the directions of the fibres (§3, §4).
10. A model with voltage and recovery is needed, with a mesh that resolves the front across the fibres. The result should be repeated with a second model of the cell, with several stimuli, and with several starting states. A run without a circling wave does not show that none is possible (§4, §5).
11. One possibility: record two maps in the same heart, one during the normal rhythm and one while the heart is stimulated from another place. Adjust the model to the first only, write down its prediction of the second, and then compare. The difference should be judged against two values: the difference between two maps that were recorded under the same condition, and the difference that a simple model with one speed for the whole ventricle reaches after the same adjustment. Only if the model beats the simple one by more than the scatter of the maps has it learned something about this heart. The second stimulus should lie far from the network, so that the speed in the muscle counts (§4).

## 9. Limits of the evidence

**In short.** Little in this lecture was measured in people: conduction speeds in eleven patients, one map in one patient, and the reports of a review on tachycardias from scars. The conductivities come from a test case for programs. The estimates for the ventricle and the test on the ring are our own calculations with simple models.

- **The adult.** The speed along the fibres, the speed of the network, and the recovery time are assumed. The speed across the fibres follows from the conductivities of the test case. A sphere has no septum and no right ventricle.
- **The cell.** The model with two equations has one published set of constants. Its signal of 350 ms is longer than those of the two human models quoted in §1, 306 and 272 ms. Its recovery time of 387 ms is longer than the 250 ms that we assume for the adult.
- **The measured speeds.** They come from one hospital, six patients with and five without a scar, all treated for a disturbed rhythm. The method assumes a straight front between the corners of triangles of about 10 mm.
- **The network.** Its speed comes from the introduction of a thesis, without a measurement. The comparisons with and without fine branches are simulations of a single heart. On the duration of one circling wave, the paper contradicts itself: 20 s in one passage and 11.2 s in the others. For the duration we quote only the series with fast stimulation, for which the passages agree.
- **The accuracy of the models.** The numbers come from the authors of one of the methods, for six patients and with adjusted values. All six were ill, and the left branch of the network was assumed to be blocked. A comparison for the normal activation of a healthy heart is missing here.
- **The circling wave.** Our test uses one model of the cell, a front that is too wide, and uniform tissue. It shows that the rule can fail in both directions, if it is used with the recovery time after a rest. A new wave can need a longer ring than the rule asks for. A wave after a fast rhythm, or one that circles already, can manage with a shorter one. The lengths do not apply to a heart.

Table of evidence

The table lists the main published results on which the lecture rests, with the kind of evidence. Further published numbers carry their source where they stand in the text.

| Result                                                                                                 | Source                                                  | Kind of evidence                                 | Cases                                                     |
|:-------------------------------------------------------------------------------------------------------|:--------------------------------------------------------|:-------------------------------------------------|:----------------------------------------------------------|
| Constants of the simple cell                                                                           | Syomin et al. 2021                                      | chosen for a simulation                          | none                                                      |
| 306 and 272 ms, different circling waves                                                               | comparison of two human cell models, 2025               | simulation                                       | none                                                      |
| 0.45 and 0.70 m/s                                                                                      | O’Hara et al. 2011                                      | simulation, fast current adjusted with the speed | cell data from more than 100 human hearts                 |
| Conductivities, 42.5 to 43 ms                                                                          | Niederer et al. 2011                                    | comparison of programs                           | 11 programs, 1 block                                      |
| 0.65 and 0.41 m/s                                                                                      | Aronis et al. 2020                                      | maps in patients, looking back                   | 5 and 6 patients                                          |
| 1.5 to 4 m/s in the network                                                                            | thesis                                                  | statement without a source for the value         | not stated                                                |
| 161 ms with a blocked left branch                                                                      | Naghavi et al. 2026                                     | simulation                                       | 1 constructed case                                        |
| Random tree with 1,868 branches                                                                        | Peirlinck et al. 2021                                   | simulation                                       | 1 heart model                                             |
| Traced network, 5 ms                                                                                   | Liu and Cherry 2015                                     | photographs of dissected dog hearts, simulation  | 1 left and 1 right ventricle photographed, 2 heart models |
| 1 and 11 ms. All 20 s observed, less than 9 s, and less than 4 s                                       | Bayer et al. 2025                                       | simulation                                       | 1 human heart shape                                       |
| Below 2 and 10 ms                                                                                      | Pezzuto et al. 2017                                     | model against model, authors’ own method         | 1 slab, 6 patients                                        |
| 11 ± 8 and 14 ± 8 ms                                                                                   | Pezzuto et al. 2017                                     | adjusted model against a recorded map            | 1 patient. The paper does not say what ± means            |
| Outer loop sets the pace, 17% on one surface                                                           | Nishimura and Tung 2025, on studies partly of their own | maps in patients, reported by a review           | 54 tachycardias, 83 circuits                              |
| Up to 90% of runs in the middle state                                                                  | Alonso et al. 2016                                      | simulation, simple cell                          | thin slab                                                 |
| Numbers for our adult, the single cell, the straight front, the block by hand, the ring, and the sheet | ours                                                    | calculation                                      | made-up adult and simple models                           |

**To remember.** Three of these rows contain maps recorded in the hearts of living people. All of these people were patients.

**To remember.** Models of the electrical wave were often compared with other models and seldom with a map that had not been used before. Read an agreement in milliseconds together with the answer to the question which data were used to reach it.

## Further reading

- Pezzuto et al. (2017): the way from two voltages to arrival times and to the ECG, with an open discussion of the errors on both sides (Pezzuto et al. 2017).
- Niederer et al. (2011): one block of tissue and eleven programs, with all values needed to repeat the calculation (Niederer et al. 2011).
- Aronis et al. (2020): how speeds are calculated from a map in a patient (Aronis et al. 2020).
- Liu and Cherry (2015): from photographs of the conduction network to a model (Liu and Cherry 2015).
- Nishimura and Tung (2025): fifty years of maps of circling waves in patients (Nishimura and Tung 2025).
- Alonso et al. (2016): how circling waves arise where many connections between cells are missing (Alonso et al. 2016).
- Related lectures: Lecture 7 §1 for the directions of the fibres and Lecture 7 §5 for the way from the voltage to the pull and back, Lecture 8 §5 for the wave inside a model of the whole heart, and Lecture 10 §4 for the mesh and the time step. In the series on physics-informed learning, “Electrical activation and arrhythmia” treats channels in a scar and learned maps.

## References

- Alonso et al. 2016. Reentry and Ectopic Pacemakers Emerge in a Three-Dimensional Model for a Slab of Cardiac Tissue with Diffuse Microfibrosis near the Percolation Threshold. https://pmc.ncbi.nlm.nih.gov/articles/PMC5119821/
- Aronis et al. 2020. Accurate Conduction Velocity Maps and their Association with Scar Distribution on Magnetic Resonance Imaging in Patients with Post-Infarction Ventricular Tachycardias. https://pmc.ncbi.nlm.nih.gov/articles/PMC7196439/
- Bayer et al. 2025. To reconnect or not reconnect distal Purkinje fibers, that is the question when modeling the Purkinje fiber network. https://pmc.ncbi.nlm.nih.gov/articles/PMC12433980/
- Coupling data measured in operating theatre with patient-spe. Coupling data measured in operating theatre with patient-specific biomechanical model of heart and vessels to augment haemodynamic monitoring of patients undergoing general anaesthesia.. https://hal.science/tel-03501138v1/file/main.pdf
- Herrero Martin et al. 2022. EP-PINNs: Cardiac Electrophysiology Characterisation Using Physics-Informed Neural Networks. https://pmc.ncbi.nlm.nih.gov/articles/PMC8850959/
- Liu and Cherry 2015. Image-Based Structural Modeling of the Cardiac Purkinje Network. https://pmc.ncbi.nlm.nih.gov/articles/PMC4637159/
- Naghavi et al. 2026. Rapid prediction of cardiac activation in the left ventricle with geometric deep learning: a step towards cardiac resynchronization therapy planning. https://pmc.ncbi.nlm.nih.gov/articles/PMC12992576/
- Niederer et al. 2011. Verification of cardiac tissue electrophysiology simulators using an N-version benchmark. https://doi.org/10.1098/rsta.2011.0139
- Nishimura and Tung 2025. Evolution of Human Scar-Related Ventricular Tachycardia Mapping for Exploring Mechanisms of Reentry Circuits. https://pmc.ncbi.nlm.nih.gov/articles/PMC12681017/
- Pagani et al. 2017. MATHICSE Technical Report Nr. 25.2017 November 2017. https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/Report-25.2017_SP_AM_AQ.pdf
- Pezzuto et al. 2017. Evaluation of a Rapid Anisotropic Model for ECG Simulation. https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2017.00265/full
- Precision medicine in human heart modeling. Precision medicine in human heart modeling. https://pmc.ncbi.nlm.nih.gov/articles/PMC8154814/
- Sali 2016, thesis. Coupling of Monodomain and Eikonal Models for Cardiac Electrophysiology. https://opus4.kobv.de/opus4-zib/files/6050/ZR-16-50.pdf
- Scholars Academic Journal of Biosciences (SAJB). Scholars Academic Journal of Biosciences (SAJB). https://saspublishers.com/media/articles/SAJB_37633-639.pdf
- Syomin et al. 2021. Computationally efficient model of myocardial electromechanics for multiscale simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC8297763/
- Ten Tusscher and Tomek model comparison 2025. Comparative analysis of the ten Tusscher and Tomek human ventricular cell models at cellular, tissue, and organ levels: Implications for post‐infarct ventricular tachycardia simulation. https://pmc.ncbi.nlm.nih.gov/articles/PMC12246384/
