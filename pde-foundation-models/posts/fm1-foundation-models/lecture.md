# Pretraining on many physical systems

Source: https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/ · Version 0.27 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Garnier et al. 2025, Section 4 Results and Discussion], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a network is trained once on many simulated physical systems, and asks how many solved cases this saves for a new problem. The lecture opens the series on foundation models. It assumes that you know neural networks and their training, and what a neural operator is (see pn2 in the series on physics-informed networks). It explains the mechanics of the flow where they are needed.*

## Introduction

A neural network can take the place of a flow simulation only after it has been trained, and for this it usually needs examples: cases that a classical solver has already computed, called *solved cases* here. Training on the equation without solved cases is treated in the series on physics-informed networks and in Lecture 2 §4. Solved cases are expensive. In a study of aneurysms that §7 describes, one simulation takes 3 to 4 hours [Garnier et al. 2025, Section 4 Results and Discussion], and a network trained from zero may need hundreds or thousands of them for each new kind of problem.

One proposal is to share this effort between problems. A network is first trained on many simulated systems, for example gas dynamics, waves, and mixing fluids. This first step is called pretraining. The network is then trained further on a small number of solved cases of the new problem, the *target*, which is called fine-tuning. A model that has been trained once on many kinds of physics, for use in many others, is called a foundation model. If the pretraining covered only one kind of physics, this lecture speaks of a pretrained model.

The hope is that much of what the network learned is common to all these systems, so that the target needs fewer solved cases. Whether this is true can be tested directly: the same network is trained once more, with a random start and only the solved cases of the target. It is then *trained from scratch*, and the comparison is called a *control from scratch* here. This lecture collects such comparisons. Many published savings are measured differently, against another and weaker network, and they then mix two effects.

**Running example.** The four lectures of this series use a family of arteries like the carotid artery, with radii of 3 to 5 mm around 4 mm and different flows and viscosities. **The family is made up.** Its members are straight, rigid tubes with round values chosen by us, in Lecture 3 also with a narrowing, and no patient and no dataset stands behind them. A formula gives the flow in each of them, so no network would be needed. The family serves only to explain a mechanism, and it is never used as evidence that pretraining works. Straight tubes also hide what is hardest in patients, the shape of the vessel.

Two statements should be known before the details. In no paper we hold has pretraining on many kinds of physics been shown to help with a patient. And almost all the evidence is simulated, and most of it was measured by the makers of the models.

**The series.** The question of the four lectures is what a model that was trained once on many simulated cases can do for a new patient, what has to be changed, and how we notice that it is wrong. This lecture asks what pretraining saves. Lecture 2 adapts a trained model to a new case, Lecture 3 treats models that generate many possible flow fields, and Lecture 4 combines networks with classical solvers. The networks themselves, called neural operators, are explained in pn2 of the series on physics-informed networks.

**Outline.** §1 asks how a model for many systems finds out which equation it faces. §2 shows with a starting flow why one picture is not enough. §3 explains how many training examples are taken from few simulations. §4 contains the main calculation, the saving against another network and against the same one. §5 collects the cases without a gain and puts all comparisons into one table. §6 asks what the pretraining costs, and §7 turns to studies of living tissue and ends with a sheet for the evaluation of any study of this kind.

**Preparation and a first reading.** Besides neural networks and their training, two things are assumed. The first is what a neural operator is, explained in pn2 §1 of the series on physics-informed networks. The second is how a classical solver obtains a solution on a grid, explained in the background module M2 §1. For a first reading, §1, §2, and §4 are sufficient, together with the [evaluation sheet](#an-evaluation-sheet) at the end of §7. After them you should be able to say what a reported saving was compared with, and which comparison is missing.

**To remember.** When you read that a pretrained model needs fewer examples, ask first: fewer than which network? Only the same network without pretraining shows what the pretraining did. Whether the model is worth using is a second question, and for that it must also beat the best simple rival, for example a small network of another kind.

## 1. The equation behind the data

**In short.** A network that has learned one family of flows always faces the same equation. A foundation model has seen many equations, so with each new input it must find out which one applies. It can be told the equation as a formula, it can be shown solved examples, or it can watch how the system has changed so far. Most of the large models named here use the last way.

A neural operator learns one map, for example from the waveform at the inlet of an artery to the flow inside (see pn2 §1 in the series on physics-informed networks). The equation is the same in all its training cases, so the network never has to ask for it. In a foundation model, the same input can belong to different equations. A picture of a round spot can show a drop of contrast agent carried by the blood, a pulse of pressure that spreads as a wave, or a warm region that slowly cools. The next picture is different in each case.

Such a model therefore needs two things: the present state of the system and some information about its law, including the constants in it, such as the viscosity. It need not name the equation. It is sufficient that the information changes the prediction in the right way, and a good prediction alone does not show that the model has recognised a law.

In the family of arteries, the present state is the velocity profile, the velocity at each distance from the axis. The law consists of the balance of forces, the pressure gradient, the viscosity, and the radius. In the same vessel, the concentration of a contrast agent obeys another law: it is carried along by the flow. A model for both must recognise which quantity it has been given.

### Three ways to provide the equation

Figure 1 shows three ways in which the law can reach the network.

- **As a formula.** The equation is written down and given to the network as a second input, beside the numbers of the present state. PROSE-FD works in this way and combines symbolic information with the data [Liu et al. 2024b, Abstract]. The law must then be known. In its tests it also received ten past states [Liu et al. 2024b, Section 2.2 Problem Setting], so it uses the first and the third way at once.
- **By solved examples.** The network receives a few pairs of input and solution from the same system, together with the new input. The method ICON learns the map from these examples, and none of its weights is changed [Yang et al. 2023a, Abstract]. Someone must have solved the examples first.
- **By past frames.** The network receives the last few states of the system itself, called *frames* here as in a film, and predicts the next one. MPP (McCabe et al. 2023) and Walrus (McCabe et al. 2025) belong to this group. In MPP the constants are deliberately not given, and the model must infer their effect from the history [McCabe et al. 2023, Section 2 Background].

Poseidon, whose results are the main subject of §4, receives a single frame and the time that should pass until the prediction (Herde et al. 2024). This works if the present state contains all that matters, or if the network is fine-tuned afterwards on one system whose constants are always the same or can be seen in the state. §2 shows what happens otherwise.

**Figure 1.** There are three ways to tell a network which equation applies. Each row shows what the network receives besides the present velocity profile of the artery, and the name below it is a model that works in this way. *Try:* select a way and read what must be available before the prediction. *Simplified:* the three ways can be combined, and the drawing does not show the inside of the network.

The ways differ in what has to be available for each prediction, and in whether the network is trained further for a new system. The table adds the way of Poseidon, in which fine-tuning takes the place of a further input.

| How the law reaches the network | Needed for each prediction, beside the present state | Are weights changed for a new system?                    | Example     |
|:--------------------------------|:-----------------------------------------------------|:---------------------------------------------------------|:------------|
| As a formula                    | the written equation                                 | not necessarily                                          | PROSE-FD    |
| By solved examples              | a few solved cases of the same system                | no                                                       | ICON        |
| By past frames                  | the last few states                                  | not necessarily, but for the new systems in §5 they were | MPP, Walrus |
| By fine-tuning                  | the time until the prediction                        | yes, with solved cases of the new system                 | Poseidon    |

The first three supply the information with every prediction. Fine-tuning stores it in the weights, so it has to be repeated when the law or a hidden constant changes.

Most of these models are transformers. For readers from engineering, the idea in short: the field is cut into small patches, each patch becomes a list of numbers, and in every layer each patch collects information from other patches, with weights that depend on their content. Nothing in this construction is specific to one equation, which is why one network can be trained on many.

The name “foundation model” promises more than most of these networks have shown. The authors of MPP themselves wrote that their data were not diverse enough for that name [McCabe et al. 2023, Section 3 Related Work].

**To remember.** For any model that claims to handle many systems, ask from where it learns the equation of your case. If neither a formula, nor examples, nor past frames are provided, the constants must be given as numbers, be visible in the present state, or be the same in all your cases, so that fine-tuning can teach them.

## 2. Two profiles of a starting flow

**In short.** One picture of a flow shows its state, and not how the state changes. Two arteries can show exactly the same picture and look different a moment later. If a model sees only one picture and must give one answer, the answer with the smallest mean squared error is then an average of the possible futures. A second picture shows the change, and with it the forces, provided that the flow is still changing, that the pictures are accurate enough, and that density, radius, the time between the pictures, and the form of the law are known.

The claim that past frames reveal the law can be checked by hand on the artery, because everything about its flow is known.

### One frame, two arteries

In steady flow through a tube of given radius the velocity profile is a parabola, and it depends only on the ratio of the pressure gradient $G$ and the viscosity $\mu$ (see pn1 §3 in the series on physics-informed networks). An artery with twice the pressure gradient and twice the viscosity has the same profile.

The artery of 4 mm radius has a mean velocity of 0.119 m/s, a pressure gradient of 209 Pa/m, and a viscosity of 3.5 mPa·s. A second artery of the family has 418 Pa/m and 7.0 mPa·s. The steady profiles of the two are identical.

> **Calculation.** The artery in numbers: Mean velocity: 6 × 10⁻⁶ m³/s ÷ (π × 0.004² m²) = 0.119 m/s; Pressure gradient: 8 × 0.0035 × 0.1194 ÷ 0.004² = 209 Pa/m

> **Calculation.** Two arteries with one steady profile: First: 208.89 Pa/m ÷ 3.5 mPa·s = 59,683 per metre and second; Second: 417.78 Pa/m ÷ 7.0 mPa·s = 59,683 per metre and second

Now let the blood be at rest and switch the pressure gradient on. The flow accelerates, and the profile grows towards the parabola. The balance of forces contains a third term, the acceleration:

$$
\underbrace{\rho\,\frac{\partial u}{\partial t}}_{\text{acceleration}} \;=\; \underbrace{G}_{\text{push of the pressure}} \;+\; \underbrace{\mu\,\frac1r\frac{\partial}{\partial r}\Big(r\,\frac{\partial u}{\partial r}\Big)}_{\text{friction}} .
$$

Here $\rho$ is the density of the blood, 1,060 kg/m³. If $G$ and $\mu$ are both doubled, every velocity changes twice as fast and passes through the same profiles in half the time. The two arteries therefore show the same frame at different moments.

The first artery 0.2 s after the start and the second one 0.1 s after the start have the same profile, with 3.9 cm/s on the axis. A tenth of a second later the velocities on the axis are 5.9 cm/s and 7.7 cm/s.

> **Calculation.** Velocity on the axis after a start from rest: First artery after 0.2 s: 3.9 cm/s, second artery after 0.1 s: 3.9 cm/s; 0.1 s later: 5.9 cm/s and 7.7 cm/s; In the second artery everything runs twice as fast, because viscosity divided by density is twice as large

A model that receives only this one frame cannot know which artery it is looking at. If both are equally likely and the model is trained to make its mean squared error small, its best answer is the average of the two futures, 6.8 cm/s. This is wrong for both. Lecture 3 returns to such averages and to models that show the possibilities separately.

> **Calculation.** Best guess from one profile, if both arteries are equally likely: (5.9 + 7.7) ÷ 2 = 6.8 cm/s

**Figure 2.** Two arteries can share one frame and differ in the next. The first panel shows the profile that both have in common, and the second the two profiles 0.1 s later, with the average that a model with one frame would predict. *Try:* move the time of the first frame towards 3 s and see that the two futures become almost equal, because the flow has nearly stopped changing. *Simplified:* straight tubes, a pressure gradient that is switched on once and then stays constant, and exact profiles without measurement errors.

### Information in a second frame

The second frame gives the acceleration. The acceleration term is the change of velocity between the frames, times the density, divided by the time between them. The friction follows from the slope of the profile. Only $G$ and $\mu$ remain unknown, and the balance of forces can be written for any cylinder of blood around the axis. Two cylinders give two equations.

From the profiles after 0.2 s and 0.3 s, with cylinders of 2 mm and 4 mm radius, we obtain a viscosity of 3.53 mPa·s and a pressure gradient of 209 Pa/m. The true values are 3.50 mPa·s and 209 Pa/m.

> **Calculation.** Pressure gradient and viscosity from the profiles after 0.2 s and 0.3 s: Cylinder of radius 2 mm: acceleration term 191.5 Pa/m = G − μ × 5,057 per metre and second; Cylinder of radius 4 mm: acceleration term 113.3 Pa/m = G − μ × 27,199 per metre and second; Difference, computed before rounding: μ = 78.1 ÷ 22,142 = 3.53 mPa·s, and then G = 209 Pa/m; True values: 3.50 mPa·s and 209 Pa/m. The small difference comes from the average over 0.1 s

The calculation used four facts that the frames do not contain: the time between them, the density, the scale of length, which gives the radius in millimetres, and the form of the equation. A pretrained network has no such equation written into it. It can at best have learned from many examples how pairs of frames continue, and it can fail for a system that behaves differently from all of them.

The information also fades. In this artery the slowest part of the start decays with a time constant of 0.84 s. Between 0.2 s and 0.3 s the velocity on the axis changes by about 2 cm/s, and between 4.0 s and 4.1 s by only about 0.25 mm/s. The synthetic measurements in pn1 of the series on physics-informed networks have an error of 6 mm/s. A single value with an error of that size cannot show the late change, and so cannot separate the two arteries. Even the early change is hardly enough. When we add random errors of 6 mm/s to both profiles, measured at 40 radii, the calculation gives a viscosity between about 2 and 7 mPa·s in nine of ten repetitions. With errors of 1 mm/s the range is 3.2 to 3.9 mPa·s.

> **Calculation.** Change of the velocity on the axis within 0.1 s: From 0.2 s to 0.3 s: 1.94 cm/s; From 4.0 s to 4.1 s: 0.25 mm/s; Slowest part: rate 2.405² × 3.30 × 10⁻⁶ ÷ 0.004² = 1.19 per second, time constant 0.84 s

> **Calculation.** Viscosity from two noisy profiles, after 0.2 s and 0.3 s: Each profile: 40 radii, random error at each, smooth curve fitted, 4,000 repetitions; Error of 6 mm/s: from 1.8 to 6.8 mPa·s in 90% of the repetitions; Error of 1 mm/s: from 3.2 to 3.9 mPa·s; True value: 3.5 mPa·s

The heartbeat keeps the flow of a real artery in motion, so its frames remain informative about the viscosity and about the pressure gradient between them. They do not show how the pressure gradient will change next (§3).

Three situations have to be kept apart when a prediction fails.

- **The input determines the answer.** The complete state and the law with all its constants are given. In this artery the next profile then follows, and the remaining error is due to the model.
- **Information is missing.** One profile without the pressure gradient and the viscosity has several possible futures. A more accurate measurement of the same profile does not help. A second frame or a further input does.
- **The effect is too small.** The two frames after 4 s contain the viscosity in principle, but the change between them disappears in the error of the measurement. A more accurate or an earlier measurement helps here.

The second situation returns in Lecture 2 §2 as a missing input. Both the second and the third return in Lecture 3 §3, where a pressure sensor is to show the place of a narrowing.

**To remember.** A frame shows a state, and two frames show a change. Past frames can reveal pressure gradient and viscosity only while the flow is changing, and only if the change is much larger than the error of the measurement.

### The same effect in trained networks

The authors of Walrus tested this with a spot that is carried across a square at an unknown speed. Their model received six frames and learned the motion. Poseidon, with one frame, could not make predictions [McCabe et al. 2025, E. Modes of Operation for Dynamics Models], and one-frame models are, in the words of the authors, “forced to estimate a mean tendency” [McCabe et al. 2025, E. Modes of Operation for Dynamics Models]. When Walrus was given only one frame, it failed in much the same way [McCabe et al. 2025, E. Modes of Operation for Dynamics Models]. The number of frames made the difference, and not the kind of network. With two frames there was almost no loss [McCabe et al. 2025, E. Modes of Operation for Dynamics Models] compared with six, as the calculation above suggests. The test was simulated, was designed for this purpose, and compares the authors’ own model with another.

More frames also cost time. In the same test, on one graphics card of the type NVIDIA H100 [McCabe et al. 2025, E. Modes of Operation for Dynamics Models], Walrus needed 239 ms for a prediction from six frames and 88 ms from one, 2.7 times as much. These two versions are not equally accurate, because the one with a single frame failed. Its time also includes work on the time axis that a single frame does not need [McCabe et al. 2025, E. Modes of Operation for Dynamics Models]. With two frames, which were almost as good as six here, it needed 95 ms [McCabe et al. 2025, E. Modes of Operation for Dynamics Models]. If all constants are given to the network or are the same in every case, and nothing else changes with time, one frame that shows the whole state is enough and faster.

> **Calculation.** Time for one prediction with six frames and with one: 238.96 ms ÷ 88.44 ms = 2.7

**To remember.** Before you choose a model, list what differs between your cases and is not visible in a single frame. If the list is not empty, a model with one frame needs these values as an additional input.

## 3. Training on pairs of times

**In short.** A simulation yields a film. The usual training shows the network some frames and asks for the next one. Another way uses every pair of an earlier and a later frame, which turns a film of 11 frames into 66 examples. This is allowed only if the law does not change with time, or if everything that changes is given to the network. More pairs from the same film are also no substitute for more films.

A large network needs many examples, and simulations are expensive. This section explains how the examples are cut out of the simulations, because the numbers of examples quoted for these models depend on it.

### The next frame

The most common task is to predict the next frame from the last few. The solution of the simulation supplies the correct answer, so no further work is needed. To predict further ahead, the network receives its own output as the new input, again and again. This is called a rollout. Small errors enter the next step and can grow, so an error for a single step says little about a long rollout. MPP, DPOT, and Walrus are trained on the next frame. Many of the films come from public collections. MPP used the two-dimensional time-dependent part of PDEBench [McCabe et al. 2023, Section 5 Experiments] (Takamoto et al. 2022), and Walrus The Well, with simulations from many fields of science, together with a collection of flows around obstacles [McCabe et al. 2025, 5. Experiments] (Ohana et al. 2024).

The time between two frames is a second unknown. A flow that looks slow may be slow, or may have been filmed at short intervals. Walrus is therefore trained with randomly chosen intervals [McCabe et al. 2025, 4.1. Augmenting into a Combined 2D-3D Space], so that it has to read the pace from the frames. Frames without a clock do not separate speed and interval: a flow in which everything runs twice as fast, filmed at half the interval, gives the same frames. This does not disturb a prediction at the same interval, but the frames alone then give no velocity or viscosity in physical units.

### Every pair of times

Poseidon is trained on all pairs (Herde et al. 2024). The input is the state at one time, the answer is the state at the same or a later time, and the interval between them is given as an additional number. The reason why this is correct is simple: a simulation that runs for 0.2 s and then for another 0.3 s ends in the same state as one that runs for 0.5 s. This is the semigroup property. Every frame can therefore serve as the start of a new problem.

A film of 11 frames gives 66 pairs, against 10 pairs of neighbours. The 77,840 simulated films of Poseidon become about 5.1 million examples. Figure 3 shows the pairs of one film.

> **Calculation.** Pairs of times in one trajectory: 11 snapshots, each paired with itself and all later ones: 11 × 12 ÷ 2 = 66; Without the 11 pairs of a snapshot with itself: 55; Pairs of neighbouring snapshots: 10

> **Calculation.** Examples in the pretraining set: 77,840 × 66 = 5,137,440, or 5.14 million (the paper states approximately 5.11 million)

**Figure 3.** One simulated film of 11 frames gives 66 pairs. Each square is one training example, with its starting frame on the horizontal axis and the frame to be predicted on the vertical axis. *Try:* change the number of frames, and switch between neighbouring frames and all pairs. *Simplified:* all squares look alike, although pairs from one film resemble each other and carry far less information than the same number of separate simulations.

The number of pairs grows with the square of the number of frames, while the number of simulated systems stays the same. The 66 examples show one initial state and one set of constants. For a network that has to deal with a new viscosity, a second film with another viscosity is worth more than additional pairs from the first.

The simulations have to be divided into training and test *before* the pairs are formed. Otherwise pairs from one film stand in both parts, and the test error is smaller than it would be for a new film. Where a collection had no division of its own, the authors of Walrus divided it by simulation [McCabe et al. 2025, 5. Experiments]. If a model is meant for new shapes or new equations, whole shapes or whole equations have to be kept back.

### Pairs in a pulsating flow

The argument with the two runs assumes that the law is the same at every moment. Only then does the interval alone determine what happens.

In the artery with a constant pressure gradient this holds. With a heartbeat it does not. Take two members of the family with the same radius and viscosity that have the same profile at one moment, and whose heartbeats differ. If the pressure gradient during the next 0.1 s is larger by 209 Pa/m in one of them, the velocities on the axis then differ by 2.0 cm/s. A network that receives only the profile and the interval is asked for two answers to one question, and learns their average, as in §2.

> **Calculation.** Two different pushes after the same profile: The equation is linear, so the difference develops like a flow that starts from rest; Pressure gradients that differ by 209 Pa/m for 0.1 s: 2.0 cm/s on the axis

Within one artery with a regular beat this does not happen. The same flow rate returns while the flow rises and while it falls, but the profile is another one, because the flow near the wall runs ahead of the flow on the axis. In a simple beat the two differ by up to 50 mm/s.

> **Calculation.** Rising and falling flow in one artery, 72 beats per minute: Assumed: mean flow of 6 mL/s plus one harmonic with half of it; At two moments with a flow of 6 mL/s, once rising and once falling, the velocities differ by up to 50 mm/s

The remedy is to provide what changes with time, here the waveform at the inlet from the first to the second moment. The position in the beat is enough only if all cases have the same waveform and the same heart rate. A model that predicts the next frame from a single one needs the same information. The network for aneurysms in §7 receives the state of the flow and statistics of the inflow [Garnier et al. 2025, Section 3 Graph Neural Network].

The same holds for both ends of a vessel, because the flow inside depends on what enters at the inlet and on what is prescribed at the outlets, usually a pressure or a force (see M5 §4). In their pretraining, the three large models are told little about this. All flows in the pretraining of Poseidon are periodic [Herde et al. 2024, Section 3 Experiments], so that what leaves the square on one side enters on the other. Many of its later test tasks are not periodic, and in one of them, the Helmholtz equation, the model receives the value at the boundary as an input [Herde et al. 2024, B.2 Downstream Tasks, ‘B.2.15 Helmholtz’]. This is a single constant number in a steady problem. MPP is expected in most cases to infer the conditions at the boundary from past frames [McCabe et al. 2023, Section 4.2 Architecture]. Walrus is told only whether a boundary is open, closed, or periodic [McCabe et al. 2025, D.2. Boundary Handling], and not which velocity or pressure holds there. Its authors suggest filling added cells at the edge with known conditions, without having tested it [McCabe et al. 2025, D.2. Boundary Handling]. In the three papers we found no test in which a model receives a waveform at an inlet or a pressure at an outlet.

**To remember.** If the number of training examples is quoted, ask how many separate simulations stand behind it, and whether whole simulations were kept back for the test. If all pairs of times are used, check that nothing in the system depends on the clock without being an input.

## 4. What pretraining saved

**In short.** The authors of Poseidon, a model pretrained on simulated gas and liquid flows, tested it on 15 simulated tasks. It typically needed 50 times fewer solved cases than another, weaker network. Compared with its own architecture without pretraining, the typical saving is about 11 times. On the nine tasks whose equations did not occur in the pretraining it is about 4 times, and on one of them there was almost no saving. The large model is also 16 times bigger than the network from scratch. A small pretrained version saved about 2 times on these nine tasks.

Poseidon is a good case for this question, because its authors published the results of many networks on the same tasks, including the control from scratch (Herde et al. 2024). They pretrained on simulated flows of two equations, the Euler equations for gases and the Navier–Stokes equations for incompressible fluids. Then they fine-tuned the network on each of 15 simulated tasks. Six tasks use these two equations with other initial states or parameters. The other nine use equations that were not in the pretraining [Herde et al. 2024, Section 3 Experiments]. Three of the nine add something to a known equation, such as a transported tracer, a force, or gravity. The rest are new, such as waves.

### The published measure

The paper measures a saving with the *efficiency gain*. A reference network is trained on 1,024 simulated films, and its error is recorded. The gain of a model is 1,024 divided by the number of films with which the model reaches the same error. The authors computed the gains from their curves of the error against the number of films [Herde et al. 2024, D.1 Performance on Downstream Tasks]. A number of films derived from a gain is therefore an estimate, and need not be the size of an actual training run. For tasks without time the reference has 4,096 cases. The reference is a Fourier neural operator (FNO), a widely used network of another design.

Over the 15 tasks, the largest model, Poseidon-L, has a median gain of 49.8. The authors express this as 20 films where the reference needs 1,024 [Herde et al. 2024, Section 3 Experiments]. This is a typical value for the twelve tasks with time, where the single numbers run from 1 to more than 200. For the three without time the reference has 4,096 cases, and Poseidon-L needed an estimated 52, 96, and 1,205. The factor of about 50 thus comes from a comparison with an FNO.

> **Calculation.** Cases needed by Poseidon-L: 12 tasks with time, 1,024 ÷ gain: from 1.1 (NS-PwC) to 223 (CE-RM); Helmholtz 4,096 ÷ 78.3 = 52, Poisson-Gauss 4,096 ÷ 42.5 = 96, SE-AF 4,096 ÷ 3.4 = 1,205

The factor contains two changes at once. Poseidon-L was pretrained and the FNO was not, and the two are different networks. The FNO is also a weak reference here: the architecture of Poseidon, as its authors trained it, needed a median of 5.4 times fewer cases than the FNO even without pretraining. How much the adjustment of a reference network can matter is shown in pn6 §3 of the series on physics-informed networks.

### The same architecture as reference

The same table contains scOT, the architecture of Poseidon, trained from scratch on the target alone. Both gains refer to the same reference error, so the reference cancels when one is divided by the other.

Take the task in which a tracer is carried by the flow, as a contrast agent is carried by blood. The reference needs 1,024 films, Poseidon-L an estimated 21, and the scOT from scratch an estimated 223. The other network design, with its own training settings, therefore saves a factor of 4.6. Pretraining, the larger size, and a different length of training together save a further factor of 10.8, and not 50.

> **Calculation.** Solved cases needed for the flow with a tracer: FNO: 1,024; Poseidon-L: 1,024 ÷ 49.8 = 21; The same architecture from scratch: 1,024 ÷ 4.6 = 223

> **Calculation.** Two savings on the same task: Against FNO: 49.8; Against the same architecture from scratch: 49.8 ÷ 4.6 = 10.8

The same division for all 15 tasks gives a median of 10.8 and a range from 1.3 to 165. The authors themselves state a median gain of one order of magnitude [Herde et al. 2024, Section 3 Experiments] against the networks from scratch, which agrees with this.

> **Calculation.** Saving against the same architecture, 15 tasks: For each task: gain of Poseidon-L ÷ gain of scOT, both relative to FNO; Median 10.8, from 1.3 (Helmholtz) to 165 (NS-PwC)

### Known and new equations

The median hides a large difference between the two groups of tasks. On the six tasks with equations from the pretraining the median saving is about 61, and on the nine tasks with new equations about 4. For the Helmholtz equation, which describes standing waves, the saving is 1.3. With equal data the scOT from scratch even had the smaller error there.

> **Calculation.** Saving against the same architecture, by equation: 6 tasks with equations of the pretraining: median 61, from 12 to 165; 9 tasks with new equations: median 4.3, from 1.3 to 19

> **Calculation.** Error with equal data, scOT from scratch ÷ Poseidon-L: Median over 15 tasks: 3.1; Smallest value, Helmholtz: 6.1 ÷ 9.0 = 0.7, so the network from scratch had the smaller error

Helmholtz shows that two true statements about the same networks can point in opposite directions. To reach the error of the reference, Poseidon-L needed an estimated 52 cases and the scOT from scratch 68. With 512 cases for each, the error of the scOT was about a third smaller. The pretrained network was thus ahead at about 50 to 70 cases and behind at 512. A reported saving should therefore name the error at which it was read, and a reported error the number of cases.

> **Calculation.** The Helmholtz equation, compared in two ways: Cases needed for the error of the FNO with 4,096 cases: Poseidon-L 4,096 ÷ 78.3 = 52, scOT 4,096 ÷ 60.4 = 68; Error with 512 cases, scOT ÷ Poseidon-L: 6.1 ÷ 9.0 = 0.68, so 32% smaller

The nine tasks are not alike either. In three of them a process was added to an equation of the pretraining [Herde et al. 2024, Section 3 Experiments]. The other six have another equation or, in one case, the steady form of a known one. The median saving falls from 61 for other data of a known equation to 10.8 for an added process and to 3.2 for another equation. With three to six tasks in each group these medians are rough, and the ranges of neighbouring groups overlap.

> **Calculation.** Saving against the same architecture, in three groups: Other data for a known equation, 6 tasks: 11.5, 22.6, 49.3, 73.0, 163, 165, median 61; Added process, 3 tasks: 4.8, 10.8, 18.9, median 10.8; Another equation, 6 tasks: 1.3, 2.6, 2.8, 3.6, 4.3, 6.8, median 3.2; Small Poseidon-T against the same control: medians 45, 7.6, 1.7

The equation is not the only thing that changes. In 7 of the 15 tasks [Herde et al. 2024, Section 3 Experiments] the solution is not predicted from an initial state alone, but from another or a further input, for example the shape of the domain or a coefficient of the equation, and many of the tasks [Herde et al. 2024, Section 3 Experiments] have other conditions at the boundary than the pretraining. The published gains do not separate these changes from that of the equation. A vessel with new outlets is of this kind: its equation may be familiar to a model, whereas the conditions at its ends are not.

**Figure 4.** The median saving shrinks when the comparison is made with the same architecture. Each row is one of the 15 simulated tasks. The position shows by what factor Poseidon needs fewer solved cases, on a logarithmic scale. The networks differ in size as well: Poseidon-L has 16 times as many weights as the network from scratch, and Poseidon-T about half as many. *Try:* change the network with which Poseidon is compared, then change to the small pretrained model, and watch the median of the nine tasks with new equations. *Simplified:* each value is a ratio of two published, rounded gains, and all of them are read at one level of error, that of the FNO.

### The size of the network

One difference between the two networks remains. Poseidon-L has 629 million weights [Herde et al. 2024, Table 5], and the scOT from scratch has 40 million. The control has the same design but not the same size. The table of the paper also contains a small pretrained version, Poseidon-T with 21 million weights, about half the size of the control. Its median saving is 7.0 over all tasks, about 45 on the six tasks with known equations, and 1.9 on the nine with new ones.

> **Calculation.** Saving of the small Poseidon-T against scOT from scratch: 6 tasks with equations of the pretraining: median 45; 9 tasks with new equations: median 1.9, from 1.1 to 24; All 15 tasks: median 7.0

| Comparison                                        | All 15 tasks | 6 tasks, equations in the pretraining | 9 tasks, new equations |
|:--------------------------------------------------|-------------:|--------------------------------------:|-----------------------:|
| Poseidon-L (629 million) against FNO (37 million) |         49.8 |                                   428 |                   46.5 |
| Poseidon-L against scOT from scratch (40 million) |         10.8 |                                    61 |                    4.3 |
| Poseidon-T (21 million) against scOT from scratch |          7.0 |                                    45 |                    1.9 |

Median factor by which the pretrained model needs fewer solved cases than the network it is compared with. Our calculation from the published gains, all simulated, measured by the authors of Poseidon.

The three rows answer three questions. The first compares two methods as a user might, without asking for the cause. The second shows what pretraining and size achieve together, with training of different length. The third comes closest to the effect of pretraining alone. It would be too low if a larger network needed fewer cases. The larger of the two pretrained versions did so in the median, but on 3 of the 15 tasks the small version needed fewer cases than the large one, and for networks from scratch the paper does not test it. None of them is a perfect control, since the paper contains no scOT from scratch with 21 or 629 million weights. The training was also not identical: the scOT was trained for at most 400 passes through its data, with a stop when it no longer improved [Herde et al. 2024, C.2 scOT], and Poseidon was fine-tuned for 200.

> **Calculation.** Small against large Poseidon: The small version needed fewer cases on 3 of 15 tasks: NS-PwC, FNS-KF, CE-RPUI

**To remember.** Divide the two gains before you believe a saving. For Poseidon, about 50 against another network becomes about 11 against its own architecture, about 4 for new equations, and about 2 there for a pretrained network of moderate size.

What a pretrained Poseidon passes on to a new task

Not every weight of a pretrained network fits a new task. Poseidon was pretrained on four fields: the density, two velocities, and the pressure [Herde et al. 2024, C.1 Poseidon Models]. Its first layer translates small patches of these fields into the numbers with which the network calculates, and its last layer translates the result back. If a task has other or additional fields, such as the concentration of a tracer, these layers do not fit. They then start from random weights, together with one small further layer, and the rest is taken over [Herde et al. 2024, C.1 Poseidon Models]. In the fine-tuning all weights are trained, and none is frozen [Herde et al. 2024, C.1 Poseidon Models].

This concerns the nine tasks with new equations [Herde et al. 2024, C.1 Poseidon Models] and none of the other six. Beside the equation, and in many tasks the input or the boundary, the two groups therefore also differ in the layers that start anew. How much each contributes to the smaller saving for new equations cannot be read from the gains.

**To remember.** Before you fine-tune a published model, compare its fields with yours. If they differ, some of its layers may have to be learned from your few cases.

#### All 15 tasks, accuracy, and rounding (research level)

The table lists the values behind the figure. The first two columns of numbers are published gains against the FNO, and the others are our ratios. The last column does not concern the number of cases. It gives the error of the scOT divided by the error of Poseidon-L, both as relative mean absolute errors, when both have the same number of solved cases, 128 films or 512 cases without time.

| Task          | Equation in the pretraining | Poseidon-L, gain | scOT, gain | Saving of L | Saving of T | Error ratio |
|:--------------|:----------------------------|-----------------:|-----------:|------------:|------------:|------------:|
| NS-PwC        | yes                         |            890.6 |        5.4 |         165 |         190 |        12.3 |
| NS-SVS        | yes                         |            502.9 |       10.2 |        49.3 |        20.8 |         6.1 |
| NS-BB         | yes                         |            552.5 |        3.4 |         163 |         107 |        14.0 |
| NS-SL         | yes                         |             21.9 |        0.3 |        73.0 |        32.3 |         6.9 |
| CE-RPUI       | yes                         |            352.2 |       15.6 |        22.6 |        58.3 |         3.1 |
| CE-RM         | yes                         |              4.6 |        0.4 |        11.5 |         7.0 |         1.2 |
| NS-Tracer-PwC | no                          |             49.8 |        4.6 |        10.8 |         7.6 |         4.6 |
| FNS-KF        | no                          |             62.5 |        3.3 |        18.9 |        23.6 |         8.2 |
| GCE-RT        | no                          |              5.3 |        1.1 |         4.8 |         1.5 |         1.8 |
| Wave-Layer    | no                          |             46.5 |       13.0 |         3.6 |         1.1 |         2.1 |
| Wave-Gauss    | no                          |             62.1 |        9.2 |         6.8 |         2.1 |         2.7 |
| ACE           | no                          |             17.0 |        6.5 |         2.6 |         1.5 |         2.2 |
| SE-AF         | no                          |              3.4 |        1.2 |         2.8 |         2.0 |         1.2 |
| Poisson-Gauss | no                          |             42.5 |        9.8 |         4.3 |         1.9 |         3.9 |
| Helmholtz     | no                          |             78.3 |       60.4 |         1.3 |         1.1 |         0.7 |

The 15 tasks with the names of the paper. NS stands for the Navier–Stokes equations, CE for the compressible and SE for the steady Euler equations, and ACE for the Allen–Cahn equation.

Three limits of the ratios matter. First, the published gains have one decimal, which makes small values uncertain. For NS-SL the saving of 73 could be anything from 63 to 88. Second, both gains are read at the error of the FNO. At a smaller error, which a user may need, the ratio can be different. Third, a gain of 1,024 means that one film was enough, so the small model could not have shown a larger one on NS-PwC.

> **Calculation.** Effect of rounding on one task: NS-SL: 21.9 ÷ 0.3 = 73; 0.3 can stand for 0.25 to 0.35, so between 63 and 88

The gain in accuracy is smaller than the gain in cases. With equal data the scOT from scratch had a relative mean absolute error 3.1 times as large as that of Poseidon-L in the median.

**To remember.** A saving in cases and a gain in accuracy are different numbers, because errors fall slowly as cases are added. Ask which of the two is meant, and at which level of error.

## 5. Where it did not help

**In short.** The gain from pretraining depends on the network, on the target, and on the amount of target data. A convolutional network pretrained on the same data as Poseidon was worse on about half of the same tasks than a smaller one from scratch. In a benchmark of five networks and eight simulated equations, the error was larger after pretraining in 15 of 40 combinations, and the average change was close to zero. Where pretraining helps, the gain is usually largest with few solved cases and becomes smaller as cases are added.

If fine-tuning a pretrained network leads to a larger error than training it from scratch, this is called negative transfer. The pretrained weights are a starting point, and a starting point can lie in the wrong place. The papers measure errors differently, mostly as relative errors from the absolute deviation or from the root of the mean square. Where a mean squared error is used, this is said.

### The same data, other networks

The authors of Poseidon pretrained a second network, a convolutional one called CNO-FM, on exactly the same data [Herde et al. 2024, Section 3 Experiments]. Their table also contains this type of network from scratch, CNO, with 39 million weights instead of 109 million. In the number of solved cases it needed, the pretrained version was worse on eight tasks, equal on one, and better on six. In accuracy with equal data it was worse on nine and better on six. Its median gain against the FNO is nevertheless higher, 10.6 against 4.6. If the two gains are divided for each task, as in §4, the median is 0.87, a small loss. The two medians of the gains do not compare the networks task by task, and so they hide the losses.

> **Calculation.** The convolutional network with and without pretraining, 15 tasks: Solved cases needed: pretrained worse on 8, equal on 1, better on 6; Error with equal data: pretrained worse on 9, better on 6; Median gain against FNO: 10.6 pretrained, 4.6 from scratch

> **Calculation.** The two gains of the convolutional network divided for each task: Median over 15 tasks: 0.87; 6 tasks with equations of the pretraining: 1.7, 9 with new equations: 0.87

A third architecture, DPOT (Hao et al. 2024), was fine-tuned by the authors of Poseidon on seven of the tasks, and also trained from scratch at the same size. Here the control has the same architecture and size, although it was trained for 200 passes and the pretrained network for 100. On one of the seven, neither version reached the error of the FNO. On the other six, the median saving of the larger version was a factor of 1.6, and on the flow around airfoils the network from scratch was slightly better. DPOT had been pretrained on compressible and incompressible flow, reaction and diffusion, and shallow water [Herde et al. 2024, D.5 Results with DPOT]. By our reading, three of the six tasks are in this collection or close to it, two incompressible flows and a gas flow without friction. The steady flow around airfoils and two tasks with waves are not.

> **Calculation.** Saving of the larger DPOT network against itself from scratch: Six tasks with a gain above zero: from 0.9 to 1.7, median 1.6

### A benchmark of five networks

A recent preprint tested five published architectures, among them Poseidon, MPP, and DPOT, on eight simulated equations (Chu et al. 2026). For pretraining it compares only networks of the same size [Chu et al. 2026, Table 2]. In 37.5% of the 40 combinations the pretrained network had the larger error, that is, in 15 of them. The mean over all 40 is a loss of 2.3% [Chu et al. 2026, Section 4.5 RQ5: How do pretraining and scaling reshape model capability?]. The result depended strongly on the equation. Poseidon improved by 38% for a decaying vortex flow, which obeys the incompressible Navier–Stokes equations [Chu et al. 2026, A.6 Decay], and for the Fisher–KPP equation, a model of spreading populations, its error became about three times as large [Chu et al. 2026, Section 4.5 RQ5: How do pretraining and scaling reshape model capability?]. All these values, with the mean, belong to one of three mixtures of training data.

> **Calculation.** Share of combinations that became worse: 5 architectures × 8 equations = 40; 37.5% of 40 = 15

The negative mean hangs on this one value. Without it, the mean of the other 39 combinations is a gain of 2.7%. The count has a weakness too, because it takes every small minus as a loss. If the two ways of training were equally good, each as likely as the other to have the smaller error and never exactly equal, about 20 losses in 40 would be expected. The 40 combinations also share networks and equations, so they are not 40 independent tests. The benchmark therefore does not show that pretraining usually harms or usually helps. It shows that the result changes with network and equation, and that large losses occur.

> **Calculation.** Mean of the benchmark without one value: Sum over 40 combinations: 40 × (−2.3) = −92 percentage points; Without the −199: (−92 + 199) ÷ 39 = +2.7%

The benchmark contradicts §4 less than it seems. It trains on a few hundred simulated films for each equation, counts all test conditions equally, and includes many outside the range of the training data. It gives a mean of percentages, in which a loss can exceed 100% and a gain cannot. The text we hold also does not state how long the networks were trained, whether both groups had the same training budget and the same tuning, or which equations each model had met before. The cause of the losses is therefore open.

### Targets far from the pretraining

Four further studies compare a network with itself, each on simulated problems that lie away from the pretraining.

- **Breaking materials.** Two flow models were fine-tuned on shocks between materials and on fracture (Rautela et al. 2026b). The small Poseidon gained from its pretraining on both. MORPH gained little on the first and was better from scratch on the second [Rautela et al. 2026b, Section 3.3 Data-level Scaling]. Even with few cases, the error from scratch was at most about twice as large [Rautela et al. 2026b, Section 3.3 Data-level Scaling] in the mean squared error, which is a factor of about 1.4 in its root. On the shocks, MORPH from scratch was better than the pretrained Poseidon with every number of cases [Rautela et al. 2026b, Section 3.3 Data-level Scaling], so the choice of the network mattered more than the pretraining. One of the authors is also an author of MORPH.
- **New equations in two dimensions.** An operator was pretrained on three simple steady equations and fine-tuned on four new ones, the reaction–diffusion, reaction–advection–diffusion, Navier–Stokes, and Darcy equations (Kotchourko et al. 2025). It needed many examples to match the network from scratch, without being better throughout [Kotchourko et al. 2025, Section 5.3 Shifting Focus to Unseen PDEs]. On the equations of the pretraining, by contrast, both kinds of pretraining, with solved cases alone and with the equation in addition, were better than training from scratch [Kotchourko et al. 2025, Section 5.2 n n -Shot Generalization and Noise Robustness, ‘Generalization to new physics’]. With the same or slightly changed constants, the version with the equation needed fewer cases than the network from scratch [Kotchourko et al. 2025, Section 5.2 n n -Shot Generalization and Noise Robustness, ‘Generalization to new physics’], up to eight times fewer for the Helmholtz equation. The text does not say at which number of cases this factor was read.
- **Equations in one dimension.** A small network was pretrained on four families of equations and fine-tuned on a fifth (Farazpay and Bora 2026). With 16 solved cases of Burgers’ equation its error was 0.186, and 0.094 from scratch [Farazpay and Bora 2026, Section 3.6 Source relevance alone does not predict positive transfer]. Three times as much fine-tuning changed nothing. With 16 cases, two other targets, the Korteweg–de Vries (KdV) and the Allen–Cahn equation, were also worse after pretraining. With a single case the picture differs: pretraining was ahead for one of these targets [Farazpay and Bora 2026, Section 3.6 Source relevance alone does not predict positive transfer], and about equal for Burgers’ equation. The authors point out that four families are few, and that larger collections may behave differently.
- **Another kind of question.** The authors of MPP used it to estimate constants of simulated incompressible flows instead of the next frame (McCabe et al. 2023). For each of two tasks the networks were trained on 1,000 films [McCabe et al. 2023, D.3 Broader Usage of Pretrained Representations]. Pretraining reduced the error for the force that drives the flow from 0.43 to 0.20 [McCabe et al. 2023, Table 9], in simulations of a kind that belonged to the pretraining. It gave no improvement for a single number [McCabe et al. 2023, D.3 Broader Usage of Pretrained Representations], the strength of buoyancy in simulations that did not. There both networks were hardly better than a constant [McCabe et al. 2023, D.3 Broader Usage of Pretrained Representations].

The number of target cases also matters. The authors of Walrus compared a half-size version, pretrained on two-dimensional simulations only, with the same network from scratch (McCabe et al. 2025). On new two-dimensional systems it was better. On a three-dimensional flow of a compressible fluid it had a small advantage with very few cases, and the pretraining could become a disadvantage as cases were added [McCabe et al. 2025, 5.3. Impact of Pretraining Strategy]. This belongs to pretraining in two dimensions only. The full Walrus, whose pretraining contained three-dimensional simulations and which is about twice as large, had a very large advantage on the same flow [McCabe et al. 2025, 5.3. Impact of Pretraining Strategy]. This flow was in the pretraining of none of them [McCabe et al. 2025, 5.2. Cross-domain Analysis]. The full model was compared with the half-size networks, so the effect of the three-dimensional pretraining cannot be separated from that of the size.

In a study of wings, a network pretrained on 254,909 steady flows around one family of wing sections was fine-tuned on another family (Bhargav et al. 2026). With 1,000 target cases, training from scratch needed 3.25 times as many to be equally good, and with 5,000 cases 1.56 times as many [Bhargav et al. 2026, Abstract]. When the flow model was changed as well, the factors were 2.58 and 1.86. All four are read from the error of the lift. For the flow field, the pressure on the surface, and the moment, the factors with 1,000 cases were larger [Bhargav et al. 2026, Appendix H Consistency of the ordering across metrics]. The authors conclude that the match between source and target decides, and that pretraining is no general guarantee [Bhargav et al. 2026, Section 4 Conclusion].

**To remember.** Pretraining is a starting point that can be wrong. Its best chance is a target close to the pretraining and few target cases. Run the control from scratch on your own target before you rely on it.

### All comparisons in one table

The table collects the comparisons in the papers we hold in which the same architecture was trained with and without pretraining. “In” means that the equation of the target, with other conditions, was in the pretraining. A factor of cases says how many times more solved cases the network from scratch needs for the same error. A factor of error says how many times larger its error is with the same cases. A dash means that the study does not give this kind of factor. The measure of the error is named, because a factor of two in the mean squared error is only 1.4 in its root. Factors of error should therefore be compared within a row. In both columns, values below 1 mean that the pretrained network was the worse one. Comparisons in which the network was trained further with the equation and without solved cases are not in the table. They are in Lecture 2 (§4, and §5 for an idealised aneurysm of the aorta).

| Network, and who measured                                 | Target                                                             | In the pretraining                     | Target data                                                   | Factor of cases                                                                                                        | Factor of error                                                            |
|:----------------------------------------------------------|:-------------------------------------------------------------------|:---------------------------------------|:--------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------|
| Poseidon-L, makers. Control 16 times smaller              | 6 flow tasks                                                       | in                                     | read at the error of an FNO with 1,024 films                  | 12 to 165, median 61                                                                                                   | –                                                                          |
| Poseidon-L, makers. Control 16 times smaller              | 9 tasks                                                            | out                                    | the same, 4,096 cases for steady tasks                        | 1.3 to 19, median 4.3                                                                                                  | –                                                                          |
| Poseidon-T, makers. Control twice as large                | 9 tasks                                                            | out                                    | the same                                                      | 1.1 to 24, median 1.9                                                                                                  | –                                                                          |
| CNO-FM, makers of Poseidon. Control about 3 times smaller | 15 tasks                                                           | 6 in, 9 out                            | the same                                                      | worse on 8, equal on 1, better on 6                                                                                    | –                                                                          |
| DPOT-L, makers of Poseidon                                | 6 tasks                                                            | 3 in or close to it, 3 out             | the same                                                      | 0.9 to 1.7, median 1.6                                                                                                 | –                                                                          |
| MPP, makers                                               | shallow water, diffusion–reaction, compressible flow at two speeds | in                                     | full training sets, for the first two 80% of 1,000 films each | –                                                                                                                      | root: 1.1 to 3.3                                                           |
| MPP, makers                                               | two compressible 3D flows from 2D pretraining                      | equation in, 3D out                    | 80% of 600 and of 100 films                                   | –                                                                                                                      | root: 1.04 and 1.13                                                        |
| MPP, makers                                               | constants of incompressible flows: driving force, buoyancy         | force: in. Buoyancy: other simulations | 1,000 films each                                              | –                                                                                                                      | root: 2.15 and 0.99                                                        |
| MPP, makers                                               | 2 compressible flows, removed from the pretraining                 | out                                    | 100 to 800 films                                              | –                                                                                                                      | root: smaller, shown only as curves                                        |
| Walrus at half size, makers                               | new 2D systems, one compressible 3D flow                           | out                                    | few to many cases                                             | –                                                                                                                      | root: smaller in 2D. In 3D a small gain, then a loss. Shown only as curves |
| FNO, Subramanian et al., own pretraining                  | Poisson equation, shifted constants                                | in                                     | 64 cases                                                      | about 100                                                                                                              | –                                                                          |
| Five networks, benchmark                                  | 8 equations                                                        | not stated                             | a few hundred films for each equation                         | –                                                                                                                      | root: larger with pretraining in 15 of 40. Mean over all 40 close to zero  |
| Poseidon-T, Rautela et al.                                | shocks, fracture                                                   | out                                    | 100 to 1,600 and 4,000 to 64,000 cases                        | –                                                                                                                      | mean square: above 1, at most about 2                                      |
| MORPH-Ti, partly its makers                               | shocks, fracture                                                   | out                                    | the same                                                      | –                                                                                                                      | mean square: slightly above 1, and below 1 on fracture                     |
| FNO, Kotchourko et al., own pretraining                   | equations of the pretraining, changed constants                    | in                                     | up to 32,768 cases                                            | fewer for small changes of the constants, at best 8 times fewer. Smaller gain for larger changes. Shown only as curves | –                                                                          |
| FNO, Kotchourko et al., own pretraining                   | 4 equations                                                        | out                                    | up to 32,768 cases                                            | no consistent gain                                                                                                     | –                                                                          |
| Small FNO, Farazpay and Bora, own pretraining             | Burgers, KdV, and Allen–Cahn equations in one dimension            | out                                    | 16 cases                                                      | –                                                                                                                      | root: 0.5, 0.9, and 0.3                                                    |
| U-Net, Bhargav et al., own pretraining                    | wings, new shapes                                                  | in                                     | 1,000 and 5,000 cases                                         | 3.25 and 1.56, for the lift                                                                                            | –                                                                          |
| U-Net, Bhargav et al., own pretraining                    | wings, new shapes and flow model                                   | partly                                 | 1,000 and 5,000 cases                                         | 2.58 and 1.86, for the lift                                                                                            | –                                                                          |
| SMART, Zhou et al., own pretraining                       | cars, submarine, aircraft                                          | one kind of flow                       | 8 cases                                                       | –                                                                                                                      | root: 1.9 to 3.8                                                           |

The same architecture with and without pretraining. All targets are simulated. Medians and ratios for Poseidon, CNO, DPOT, MPP, Farazpay and Bora, and Zhou et al. are our calculations from published tables. Studies of living tissue are in §7.

Four patterns can be read from the table. The factors are largest when the equation was in the pretraining. Where pretraining helped, they mostly become smaller with more target data. They differ between networks that had the same pretraining. And in every row but that of the benchmark, those who measured had also made one of the models or done the pretraining themselves. In the study of cars and aircraft (Zhou et al. 2026b), the errors from scratch were measured after a short training of 400 steps, and the correct scale of the target fields was given to the network. After ten times as many steps, the pretrained network needed only about 4 to 8 cases for the error that the network from scratch reached with 64 [Zhou et al. 2026b, Section 4.1 Generalization to Unseen Datasets, ‘Sample Efficiency’], which is 8 to 16 times fewer. In the study of the Poisson equation, the training settings were tuned for each number of cases (Subramanian et al. 2023).

**To remember.** No single factor describes what pretraining saves. In these simulated tests it ranges from harm to more than a hundredfold, and equation, amount of data, and network decide.

## 6. The price

**In short.** The solved cases saved at the target must be compared with the cases and the computing spent on the pretraining. If a collection of simulations were produced only for this purpose, it would pay off only after 113 and 385 new tasks in the two examples of this section. This counts every simulation as equally expensive, and other tasks give other numbers. If the collection or the trained model already exists, this cost is not yours. What remains is the fine-tuning, a larger network, and the comparison with the control from scratch and with the best simple rival.

### Computing and cases

Pretraining Poseidon-L took 165 hours on eight graphics cards [Herde et al. 2024, Table 11], or 1,320 card hours. The small version took 22 hours on the same cards. The simulated collection comes on top of this. Which of the two costs more depends on the solver. Some flows of Poseidon take about 0.1 s each on a graphics card [Herde et al. 2024, Appendix E Computational Resources], and those of one of its target tasks 500 s.

> **Calculation.** Computing time of the pretraining of Poseidon-L: 165 h × 8 cards = 1,320 card hours, or 55 days on one card

In the study of wings, pretraining used 254,909 simulated flows. Each new family of wings with 1,000 target cases then saves 2,250 simulations. If the collection had been computed for this purpose alone, it would have repaid itself after 113 new families. For Poseidon and the task with the tracer, the same calculation with the estimated numbers of §4 gives 385 tasks, although its films are cheaper than many targets would be.

> **Calculation.** Simulations saved for the wings: From scratch: 3.25 × 1,000 = 3,250; Saved per new family: 3,250 − 1,000 = 2,250; 254,909 ÷ 2,250 = 113 families

> **Calculation.** Simulations saved for the flow with a tracer: 223 − 21 = 202 per task; 77,840 ÷ 202 = 385 tasks

The result depends on the task and on the number of target cases. The other factors published for the wings, all for the lift, give 36 to 161 families, and the 15 tasks of Poseidon-L give 23 to about 5,000 tasks.

> **Calculation.** The same calculation with other published values: Wings, 8 factors from 1.37 to 4.0 at 1,000 to 10,000 cases: 36 to 161 families; Poseidon-L, 15 tasks: from 23 (NS-SL) to 5,021 (Helmholtz)

Both calculations count every simulation as equally expensive. If a target simulation in three dimensions costs a hundred times as much as a simulation of the collection, the numbers fall by the same factor. The method of break-even with hours instead of cases is explained in pn6 §5 of the series on physics-informed networks. The makers of the network for aneurysms in §7 give such a number. Their simulations and the training took about 20 days, and they expect this to be repaid after about 100 aneurysms [Garnier et al. 2025, Section 4 Results and Discussion]. With the 3 to 4 hours that they state for one simulation, it would be 120 to 160. These are hours on the clock, on different machines: 64 processor cores for a simulation [Garnier et al. 2025, Section 3 Graph Neural Network], and one graphics card for the training, which took 10 days [Garnier et al. 2025, Section 8.3 Training time].

> **Calculation.** Break-even of the network for aneurysms: 20 days = 480 h, the network’s own time of under 1 minute left out; 480 h ÷ 4 h = 120 and 480 h ÷ 3 h = 160 aneurysms

A user who downloads a trained model pays none of this. The model and the data of Poseidon are public [Herde et al. 2024, Section 1 Introduction], for example. The remaining price is a larger network for each prediction, the time for fine-tuning, and dependence on choices that others made, such as the grid, the physical quantities, and the number of frames.

**To remember.** Count the target tasks before you pretrain a model yourself. If its simulations cost about as much as those of the collection, one application rarely justifies a large collection of its own.

### Whether to try a pretrained model

The results of §4 and §5 suggest an order of questions for a new task.

1.  **How many solved cases can you afford?** With thousands of them the advantage is usually smaller, although for the wings a network from scratch still needed 1.56 to 1.86 times as many as 5,000. With a few dozen, pretraining has its best chance if the target is close to it. Far from it, few cases do not protect from a loss, as the study of equations in one dimension shows.
2.  **Was your equation in the pretraining?** Read the list of simulated systems, and not the name of the model. Blood flow in a vessel is close to an incompressible flow, but pulsation, branches, and curved walls are usually absent from square domains. How a network can receive the shape of a vessel at all is explained in pn2 §7.
3.  **Can the model see what differs between your cases?** This is the question of §2.
4.  **Do the control, and add a rival.** Train the same architecture from scratch on the same cases. This shows whether the pretraining helped. Train a small network of another kind as well, because a very large network from scratch can be a weak opponent (§7). Give each a comparable amount of tuning, and test on cases that neither has seen.
5.  **Compare with a method without learning.** A reduced model or a coarser simulation may be good enough and needs no solved cases (see pn6 §2 and §4 in the series on physics-informed networks).

For the family of arteries, the answer is given at the fifth question. A formula computes the flow in every member exactly and at once. If the vessels had real shapes and one simulation took hours, a pretrained model would be worth a test with, say, 30 solved cases for training and 20 for the comparison.

Which parts of the network are then trained further, and what it forgets, is the subject of Lecture 2.

**To remember.** A pretrained model is worth trying if solved cases are few and expensive, if its pretraining contained your kind of equation, and if you can afford the control from scratch. It is worth using if it also beats the best simple rival.

## 7. Embryos, aneurysms, and coronary arteries

**In short.** The studies in this section come closer to medicine. In fruit-fly embryos, filmed under a microscope, a model pretrained on many kinds of physics was no better than networks from scratch on ordinary embryos at the temperature of the training. In two embryos at a lower temperature it was far better than the same architecture from scratch, and by the main measure about equal to a small network from scratch in the first frames. It was best on the two mutants that differ most from ordinary embryos, where all predictions were poor. A study of aneurysms has no control from scratch, so the effect of its pretraining is unknown. Two studies of coronary arteries of patients have a control. In both, the pretrained network was better by some comparisons and not clearly better by others. All of them are single studies with few cases. The section ends with a sheet that can be used to evaluate any such study.

### Tissue flow in embryos

In the early embryo of the fruit fly, the outer layer of cells moves over the surface like a slow, thick fluid. A preprint used films of this movement to test Walrus, a model with 1.3 billion weights that was pretrained on 19 collections of simulations (Cornelis et al. 2026). The velocities are measured: they were obtained by particle image velocimetry from microscope films. The networks were trained on 12 ordinary embryos [Cornelis et al. 2026, Section 2.2 Models and Training, ‘Training Setup’], received ten frames, and predicted the following ones by rollout. The comparison contains the control: the same architecture, trained from scratch.

On three other ordinary embryos, a small Fourier network with 1.1 million weights, trained from scratch, was best. Walrus from scratch was as good as the pretrained Walrus or slightly better [Cornelis et al. 2026, Section 3.1 Wild-type]. In these three embryos, pretraining brought no visible gain.

The networks were then applied, without further training, to conditions they had not seen. The error is given relative to the variation of the velocity over the embryo, so that an error of about 1 belongs to a prediction with the same velocity everywhere, equal to the mean over the true frame. Nobody has this mean before the frame is measured. The value 1 is therefore a scale and not a rival method. The authors also define two simple forecasts that can really be made: a fixed field averaged from the training films, and the last frame carried along by its own flow [Cornelis et al. 2026, Section 2.2 Models and Training, ‘Training Setup’]. In the text that we hold we found no value of their errors, and the figure for the two other temperatures shows learned models only [Cornelis et al. 2026, Figure 3]. The values below are means over the first 15 predicted frames [Cornelis et al. 2026, Figure 3]. In the results for other temperatures, the networks received the measured velocities and also measurements of myosin [Cornelis et al. 2026, Figure 10], a protein with which the cells produce force. In those for mutants they received the velocities only [Cornelis et al. 2026, Section 3.2 Zero-Shot, ‘3.2.2 Genotype Varying’].

- **Other temperatures.** The training films were taken at about 22 °C. In two embryos at 17 °C, the pretrained Walrus in a version that produces several predictions, which are averaged, had an error of 0.71, against 0.72 for the small network. Walrus from scratch was far worse [Cornelis et al. 2026, Section 3.2 Zero-Shot, ‘3.2.1 Temperature Varying’]. The plain pretrained Walrus, without averaging, was also on the better side of a clear split [Cornelis et al. 2026, Figure 3]. This is the clearest sign of a benefit from pretraining in the study. It is a benefit against the same architecture, and hardly one against the small network by this measure. In the coarse structures of the flow the averaged version was ahead of the small network, with a spectral error, which is a mean square, of 0.63 against 1.3. In three embryos at 27 °C the small network was ahead by 0.01 to 0.02. Over the whole film, the averaged version was best or tied for best at both temperatures [Cornelis et al. 2026, Section 3.2 Zero-Shot, ‘3.2.1 Temperature Varying’], which the paper shows only as bars.
- **Mutants.** In the mildest of three mutants, with nine embryos, two networks trained from scratch had the smallest errors, one by each measure. In the two others, called twi (moderate, six embryos) and spz (severe, four embryos), the pretrained version with averaging was best, with errors of 0.99 and 1.11 [Cornelis et al. 2026, Section 3.2 Zero-Shot, ‘3.2.2 Genotype Varying’].

An error of 0.99 or 1.11 is about as large as the variation of the true velocity over the embryo. The advantage over the small network is large, 0.23 and 0.36, but it is an advantage among predictions whose error is as large as the differences of the velocity from place to place (Figure 5). The number does not show whether the pattern or only the strength of the movement is wrong. In spz nearly all movement of the tissue is absent [Cornelis et al. 2026, Section 3.2 Zero-Shot, ‘3.2.2 Genotype Varying’]. In twi two of the main movements are missing, and a third, the flow of the germ band, is kept [Cornelis et al. 2026, Section 3.2 Zero-Shot, ‘3.2.2 Genotype Varying’].

**Figure 5.** In the two stronger mutants, the error of the best model is about as large as the variation of the true velocity. The points show the error of the pretrained Walrus and of the small network from scratch over the first 15 predicted frames, in measured embryos under three conditions, and the line at 1 marks the error of a constant equal to the mean of the true frame. This constant uses the frame that is to be predicted, so it is a scale and not a forecast. *Try:* switch between the advantage over the small network and the distance from the line at 1. *Simplified:* only two networks and the conditions with published values are shown, each value is one mean over two to six embryos, and the values of the small network in the mutants are computed from the published differences.

Two more facts belong to the result. The version that performed best was trained for 100 additional rounds with another loss, which scores a group of four predictions [Cornelis et al. 2026, Section 2.2 Models and Training, ‘Training Setup’], and it averages four predictions. The small network has neither. For these two mutants, the text gives no numbers for Walrus from scratch, so the part of the pretraining in the advantage cannot be calculated. Two of the four authors of the study, Irina Espejo [McCabe et al. 2025, Walrus: A Cross-domain Foundation Model for Continuum Dynamics] and Payel Mukhopadhyay [McCabe et al. 2025, Walrus: A Cross-domain Foundation Model for Continuum Dynamics], are also authors of the paper on Walrus. The study also names the same foundations and the same grant [Cornelis et al. 2026, Acknowledgments] as the paper on Walrus. The study is therefore not an independent test.

**To remember.** A model can be the best of all and still have an error as large as the variation of the quantity. Look at the error itself, at its scale, and at the error of the simplest forecast that could really be made, before you look at the ranking. And a model can be far better than its own control and still only equal a small network by the same measure.

### Aneurysms without a control

In the study of aneurysms from the introduction, a network with 51 million weights was pretrained on 101 aneurysms placed on a standard vessel [Garnier et al. 2025, Figure 1], and fine-tuned on 13 vessels with the shapes of patients, each with up to six inflow waveforms. Everything is simulated, and there is one kind of physics, the flow of blood. By the wording of this lecture it is a pretrained model and no foundation model.

On five aneurysms of a public challenge, which neither step had used, the mean error of the velocity inside the bulge was 5.4 mm/s [Garnier et al. 2025, Section 4 Results and Discussion]. The wall shear stress, averaged over time and over the bulge, was less accurate. In one aneurysm with 3.34 Pa the prediction differed by 1.17 Pa, and in the other four, with a mean of 0.29 Pa, by 0.11 Pa [Garnier et al. 2025, Section 4.2 Risk metric analysis]. Both are more than a third of the value. In this study and in the other studies of vessels in this section, the authors tested their own networks.

The paper reports no network that was trained from scratch on the 13 vessels alone. The errors show how good the finished model is, and not whether the 101 standard cases contributed to it. A related study suggests how large such a contribution might be. For artificial aneurysm shapes, a network that was trained on 14,000 cheap steady simulations at the same time as on 100 pulsating ones had a relative error of the wall shear stress of 35%, against 61% without the steady ones [Sheng et al. 2026, Table in IV-A Performance Comparison]. With 520 pulsating cases the errors were 30% and 37% (Sheng et al. 2026). The paper also gives a second measure, which divides by the largest stress of the case [Sheng et al. 2026, III-H Metrics] and yields much smaller numbers, 3.85% against 6.56% with 100 cases. This is joint training, and no pretraining followed by fine-tuning, but the pattern is that of §5: related simulations help most when the target cases are few.

**To remember.** An accurate pretrained model does not prove that the pretraining was useful. Without a control from scratch, the study supports a statement about the model only.

### Coronary arteries with a control

Two studies with vessels of patients do contain a control. In the first (Sun et al. 2025), a network for the shape of coronary arteries was pretrained on artificial vessels, without solved cases, by requiring that pressure and flow obey a one-dimensional flow equation. A small additional network was then trained to predict which of 634 narrowed vessels would later be linked to a cardiovascular event. The task is a yes-or-no question about the future, and no flow field. The vessels were divided into five parts, and each part was used once for testing. For each division, 40,000 artificial vessels were made from the vessels used for training [Sun et al. 2025, Dataset] and from vessels without a narrowing. The 200,000 that the paper names in its summary are the sum over the five divisions.

The quality is measured by the area under the curve (AUC), the probability that a vessel with a later event receives a higher value than one without. It was 0.72 with pretraining and 0.68 from scratch [Sun et al. 2025, Table 5]. A value of 0.5 would be chance. The 95% interval of the pretrained network, 0.66 to 0.78 [Sun et al. 2025, Table 1], contains the value of the control. For two other measures the control lies outside the interval of the pretrained network. The share of correct answers was 0.76, with an interval from 0.70 to 0.81 [Sun et al. 2025, Table 1], against 0.67 from scratch. But 458 of the 634 vessels had no event [Sun et al. 2025, Dataset], so the constant answer “no event” would be correct for a share of 0.72, which lies inside this interval and above the control. The share of correct answers therefore says little here, and the AUC and the F1 score, which combines missed events and false alarms, are the values to look at. The F1 score was 0.60, with an interval of 0.59 to 0.61, against 0.54 from scratch. The area under the precision–recall curve rates how completely the vessels with an event are found, and with how few false alarms. It was 0.50 with pretraining and 0.41 from scratch [Sun et al. 2025, Table 5], where a random order of the vessels would give about 0.28. We found no statement on the calibration, that is, on whether about three in ten vessels with a predicted risk of 30% later have an event. Whether the control lies inside or outside the interval of the other network does not decide whether the two differ, because both were tested on the same vessels. This needs a direct test of the difference, and we found none. The vessels came from one retrospective analysis of a trial, and the authors name external validation as future work [Sun et al. 2025, Discussion]. The description leaves open whether several vessels of one patient were kept in the same part, and whether each network was pretrained only on the artificial vessels of its own division.

> **Calculation.** Constant answer “no event” for the narrowed vessels: 634 vessels, 176 with an event and 458 without; 458 ÷ 634 = 0.72

> **Calculation.** Precision–recall area of a random order: Share of vessels with an event: 176 ÷ 634 = 0.28

In the second study, a network was pretrained on the shapes of 8,449 blood vessels, without any flow (Suk et al. 2025). It then had to assign each point of the wall to a region of low, medium, or high wall shear stress, which had been computed by simulation in 49 coronary arteries. The share of correct points rose from 0.42 to 0.46 with pretraining [Suk et al. 2025, Table 2], where chance would give 0.33. This difference was significant in the test of the authors [Suk et al. 2025, Section 5.2 Fine-tuning], with p = 0.016. When both networks were also told the local radius, the values were 0.51 and 0.53, and the difference was no longer significant [Suk et al. 2025, Section 5.2 Fine-tuning, ‘Local artery radius as input’]. One additional, well-chosen input helped more than the pretraining. The authors also calculated the shape quantity of the pretraining directly and gave it to the network without pretraining. It then reached 0.47 [Suk et al. 2025, Table 2], no significant difference [Suk et al. 2025, Section 5.2 Fine-tuning, ‘Computed heat kernel signature’] from the 0.46 of the pretrained one. The radius follows from the shape, so it was no missing information in the sense of §2, but the result suggests testing better inputs before a longer pretraining. Even the best network was wrong for almost half of the points. The control is also not the same network. The pretrained part, whose weights stay fixed, is added to a network like that of the control [Suk et al. 2025, Section 4.3 Fine-tuning], so the pretrained network is about twice as large, with two parts of about a million weights each [Suk et al. 2025, Section 5 Experiments].

Both studies point towards a benefit, and neither establishes it. Each rests on one collection of vessels that was used for training and testing in turn, and the result depends on the measure in the first and on the inputs in the second. In the second, size and pretraining also change together. Neither of them concerns many kinds of physics.

**To remember.** For vessels of patients, the evidence we hold consists of a study without a control and two whose result depends on the measure or on the inputs. None of them tests pretraining on many kinds of physics.

### An evaluation sheet

The studies in this lecture differ in what they tested and in what they left open, and such gaps are easily overlooked when only the errors are compared. Seven entries make them visible. The other lectures of the series refer to this sheet, and it serves equally for planning a test of one’s own. The last column fills it in for the second study of coronary arteries, by Suk et al. (Suk et al. 2025).

| Entry                         | What to write down                                                                                                                                             | Suk et al., with and without pretraining                                                                                                                                                                                                                                                                                                                                                   |
|:------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Task and quantity             | what is predicted, for which places and times, and in which unit                                                                                               | for each point of the wall, whether the averaged wall shear stress is low, medium, or high compared with the rest of the same artery [Suk et al. 2025, Section 3.1 Coronary artery wall shear stress]. No value in pascal                                                                                                                                                                  |
| Inputs known in use           | everything that the model receives, and whether it is available before the prediction                                                                          | shape of the wall, mean and scatter of the inflow over time, kind of artery, distances to both ends [Suk et al. 2025, Section 5.2 Fine-tuning]. In a second test also the local radius                                                                                                                                                                                                     |
| Unit of the split             | what is kept together: a simulation, a vessel, a patient, or a hospital, and what each group was used for: training, choice of the settings, or the final test | the patient: arteries of one person were never in both parts [Suk et al. 2025, Section 5.2 Fine-tuning]. Eight rounds with six test arteries each, no separate group of patients                                                                                                                                                                                                           |
| Reference and its uncertainty | a solver or a measurement, and its own error                                                                                                                   | earlier flow simulations. We found no error for them. The authors remark that such simulations depend on the grid, the boundary conditions, and the team [Suk et al. 2025, Section 1 Introduction]                                                                                                                                                                                         |
| Rival and its tuning          | the same network from scratch, the best simple rival, and the effort spent on each                                                                             | the same network without the pretrained part, half as large, with the same settings [Suk et al. 2025, Section 5.2 Fine-tuning]. We found no statement on how the settings were chosen, and no simple rival without a network                                                                                                                                                               |
| Error                         | in the wanted quantity, for each group, with a test of the difference                                                                                          | 46 against 42% of the points correct (p = 0.016), with the radius 53 against 51% (p = 0.166). With the shape quantity calculated directly, the network without pretraining had 47%, against 46% for the pretrained one without it (p = 0.747). Guessing gives 33%                                                                                                                          |
| Cost                          | solved cases, training, and one prediction, with the hardware                                                                                                  | 49 simulated arteries, whose cost is not stated. Training about 2 h 47 min [Suk et al. 2025, Section 5.2 Fine-tuning], pretraining before it about 15 h 32 min [Suk et al. 2025, Section 5.1 Pre-training], on one kind of graphics card [Suk et al. 2025, Section 5 Experiments] (A40). A time for one prediction is given for the pretrained part only, and not for the complete network |

The evaluation sheet, filled in for one study. The first two columns are ours. “We found no” refers to the text of the preprint.

The filled sheet states what this study supports. For arteries like these 49, and measured against simulations, a network with a part pretrained on shapes assigned 4 percentage points more of the wall correctly than a network half as large without it, and with the radius as an input the advantage was no longer significant. The sheet also states what stays open: the value of the stress in pascal, the agreement with the living artery, and the comparison with a simple rule, for example one that uses the radius alone.

**To remember.** Fill in the sheet before you compare two studies, and before you begin a test of your own. An entry that stays empty limits the conclusion.

## 8. Summary

**In short.** A model pretrained on many simulated systems has to find out which equation it faces, for example from past frames. Fine-tuning it can need fewer solved cases than training from scratch, but the size of the saving depends on the comparison. In the largest set of simulated tasks that we hold, it falls from about 50 against another network to about 11 against a smaller network of the same architecture, and to about 4 for new equations. Pretraining can also do harm. The control from scratch shows whether it helped, and the best simple rival whether the model is worth using. No paper we hold shows that pretraining on many kinds of physics helps with a patient.

- **The equation behind the data.** A model for many systems must obtain the law from a formula, from solved examples, or from past frames. If none of these is available, the constants must be given as numbers, be visible in the present state, or be the same in all target cases, so that fine-tuning can teach them.
- **Two profiles.** Two arteries of the family show the same profile at different moments and differ by almost a third 0.1 s later. With one frame, the best single answer in the mean square is an average of the possible futures. A second frame reveals pressure gradient and viscosity while the flow is changing, if the change is much larger than the error of the measurement and if density, radius, the time between the frames, and the form of the law are known.
- **Pairs of times.** A simulated film of 11 frames gives 66 training pairs. They add examples and no new systems, and they are valid only if nothing depends on the clock without being an input.
- **What was saved.** On 15 simulated tasks, measured by its authors, Poseidon-L needed a median of 50 times fewer cases than an FNO, and 11 times fewer than its own architecture from scratch, which is 16 times smaller. For the nine tasks with new equations the second factor is 4, and for the small pretrained version it is 2. In the medians, the saving of Poseidon-L falls from other data of a known equation over an added process to another equation.
- **Where it did not help.** In a benchmark on simulated data, the error was larger after pretraining in 15 of 40 combinations of network and equation. The mean over all 40 is a loss of 2.3%, and without one extreme value a gain of 2.7%, so it shows neither a usual harm nor a usual help. A convolutional network with the same pretraining as Poseidon needed more cases than its smaller version from scratch on 8 of 15 tasks. Where pretraining helped, the gain mostly shrank as target cases were added.
- **The price.** A collection of simulations made only for pretraining would repay itself after 113 and 385 target tasks in our two examples, if all simulations cost the same. Other published factors give numbers from about 20 to about 5,000.
- **Living tissue.** In measured films of three ordinary embryos at the temperature of the training, pretraining brought no gain. In two embryos at a lower temperature the pretrained model was far better than its architecture from scratch, but in the first frames, by the main measure, only about as good as a small network. On the two mutants that differ most from ordinary embryos it was best, with errors about as large as the variation of the true velocity. The study of aneurysms has no control. The two of coronary arteries favour pretraining by some comparisons and not clearly by others.

The question to ask of every claim is therefore the same: fewer cases than which network, with how much target data, at which error, for an equation that was or was not in the pretraining, and measured by whom. The evaluation sheet at the end of §7 adds the inputs, the split, the reference, and the cost.

## 9. Open questions

- **How much of the saving is due to pretraining and how much to size?** In the largest comparison we found, no control from scratch has the size of the large pretrained model. A control of equal size and equal tuning on the same tasks would answer the question.
- **Can the benefit be predicted before the target data are computed?** The study of wings speaks of compatibility between source and target [Bhargav et al. 2026, Section 4 Conclusion], and its authors see its prediction as an open task. No measure of distance between two systems is known to us that does this reliably.
- **What have the models learned?** The authors of the benchmark write that their error patterns do not explain it [Chu et al. 2026, Section 5 Discussion, ‘Limitations and next steps’]. Whether such a network recognises a viscosity, or only films that look alike, is not settled.
- **Does pretraining on many kinds of physics help with vessels of patients?** A test would need real vessel shapes, pulsating flow, a way to give the model the conditions at the inlet and the outlets (§3), the control from scratch, a reduced model as a second rival, and patients from another hospital. We hold no such study.

## 10. Check yourself

**One question.** A pretrained network needs 50 times fewer solved cases than another network. Does this show what the pretraining saved?

Answer

No. The two networks differ in more than the pretraining, for example in their design and size. The fair comparison is the same architecture with the same size, trained from scratch on the same cases, with the same effort in training and tuning. Against a smaller network of its own architecture, the saving of Poseidon-L fell from about 50 to about 11, and for new equations to about 4.

**Explain**

1.  A model receives one velocity profile of an artery and is asked for the profile 0.1 s later. The profile is measured without error. Why can the answer still be wrong for every artery of the family?
2.  A paper reports 5 million training examples from 80,000 simulations. Why is this not the same as 5 million simulations, and for which property of a model does the difference matter most?

**Estimate**

3.  A third artery has the radius of the first but half its pressure gradient and half its viscosity. Both flows start from rest. At what moment does it show the profile that the first artery has after 0.2 s?
4.  A reference network needs 1,024 cases for a certain error. On the same task, a pretrained network has a gain of 40, and the same architecture from scratch a gain of 8. How many cases does each of the two need, and what is the saving that can be connected with pretraining?
5.  A group considers computing 30,000 simulations to pretrain a model for vessels. It expects that each new task then needs 50 simulations instead of 200. After how many tasks are the simulations repaid, and which cost is missing in this calculation?

**Diagnose**

6.  An abstract says: “Our foundation model needs 30 times fewer simulations.” The comparison network is of another kind and was trained from scratch. Which number do you look for in the tables, and what may remain of the factor?
7.  A network was trained on all pairs of times from films of pulsating flow in many arteries. Its input is the present profile and the interval. Its predictions always look too smooth, and the peak of the beat is missing. Name the most likely cause, and a test that separates it from other causes.
8.  A pretrained model has the smallest error of six networks on measured films. The error is 1.05, relative to the variation of the field. What do you conclude?

**Decide**

9.  You need the wall shear stress in aneurysms and can afford 60 simulations. A published model was pretrained on gas flows and mixing fluids in square domains. Is a test worthwhile, and how do you divide the 60 cases?
10. You may improve the training set of a model that must handle different viscosities. Either you use all pairs of times instead of neighbouring frames, or you compute as many films again with other viscosities. Which do you choose?

**Research**

11. Poseidon-L was compared with a control 16 times smaller, and Poseidon-T with a control twice as large. Which experiments would separate the effect of pretraining from that of size, and what would you keep equal?

Answers

1.  Arteries with different pressure gradients and viscosities pass through the same profile at different moments. The best answer in the mean square is the average of their next profiles, which need not agree with any of them (§2).
2.  The pairs are cut from the same films and share initial state and constants. They teach the network to predict over many intervals. For new constants, shapes, or equations, separate simulations in which these differ are needed (§3).
3.  After 0.4 s. With half the viscosity and half the pressure gradient, every change takes twice as long, and the steady profile is the same (§2).
4.  1,024 ÷ 40 = 26 cases and 1,024 ÷ 8 = 128 cases. The saving against the same architecture is 5 times. It belongs to pretraining only if size and tuning are equal as well (§4).
5.  Each task saves 150 simulations, so 30,000 ÷ 150 = 200 tasks, if a simulation for the pretraining costs as much as one of the task. The computing time of the pretraining and the fine-tuning, and the control from scratch, are missing (§6).
6.  The gain of the same architecture without pretraining. If it is, for example, 6 on the same scale, a factor of 5 remains. For equations that were not in the pretraining it can be close to 1 (§4).
7.  The waveforms of the films differ, and the input does not contain them. Similar profiles are therefore followed by different continuations, and the network has learned their average. It needs the waveform at the inlet between the two moments as an input. The position in the beat is enough only if all films have the same waveform and heart rate (§3). Other causes can smooth a peak as well, for example a network that is too small or a prediction that is assembled from many short steps. To separate them, train the same network again with the waveform as an additional input and change nothing else. If the peak appears, the missing input was the cause. If it does not, test a larger network, and compare one long interval with many short ones.
8.  The model is the best of the six, but its error is slightly larger than the variation of the true field, whatever the ranking says. An error of 1 belongs to a constant equal to the mean of the true field. This is a scale and not a rival, because nobody knows this mean before the measurement. Whether the model is better than a forecast that could really be made, such as repeating the last frame, has to be tested separately. The number alone does not show whether some feature, such as the direction of the movement, is right (§7).
9.  A test can be worthwhile because the cases are few and expensive, and the chances are moderate, because curved walls, pulsation, and three dimensions were not in the pretraining. Keep a part, for example 20, for the final test, and use the other 40 for training and for the choice of the settings. Train the same architecture from scratch on the same 40, which shows whether the pretraining helped. Train a small network of another kind as well and compare with a reduced model, which shows whether the pretrained model is worth using (§5, §6).
10. The new films. More pairs from the same films show no new viscosity. If the model has only one frame as input, the viscosity must also be given to it (§2, §3).
11. The same architecture from scratch with 21 and with 629 million weights, on the same tasks, with the same target cases, the same number of attempts at tuning, and several random starts. If the large network from scratch comes close to the pretrained one of the same size, pretraining contributes little at this size, and the size explains most of the saving of Poseidon-L. If the pretrained one is better at both sizes, pretraining contributes, and the two savings show whether its contribution depends on the size. The error should also be read at levels below that of the FNO (§4).

## 11. Limits of the evidence

**In short.** Nearly all comparisons in this lecture are simulated, and most were made by the authors of one of the models. Our own factors are ratios of rounded published values. The two arteries show how frames carry information and are no evidence about trained networks. The measured studies are small.

- **The savings are ours to a degree.** The papers publish gains against an FNO. We divided them. The ratio holds at the error of the FNO, and for some tasks rounding alone changes it by a fifth.
- **The controls are not perfect.** For Poseidon they differ in size and in the length of training, and for the convolutional network in size. For the benchmark, size is equal, and the text states nothing about the training budget. In one study of coronary arteries the control is about half as large as the pretrained network.
- **Curves without numbers.** The studies of breaking materials, the comparison of Walrus with itself, and a part of those of MPP show their results as curves. We repeat what the text says about them and give no values.
- **The collection of papers is incomplete.** The table in §5 contains the papers we held in December 2026. Studies in which pretraining failed are less likely to be published.
- **The artery is no evidence for networks.** It shows which information a frame contains. Whether a trained network uses this information has to be tested.
- **The vessels were not measured.** In the studies of vessels the reference is a simulation or, in one of them, a later event. We found no comparison of a predicted pressure, velocity, or wall shear stress with one measured in the same vessel.
- **The measured studies are small.** The embryo study has two to nine embryos for each condition. The studies of coronary arteries have no external test. Several of the papers are preprints or workshop papers.

**To remember.** Transfer the questions of this lecture to a new model, and not its factors. The factor for your task is known only after you have run the control from scratch on it.

Table of evidence

| Result                                                                                     | Source                                                         | Kind of evidence                                                                              | Cases and check                                                                  |
|:-------------------------------------------------------------------------------------------|:---------------------------------------------------------------|:----------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|
| Equal frames of two arteries, pressure gradient and viscosity from two profiles            | ours                                                           | calculation                                                                                   | exact solution                                                                   |
| One frame is not enough for motion at unknown speed                                        | McCabe et al. 2025                                             | authors’ own test                                                                             | one simulated equation                                                           |
| Savings of Poseidon against FNO and scOT                                                   | Herde et al. 2024, ratios ours                                 | authors’ own method                                                                           | 15 simulated tasks                                                               |
| CNO and DPOT with and without pretraining                                                  | Herde et al. 2024, ratios ours                                 | one network of the authors, one of others                                                     | 15 and 7 simulated tasks                                                         |
| Error larger in 15 of 40 combinations, mean close to zero                                  | Chu et al. 2026                                                | preprint, benchmark                                                                           | 8 simulated equations, 50 test films per condition                               |
| Gain on materials at most twofold in the mean squared error, one network worse on fracture | Rautela et al. 2026b                                           | benchmark, one model by an author                                                             | 2 simulated problems                                                             |
| Error twice as large with 16 cases after pretraining on related equations                  | Farazpay and Bora 2026                                         | preprint, own small network                                                                   | 3 targets in one dimension, 15 runs for each                                     |
| Fewer cases on the equations of the pretraining, no consistent gain on new ones            | Kotchourko et al. 2025                                         | own pretraining                                                                               | 3 and 4 simulated equations                                                      |
| Gain falls with target data                                                                | Bhargav et al. 2026, Subramanian et al. 2023, Zhou et al. 2026 | own pretraining                                                                               | steady flows and simple equations, simulated                                     |
| Force estimated better, buoyancy not                                                       | McCabe et al. 2023                                             | authors’ own method                                                                           | simulated flows                                                                  |
| Embryos                                                                                    | Cornelis et al. 2026                                           | workshop paper, two authors and funding shared with the paper on Walrus, not independent (§7) | measured, 2 to 9 embryos for each condition                                      |
| Aneurysms, no control                                                                      | Garnier et al. 2025                                            | authors’ own method                                                                           | simulated, 5 test aneurysms                                                      |
| Steady cases added to pulsating ones                                                       | Sheng et al. 2026                                              | authors’ own method                                                                           | simulated, artificial shapes, data divided 9 to 1 into training and test         |
| Cardiovascular events                                                                      | Sun et al. 2025                                                | authors’ own method, retrospective                                                            | 634 vessels, cross-validation only, no direct test                               |
| Regions of wall shear stress                                                               | Suk et al. 2025                                                | authors’ own method                                                                           | 49 vessels of patients, simulated stress, cross-validation only, smaller control |

## Further reading

- Herde et al., *Poseidon* (2024): the models of §3 and §4. Read Table 1 together with the tables of the appendix that contain the networks from scratch (Herde et al. 2024).
- McCabe et al., *Multiple physics pretraining* (2023): the idea of learning the law from past frames, with a control from scratch in every experiment (McCabe et al. 2023).
- McCabe et al., *Walrus* (2025), appendix on history and single frames: the experiment of §2 (McCabe et al. 2025).
- Chu et al. (2026): the benchmark of §5, with conditions inside and outside the training range (Chu et al. 2026).
- Bhargav et al. (2026): a short and careful study of how the gain depends on target data and on the kind of change (Bhargav et al. 2026).
- Background module M5 §4, §6, §7, and §10 for the equations of blood flow, steady and pulsating flow in a tube, and a substance carried by the flow.

## References

- Bhargav et al. 2026. How Does Distribution Shift Shape Pretraining Gains in Neural PDE Surrogates?. https://arxiv.org/abs/2609.20814
- Chu et al. 2026. Do Physics Foundation Models Learn Generalizable Physics? A Bias-Aware Benchmark Across Physical Regimes and Distribution Shifts. https://arxiv.org/abs/2605.29283
- Cornelis et al. 2026. From Simulated Fluids to Living Tissue: Zero-Shot Foundation Model Transfer to Perturbed Embryos. https://arxiv.org/abs/2610.16236
- Farazpay and Bora 2026. When Known Physics Helps Neural PDE Models: Residual Constraints Out-Regularize Generic Priors for Nonlinear Dynamics. https://arxiv.org/abs/2609.34012
- Garnier et al. 2025. Graph Deep Learning for Intracranial Aneurysm Blood Flow Simulation and Risk Assessment. https://arxiv.org/abs/2512.09013
- Hao et al. 2024. DPOT: Auto-Regressive Denoising Operator Transformer for Large-Scale PDE Pre-Training. https://arxiv.org/abs/2403.03542
- Herde et al. 2024. Poseidon: Efficient Foundation Models for PDEs. https://arxiv.org/abs/2405.19101
- Kotchourko et al. 2025. Residuals Are Not Enough: Limits of Physics-Informed Pre-Training for Scientific Foundation Models. https://arxiv.org/abs/2503.19081
- Liu et al. 2024b. PROSE-FD: A Multimodal PDE Foundation Model for Learning Multiple Operators for Forecasting Fluid Dynamics. https://arxiv.org/abs/2409.09811
- McCabe et al. 2023. Multiple Physics Pretraining for Physical Surrogate Models. https://arxiv.org/abs/2310.02994
- McCabe et al. 2025. Walrus: A Cross-Domain Foundation Model for Continuum Dynamics. https://arxiv.org/abs/2511.15684
- Ohana et al. 2024. The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning. https://arxiv.org/abs/2412.00568
- Rautela et al. 2026b. Out-of-distribution transfer of PDE foundation models to material dynamics under extreme loading. https://arxiv.org/abs/2603.04354
- Sheng et al. 2026. Real-Time Pulsatile Flow Prediction for Realistic, Diverse Intracranial Aneurysm Morphologies using a Graph Transformer and Steady-Flow Data Augmentation. https://arxiv.org/abs/2601.19876
- Subramanian et al. 2023. Towards Foundation Models for Scientific Machine Learning: Characterizing Scaling and Transfer Behavior. https://arxiv.org/abs/2306.00258
- Suk et al. 2025. GReAT: leveraging geometric artery data to improve wall shear stress assessment. https://arxiv.org/abs/2508.19030
- Sun et al. 2025. Physics-informed self-supervised learning for predictive modeling of coronary artery digital twins. https://arxiv.org/abs/2512.03055
- Takamoto et al. 2022. PDEBENCH: An Extensive Benchmark for Scientific Machine Learning. https://arxiv.org/abs/2210.07182
- Yang et al. 2023a. In-Context Operator Learning with Data Prompts for Differential Equation Problems. https://arxiv.org/abs/2304.07993
- Zhou et al. 2026b. Cross-Domain Pretraining for Steady-State Neural CFD Surrogates. https://arxiv.org/abs/2610.10398
