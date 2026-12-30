# The heart joined to the circulation

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm7-multiscale-coupling/ · Version 0.15 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Shi et al. 2011, Multi-scale modelling], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture joins a model of the heart to a model of the circulation around it. It explains what the two exchange at their border, how short the time steps have to be, how much of the circulation a question needs, and how one sees that a calculation is finished. It then looks at published models of the whole heart, at a prediction in one patient, and at the nerves that regulate the pressure. Choose a depth at the top of the page: Intuition (a short summary of each section), Mechanism (the default, with formulas and worked numbers), or Research (the same text as Mechanism). Closed boxes hold further details, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note with the source on which it rests. Lecture 3 gives the lumped models and the smaller closed loop used here, and its §§2 and 4 are enough to follow this lecture. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

Suppose you have a detailed model of a beating heart, with its shape taken from images and its muscle fibre by fibre. Now ask it how much blood it pumps. It cannot answer alone. The amount depends on the pressure in the arteries that it has to overcome, and on the blood that the veins bring back. Both depend on what the heart pumped a few beats before.

A detailed model therefore needs surroundings: a simpler model of the rest of the circulation, joined to it at its borders. This lecture explains how the two are joined. Most of its problems can be seen, and calculated, with small models. The same questions then return for a simulation that needs a large computer.

**Running example.** The made-up adult of Lectures 1 and 3 returns: 72 beats per minute, 70 mL per beat, and a total resistance of 1.00 mmHg·s/mL. The left ventricle fills to 134 mL and empties to 64 mL. In this lecture the adult gets a right heart, lungs, and later nerves. The values are chosen to be of the usual size and come from different groups. They do not describe anyone in particular.

**Outline.** §1 describes what two models tell each other at a border. §2 calculates how often they have to do so. §3 asks how much of the circulation a question needs. §4 closes the loop through both sides of the heart and shows when such a calculation is finished. §5 looks at published models of the whole heart, and at one patient in whom a prediction could be compared with a later measurement. §6 adds the nerves that regulate the pressure. How the heart and the vessels change over weeks and months is the subject of Lecture 9.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

The surroundings of a detailed model are part of the model. Whoever chooses them also chooses part of the answer.

## Background

**In short.** The right heart pumps blood through the lungs, the left heart pumps it through the rest of the body, and each receives what the other has sent. How much a ventricle ejects depends on its filling and on its load. Only the part of the blood that stretches the walls creates pressure.

**Two pumps in a circle.** The heart has two sides. The right ventricle sends blood through the lungs, and the left ventricle sends it through the body. Above each ventricle lies an atrium, a smaller chamber that collects the returning blood. The two sides stand in one circle, so each depends on the other. Valves let the blood pass in one direction only.

**One beat.** In systole the ventricles contract, and in diastole they fill. The stroke volume is the filled volume minus the emptied volume. The ejection fraction is the stroke volume divided by the filled volume.

**Filling and load.** A ventricle that is filled more before the beat ejects more. This filling is its preload. A ventricle that has to eject against a higher pressure ejects less. This load is its afterload. Lecture 3 §4 explains both with a chamber that becomes stiffer and softer during the beat.

**Lumped models.** A *lumped model*, also written 0D, gives a whole part of the circulation one pressure and one volume. The Windkessel is its simplest form: a store for the blood and a resistance behind it (see Lecture 3 §2).

**Blood that stretches.** Most of the blood fills the vessels without stretching their walls. It is called *unstressed*. Only the rest, the *stressed* volume, creates pressure. A model that knows only pressures and flows needs only the stressed part. This becomes important in §6, because nerves can move blood from one part to the other by tightening the veins.

Filling and load are not properties of the heart alone. The heart and the circulation around it decide them together, so neither can be read from a model of the heart by itself.

## 1. What crosses the border

**In short.** At each border the two models exchange two numbers, a flow and a pressure. One model gives the flow and receives the pressure, the other does the reverse. A model in three dimensions needs more than these two numbers, and what is missing is an assumption.

### One value each way

Cut the aorta a few centimetres behind the heart. On one side lies the detailed model, on the other a lumped model of the arteries. Two statements must hold at the cut: what leaves one side enters the other, and both sides see the same pressure.

If both numbers were prescribed to the detailed model, nothing would be left for the arteries to say. So each side receives one number and answers with the other. A review states the rule for the usual flows, which are slower than the pressure wave: each model needs one condition on each side [Shi et al. 2011, Multi-scale modelling]. An example in the same review is the filling of a left ventricle. There the lumped model gave the pressure [Shi et al. 2011, Multi-scale modelling], and the detailed model answered with the flow.

Who gives which number? The simplest choice follows the lumped model. If a store lies at the border, its volume, and with it its pressure, is known at every moment. It then gives the pressure and waits for the flow. If the inertia of a column of blood lies at the border, its flow is known, and it waits for the pressure.

### What one number leaves open

For the lumped model, one pressure and one flow are everything. For a model in three dimensions they are little. A flow of 84 mL/s does not say how fast the blood moves in the middle of the vessel and how fast near the wall. A pressure of 90 mmHg does not say whether it is the same over the whole cross-section. The missing part has to be assumed. Usual assumptions are the speeds of a pulsating flow in a long tube [Shi et al. 2011, Multi-scale modelling], or a pressure that is even over the cross-section.

Such an assumption is false near a bend or a branch. It is therefore made at some distance from the place of interest. How long a flow needs to develop in a straight tube is calculated in Lecture 2 §4, and what happens when blood flows back through an open end is explained in Lecture 5 §4.

At the wall of a heart chamber the exchange has the same form. The lumped model of the blood gives one pressure for the whole inner surface, and the wall answers with the volume that it encloses. One even pressure is the common choice [Brown et al. 2025, Section 5.2 Mechanical boundary conditions]. The model then knows how much blood the chamber moves, and nothing about how the blood flows inside.

### Which pressure

A pressure gauge that faces the stream shows more than one that lies along the wall, because it also stops the moving blood. The first shows the *total* pressure, the second the *static* pressure. When two models are joined, both have to mean the same one.

In the wide aorta of our adult the choice hardly matters. At the peak of the flow the two pressures differ by 0.8 mmHg.Pressure that the motion stands for \| At the peak 367 mL/s through 8.04 cm² gives 0.456 m/s \| ½ × 1060 × 0.456² Pa = 110 Pa = 0.83 mmHg If the same flow has to pass an opening of half the diameter, the difference is 13 mmHg.The same flow at half the diameter \| A quarter of the area, four times the speed: 1.82 m/s \| 4² = 16 times the pressure: 16 × 0.83 = 13 mmHg A border should therefore not lie in a narrow place, such as a valve or a narrowed vessel.

At each border one model gives the flow and the other the pressure. Everything else that a detailed model needs there is an assumption, so place the border away from narrow places and away from the region you ask about.

## 2. Exchange step by step

**In short.** Two programs can run in turns, each with the last value of the other. The answer then always comes a little late. In the arrangement that we calculate, a time step that is too long makes the calculation fail: each correction is larger than the error that it should remove, and the error grows. In other arrangements a shorter step does not help. For 5 cm of a rigid aorta, with one exchange per step, our calculation gives about 20 ms as the longest step. If the exchange is repeated within each step until both agree, the limit is only half as long, unless the corrections are damped. A stable step can still be an inaccurate one.

### An example by hand

Let 5 cm of a rigid aorta stand for the detailed model. Its blood has inertia, and a pressure difference is needed to speed it up. With the flow $Q$, the pressures $p_{\mathrm{in}}$ and $p_{\mathrm{out}}$ at the two ends, the inertance $L$, and a small resistance $R$,

$$
L\,\frac{\mathrm dQ}{\mathrm dt} + R\,Q = p_{\mathrm{in}} - p_{\mathrm{out}}, \qquad p_{\mathrm{out}} = Z_c\,Q + p_C .
$$

The second equation is the lumped model behind the cut, a Windkessel with the entrance resistance $Z_c = 0.05$ mmHg·s/mL and the pressure $p_C$ of its store (see Lecture 3 §2). The inertance of the segment is 0.0005 mmHg·s²/mL,Inertance of the segment \| Density × length ÷ cross-section: 1060 × 0.05 ÷ (8.04 × 10⁻⁴) Pa·s²/m³ \| = 0.0005 mmHg·s²/mL and for $R$ we take 0.001 mmHg·s/mL. The inlet pressure is given.

Now two programs share the work. The first advances the segment by a time step $\Delta t$, always with the flow at the end of the step in its own equation. For $p_{\mathrm{out}}$ it uses what the second program reported last, a value from the step before. This is one exchange per step.

What happens to a small error $e$ in the flow? The store hardly notices it, so leave $p_C$ alone for the moment. The old error has raised the outlet pressure by $Z_c\,e_{\mathrm{old}}$, and the segment reacts:

$$
\frac{L}{\Delta t}\,(e_{\mathrm{new}} - e_{\mathrm{old}}) + R\,e_{\mathrm{new}} = -Z_c\,e_{\mathrm{old}}
\quad\Rightarrow\quad
\frac{e_{\mathrm{new}}}{e_{\mathrm{old}}} = \frac{L/\Delta t - Z_c}{L/\Delta t + R} .
$$

| Time step | $L/\Delta t$ | Factor per step | What the error does                 |
|:----------|:--------|:----------------|:------------------------------------|
| 5 ms      | 0.100   | 0.50            | halves in every step                |
| 10 ms     | 0.050   | 0.00            | disappears at once                  |
| 15 ms     | 0.033   | −0.49           | changes its sign and shrinks        |
| 30 ms     | 0.017   | −1.89           | changes its sign and almost doubles |

One exchange per step at the outlet of the rigid segment. Our calculation, without the store.

At 5 ms the outlet pushes back gently.Factor per step at 5 ms \| Inertance ÷ step: 0.0005 ÷ 0.005 = 0.100 \| (0.100 − 0.050) ÷ (0.100 + 0.001) = 0.50 At 30 ms the late answer acts for so long that it turns the error around and makes it larger.Factor per step at 30 ms \| Inertance ÷ step: 0.0005 ÷ 0.030 = 0.0167 \| (0.0167 − 0.050) ÷ (0.0167 + 0.001) = −1.89 After ten such steps it is more than five hundred times as large.

### Where the limit lies

The error stops shrinking when the factor reaches −1. In our example this happens at a step of about 20 ms.Longest stable step \| The factor is −1 if 0.0005 ÷ step − 0.050 = −(0.0005 ÷ step + 0.001) \| 2 × 0.0005 ÷ (0.050 − 0.001) \| = 0.0204 s = 20.4 ms With the store included the limit is 18 ms.

The number can be remembered without the formula. It equals the time in which a pulse wave of 5 m/s would run through 5 cm of aorta and back.A pulse wave to the end and back \| 2 × 0.05 m ÷ 5 m/s = 0.02 s In our rigid segment no wave travels. The two times agree because the entrance resistance was chosen to fit an elastic aorta of the same width, as is usual. With inertance and entrance resistance written out, and the small $R$ left out,

$$
\frac{2L}{Z_c} = \frac{2\,\rho\,\ell/A}{\rho\,c/A} = \frac{2\,\ell}{c}\,,
$$

with the density $\rho$, the length $\ell$, the cross-section $A$, and the wave speed $c$. Two things follow for this arrangement:

- **A shorter segment needs shorter steps.** It holds less blood, so less inertia resists the late answer. With 1 cm the limit is about 4 ms.
- **A higher resistance at the outlet needs shorter steps.** If the outlet had no store and carried the whole resistance of the circulation, 1.00 in place of 0.05, the limit would be 1 ms.The whole resistance at the outlet \| 2 × 0.0005 ÷ (1.00 − 0.001) = 0.001 s

The rule belongs to a rigid segment with a given pressure at its inlet. If the flow at the inlet is given and there is only one outlet, the flow at the outlet is fixed as well, and this error cannot arise. With an elastic wall the limit depends on the grid of the detailed model and can be far shorter, as the box below shows.

Why does a shorter step help here at all? The late answer is the pressure at a resistance, and its size does not depend on the step. What holds against it is the inertia divided by the step, $L/\Delta t$, and this grows when the step becomes shorter. In other arrangements the late answer is itself an inertia. If the lumped model receives the pressure and returns the flow, a shorter step therefore makes our example worse. If a light vessel wall carries heavy blood, both sides are inertias. For short steps the step then cancels, and only their ratio counts (see Lecture 5 §5).

### Repeating the exchange, or solving together

It seems safer to repeat the exchange within each step until both programs agree. For long steps this is so only if the corrections are damped. A repetition starts from the pressure that the other program has just returned. In our example it multiplies the remaining error by $-Z_c/(L/\Delta t + R)$. This number has to stay above −1, and it does so only up to about 10 ms, half the limit of the single exchange.Longest step for the repeated exchange \| One repetition multiplies the error by −0.050 ÷ (0.0005 ÷ step + 0.001) \| Its size is 1 at 0.0005 ÷ (0.050 − 0.001) = 0.0102 s So at a step of 10 ms, with the store included, the single exchange is stable and the repeated one runs away. The usual remedy is to apply only a part of each correction.

| Way                                        | What happens in one step                               | Longest step in our example |
|:-------------------------------------------|:-------------------------------------------------------|:----------------------------|
| One exchange                               | the segment uses the pressure of the step before       | 18 ms                       |
| Repeated exchange                          | both programs run again until they agree               | 9 ms                        |
| Repeated exchange, half of each correction | the same, but each new pressure is moved only half-way | just under 24 ms            |
| Solved together                            | both unknowns stand in one system of equations         | no limit                    |

Four ways to join the segment to its outlet, with the store included. Our calculation.

If both models are solved together, the late answer disappears, and with it this limit. The price is that one program has to know the equations of the other. For a lumped model this price is small, because within one step its pressure rises in proportion to the new flow. If each outlet has a linear lumped model of its own, two numbers per outlet describe it. A published model of the whole heart is solved as one system with its circulation [Inverse analysis of a 3D–0D closed-loop model, 3D–0D coupled cardiovascular forward model, ‘Discretization and solution’]. Another whole-heart model uses one exchange per step, with flows from the step before [Zingaro et al. 2023b, Section 3 Numerical methods, ‘Numerical scheme for the coupled CFD problem’]. Its step for the flow is 0.1 ms [Zingaro et al. 2023b, Table 1], far below the limit of our example. On a fine mesh the flow in three dimensions often needs steps below a millisecond anyway, because the blood should cross about one cell per step (see Lecture 10 §6).

**Figure 1.** **Above a certain step the late answer makes the error grow.** Flow and outlet pressure over the first beat. The thick grey line is the exact solution. The thin line is computed with one exchange per step (“one old value”) at 17 ms, just below the limit: the flow swings around the solution, and settles. *Try:* go above 18 ms and watch it run away. Go down to 10 ms, where one exchange is calm, and choose “repeated”. Then choose “both together” at a long step: it stays stable, and it still misses the exact curve. *Simplified:* a rigid segment without any detail inside, with a given pressure at its inlet. Our calculation.

### Stable is not accurate

A stable calculation can still be wrong. In our example the exact flow is known, because we computed the inlet pressure from it. The table compares both ways with it.

| Time step | One exchange per step | Solved together |
|:----------|:----------------------|:----------------|
| 1 ms      | 0.4%                  | 0.2%            |
| 5 ms      | 1.8%                  | 0.9%            |
| 10 ms     | 3.7%                  | 1.7%            |
| 18 ms     | 13%                   | 2.9%            |

Error of the flow in per cent of its peak, as the root mean square over twelve beats. Our calculation.

Solving together halves the error at short steps. It does not remove the rest, which comes from the time step of the segment itself. A calculation that runs smoothly at 18 ms is therefore no proof that 18 ms is short enough. Halve the step and see whether the result still changes.

An elastic segment, and other ways round

This box shows how far the limit of 20 ms can be carried over to other arrangements. All numbers are ours.

**Elastic wall.** We gave the segment an elastic wall with the same wave speed, divided it into pieces, and kept one exchange per step.

| Pieces | Entrance resistance fits the vessel | Entrance resistance twice as large |
|:-------|:------------------------------------|:-----------------------------------|
| 1      | about 20 ms                         | about 10 ms                        |
| 5      | about 15 ms                         | about 2.7 ms                       |
| 20     | about 11 ms                         | about 0.7 ms                       |

Longest stable step for an elastic segment of 5 cm.

Now a change at the outlet first moves only the blood in the last piece, and the rest of the segment learns of it later. If the outlet fits the vessel, the limit falls slowly. If the outlet resists more, the last piece decides, and a finer grid needs shorter steps. So the time of a wave through the whole segment is a rule for the rigid case only.

**The other way round.** If the lumped model receives the pressure and returns the flow, our example runs away for all steps shorter than 20 ms. If a joined calculation fails and shorter steps do not help, check which side gives which number.

**Chambers of the heart.** For these, a review warns that a loose exchange with the circulation can become unstable [Brown et al. 2025, Section 6.3 Circulatory dynamics].

A limit for the time step belongs to one arrangement of the exchange. Before you carry it over, ask what is given at the inlet, which side returns which number, and whether the wall moves.

With one exchange per step, our rigid segment tolerates steps up to about the time in which a wave would run to its end and back. If the exchange is repeated without damping, it tolerates half of that. Neither limit tells you whether the result is accurate.

## 3. Which surroundings

**In short.** The question decides how much of the circulation belongs in the model. A quantity may be prescribed if it is known for the state in question, because it was measured there or because it does not answer to what is changed. If it does answer and its new value is not known, the part that produces it has to be in the model. The heart also touches other tissue, and this contact is a border too.

### The question decides

A detailed model can be closed off in several ways. One can prescribe a measured flow, add a Windkessel to each outlet, or close the whole circle with a second heart chamber and the lungs. More surroundings mean more numbers that somebody has to find. A review puts it plainly: no single model suits every application [Shi et al. 2011, Conclusions and Recommendations].

A simple test helps. Name the change you want to study, and ask of every prescribed quantity: would it stay the same? The flow into the aorta stays the same if you only compare two ways to compute the friction at the wall. It does not stay the same if you narrow the arteries behind it.

| Question                                                                                       | Surroundings that are enough                     | What may be prescribed                        | What goes wrong with less                                       |
|:-----------------------------------------------------------------------------------------------|:-------------------------------------------------|:----------------------------------------------|:----------------------------------------------------------------|
| Pattern of the flow in one vessel at rest                                                      | outlets that divide the flow correctly           | measured flow at the inlet                    | a wrong division between the branches (see Lecture 3 §5)        |
| Pressure in the arteries for a known flow                                                      | a Windkessel at each outlet                      | flow at the inlet                             | the level of the pressure is an input and no result             |
| Answer of the heart to a new load, heart rate, or strength, as long as the nerves do not react | a closed loop with both ventricles and the lungs | heart rate and amount of blood                | the pump obeys, whatever the load (see Lecture 3 §4)            |
| Flow in the arteries of the heart muscle                                                       | also the pressure of the contracting muscle      | pressures in aorta and ventricle, if measured | the flow peaks in the wrong part of the beat (see Lecture 3 §5) |
| Standing up, loss of blood, effort                                                             | also the nerves                                  | the change itself                             | the pressure falls too far (§6)                                 |
| Weeks to years                                                                                 | also growth                                      | the slow change of the load                   | the wall keeps its size (see Lecture 9)                         |

Questions and the smallest surroundings that can answer them. Each row assumes that the rows above it are fulfilled where they apply.

One part of the third row, that a prescribed flow is not enough, can be seen in a calculation from the lecture notes of Formaggia and Veneziani. They computed the pressure waves in 55 arteries twice, once with a prescribed condition at the entrance of the aorta, as is usual, and once with a lumped ventricle. Then they closed some of the arteries. With the prescribed condition, the authors write, the result showed too little of the extra load on the heart [Blood flow lecture notes, Warsaw 2005, 5.3. Coupling 0D and 1D Models]. The heart model could react to the closed arteries, and a prescribed condition cannot. Their model had one ventricle and no closed loop, so it does not show what the right heart and the lungs add. Our own comparison of two loops in §4 gives an idea of it, although their veins differ as well.

### What lies around the heart

Blood is not the only neighbour of the heart. It lies in a thin, tough bag, the *pericardium*, and next to the lungs, the ribs, and the diaphragm. A model that lets the outer surface of the heart move freely leaves all of them out.

In one simulated heart with and without this support, the support lowered the highest pressure and the ejection fraction of both ventricles [Brown et al. 2025, Section 5.2 Mechanical boundary conditions, ‘Pericardial BCs’], and helped the atria to fill. In another simulation study it brought the motion of the heart closer to that seen by magnetic resonance imaging (MRI) [Brown et al. 2025, Section 5.2 Mechanical boundary conditions, ‘Pericardial BCs’] than a simulation without it. How stiff the support is at each place mattered less for the pump as a whole in one further simulation study: the local deformation reacted strongly, and the stroke volume hardly did [Brown et al. 2025, Section 5.2 Mechanical boundary conditions, ‘Pericardial BCs’]. We know these three results through a review, which does not say how many hearts the second and the third study simulated (Brown et al. 2025).

There is one more hidden neighbour: the pressure at the moment of the image. A heart in a scanner is filled with blood and already stretched. No image of a living heart shows its shape without load directly [Brown et al. 2025, Section 2 Anatomical model construction]. A model that takes the imaged shape as unloaded, and then applies the pressure, stretches the wall twice. The unloaded shape has to be estimated from the image and the pressure. The result carries the uncertainty of both.

For every quantity that you prescribe, ask whether it would stay the same after the change you study. If not, prescribe a value that was measured after the change, or put the part of the body that produces it into the model.

## 4. A loop that repeats

**In short.** In a closed loop the calculation starts from a guess and runs beat after beat until every beat looks like the one before. In our loop with both ventricles and the lungs this takes about five beats from our guess, and typically seven from a random start. The pressure can look finished while the two sides of the heart still pump different amounts. The beats correct a wrong distribution of the blood. Without nerves they never correct a wrong amount.

### Six stores in a circle

Lecture 3 §4 closed a loop with one ventricle, the arteries, and the veins. Now the right ventricle and the lungs join, and the circle has six stores: left ventricle, arteries of the body, veins of the body, right ventricle, arteries of the lungs, and veins of the lungs. Each store changes by what flows in minus what flows out. Both ventricles become stiffer and softer in each beat, and four valves let the blood pass in one direction only.

**The adult in the larger loop.** Left ventricle, arteries, and resistances stay as in Lecture 3. For the right ventricle, the lungs, and the veins we chose values of the usual size. The amount of stressed blood, 640 mL, was then chosen so that the stroke volume is 70 mL. The left ventricle fills to 134 mL and empties to 64 mL, and the pressure in the aorta is 111 over 69 mmHg, with a mean of 90 mmHg.

These numbers are the settled values of our adult because we chose them so. That they look normal is no success of the model.

What if the total resistance rises from 1.00 to 1.50, as in Lecture 3? The larger loop answers with a stroke volume of 60 mL and a mean pressure of 112 mmHg.Mean pressure in the larger loop \| 59.6 mL × 1.2 per second = 71.5 mL/s \| Pressure of the veins 5.1 mmHg: 5.1 + 1.50 × 71.5 = 112 mmHg The loop with one ventricle gave 53 mL and 103 mmHg. The left ventricle now fills to 134.5 mL, almost as before, and only empties less, to 75 mL. The blood that the arteries hold back is this time missing in the veins of the body and in the right ventricle. It is not missing in the veins of the lungs, which feed the left ventricle.

### The first beats

A program has to start somewhere. We spread the 640 mL over the six stores by a rough guess and let the loop run.

| Beat | Left ventricle ejects (mL) | Right ventricle ejects (mL) | Mean pressure in the aorta (mmHg) |
|:-----|:---------------------------|:----------------------------|:----------------------------------|
| 1    | 45                         | 46                          | 80                                |
| 2    | 78                         | 70                          | 88                                |
| 3    | 72                         | 69                          | 90                                |
| 4    | 71                         | 70                          | 90                                |
| 6    | 70                         | 70                          | 90                                |

The first beats of the larger loop from a guessed start. Our calculation.

In the first beat both sides eject nearly the same amount, and both amounts are wrong. In the second they differ by 8 mL. This blood stays in the body and is missing in the lungs. This is no sign of disease. The loop is only moving the blood from where we put it to where it belongs. From the third beat on the mean pressure stays within half a per cent of its final value, while the left ventricle still ejects 2 mL more than the right.

So the pressure alone is a poor sign that a loop is finished. We tested this from 100 random distributions of the same blood. We asked when two beats in a row agree, for the mean pressure within 1%, and for each of the six volumes within 0.7 mL, which is 1% of the stroke volume. By this measure the volumes never settled before the pressure, and in 38 of 100 cases they settled later, by one to three beats. The count depends on the measure. If each volume only has to agree within 1% of itself, the volumes settle later in 9 cases and earlier in 7. In 22 cases the stroke volume was still more than 1% away from its final value when the pressure already repeated. It came within 1% after three to nine beats, in the middle case at beat seven, so our guess in the table was a good one. Without leaking valves or holes between the chambers, there is a simple test: left and right stroke volume have to agree, otherwise blood gathers somewhere [Brown et al. 2025, Section 5.1 Mechanical interactions among structures of the heart]. As the first beat shows, one beat of agreement is not enough.

**Figure 2.** **Both sides of the heart agree only after several beats.** First panel: stroke volume of the two ventricles, beat by beat. Second panel: how far the left stroke volume and the mean pressure still are from the end state. *Try:* put more of the blood into the lungs at the start and compare the end state. Then change the amount of blood. Finally start from the end state of a slightly different heart. *Simplified:* six stores, no nerves, constant heart rate. Our calculation.

### What the beats never correct

A closed loop without nerves keeps its stressed blood. However it is spread at the start, the end state is the same, and it depends on the amount. With 10% more stressed blood every pressure, every flow, and every stressed volume in our loop is 10% higher at the end, and no number of beats will bring them back. A published model of the whole heart is described as periodic whatever the start [Inverse analysis of a 3D–0D closed-loop model, 3D–0D coupled cardiovascular forward model, ‘Discretization and solution’]. This says that the beat will repeat, and not that every start leads to the same beat. In our loop another distribution leads to the same end state, and another amount of blood to a different one. The amount remains an input, and seldom a measured one.

How many beats are enough depends on the slowest part. For the muscle and the circulation in a model of the whole heart, one group computed 20 beats and reported the last [Zingaro et al. 2023b, Section 4.1 Computational setup]. In a simulated branch with outlets that remember the past flow, the result repeated after about 6 beats, against 2 with a constant pressure at the outlets [Vignon-Clementel et al. 2006, 3. Results]. With nerves it takes longer still (§6).

A slow part also deceives the test for repetition, because it changes little from one beat to the next although it still has far to go. In our loop with nerves, after the loss of blood in §6, all volumes repeat within 0.7 mL from beat 16 on. The stroke volume is then 60 mL, and it ends at 63 mL. With slow parts, compare beats that lie further apart than the longest time constant.

Because every beat of a detailed heart is expensive (see Lecture 10 §6), it pays to begin near the end. A usual way is to let a small loop with similar numbers run first, and to start the large model from its volumes.

Before you read a number from a closed loop, check that the stored volumes repeat over a time longer than its slowest part, and that both sides send the same net volume forward, unless there is a hole between them. Then ask where the amount of blood came from, because a loop without nerves never corrects it.

## 5. The whole heart

**In short.** A published model of all four heart chambers with a circulation was tuned until its usual numbers were normal. This shows that the model is able to give such numbers, and not that it predicts them. In one patient a model was fitted to measurements from before an operation and then asked about the time after it, when the outcome was already known. On the right side of the heart the predicted changes had the same direction as those measured later. On the left side some had the opposite direction. In our small loops, closing a leak alone gives the directions that the model predicted, the wrong one included, for five of the six volumes always and for the sixth in most loops. So only the size of the changes tests the fit to the patient. The comparison measurement came 15 months later, so a part of the difference may be due to growth.

### Numbers in the normal range

What does it take to make such a model behave like a healthy heart? One group describes the path openly. They used the shape of an average healthy heart [Zingaro et al. 2023b, Section 4.1 Computational setup], simulated activation, muscle, and circulation, and compared twelve numbers with ranges from the literature. Then they changed the model of the muscle by hand.

| Number, left side of the heart               | Normal range | At the start  | Slower muscle | At the end |
|:---------------------------------------------|:-------------|:--------------|:--------------|:-----------|
| Stroke volume (mL)                           | 81 to 137    | 96            | 62, too low   | 85         |
| Ejection fraction (%)                        | 49 to 73     | 64            | 48, too low   | 56         |
| Largest flow through the aortic valve (mL/s) | 427 ± 129    | 697, too high | 327           | 399        |
| Largest pressure in the ventricle (mmHg)     | 119 ± 13     | 154, too high | 100, too low  | 120        |

Four of the twelve numbers at three stages of the tuning, rounded, after table 4 of Zingaro et al. (2023). For the pressure ± is the standard deviation, by another table of the paper. For the flow the paper does not say what it means. Simulation of one average heart.

At the start the stroke volume and the ejection fraction of the left side were normal, and yet the blood shot out far too fast. As the authors put it, the total was physiological and the peak too large [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. A slower muscle cured the flow and spoiled the stroke volume. Only a further change, in how strongly the force falls when the muscle shortens fast, brought all numbers into their ranges [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…].

This open account shows that two normal numbers prove little. It also shows what the final table is: the ranges were the target of the tuning, so they cannot be its test.

The same study then used the computed motion of the walls to calculate the flow of the blood inside the heart. Here some faults remained, and the authors name them. The mean pressure in the left atrium was 13.3 mmHg, with a normal range of 2 to 12 [Zingaro et al. 2023b, Table 5]. The ejection was too slow and the passive filling too fast [Zingaro et al. 2023b, Section 5 Discussion, limitations, and further developments]. While all valves were closed, the computed pressure had no definite value and oscillated [Zingaro et al. 2023b, Section 4.3 Heart physiology and validation against clinical biomarkers].

The last fault is a problem of the border from §1. The wall gave its motion to the blood, and the blood gave nothing back. As long as a valve is open, this works, because the blood can leave. If the chamber is closed and its volume is prescribed as well, no equation is left that fixes the pressure. For the pressure in this phase the wall has to feel the blood.

### One patient before and after an operation

A stricter test fits a model to a person, changes one thing, and compares the answer with a measurement that was not used. One group did this for a woman of 36 years [Inverse analysis of a 3D–0D closed-loop model, Clinical measurements of a repaired ToF patient] who was born with a heart defect, the tetralogy of Fallot, and had it repaired as an infant. Her pulmonary valve, between right ventricle and lungs, leaked badly. More than half of the blood that the right ventricle ejected ran back, and the ventricle was enlarged. Later she received a new valve (Inverse analysis of a 3D–0D closed-loop model).

**What was fitted.** Before the operation the group fitted the Windkessels to her arterial pressures, the openings of two valves to the measured flows, and the active stress of the four chambers to their volumes over the beat. The openings of the other two valves were read from her images [Inverse analysis of a 3D–0D closed-loop model, Inverse analysis framework, ‘Identification of 0D submodels parameters’]. Most of the remaining values came from rules or from other people. The volumes from MRI did not agree with the measured flows, and were adjusted to the flows [Inverse analysis of a 3D–0D closed-loop model, Discussion]. Lecture 11 looks at this fit.

**What was predicted.** In the model the leak was closed, and nothing else was changed [Inverse analysis of a 3D–0D closed-loop model, Outcome prediction of a pulmonary valve replacement]. The model then ran until it repeated itself. The group tested its own model, and the case lay in the past [Inverse analysis of a 3D–0D closed-loop model, Results of clinical case study]. The measurements after the operation were not used for the fit [Inverse analysis of a 3D–0D closed-loop model, Results of clinical case study].

| Volume (mL)    | Measured before | Predicted | Measured 15 months later | Direction of the change       |
|:---------------|:----------------|:----------|:-------------------------|:------------------------------|
| Right, filled  | 192             | 161       | 134                      | agrees                        |
| Right, emptied | 116             | 114       | 85                       | agrees, change much too small |
| Right, stroke  | 76              | 47        | 49                       | agrees                        |
| Left, filled   | 100             | 120       | 106                      | agrees, change too large      |
| Left, emptied  | 59              | 74        | 51                       | opposite                      |
| Left, stroke   | 40              | 46        | 55                       | agrees, change too small      |

Volumes of both ventricles before and after the new valve, one patient, rounded, after table 9 of the study.

### What the comparison shows

On the right side every listed quantity moved in the direction that was measured later. The stroke volume was predicted at 47 mL and measured at 49 mL [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment]. On the left side the emptied volume and the ejection fraction moved in the opposite direction, and so did the small amount that leaks back through the aortic valve. The authors say both: the prediction correlates well [Inverse analysis of a 3D–0D closed-loop model, Discussion] with the measurements, and the size of some changes was not predicted accurately [Inverse analysis of a 3D–0D closed-loop model, Discussion].

How much of the success belongs to the model? A useful habit is to compare it with a guess that needs no model, or only a very simple one.

- **Closing the leak and changing nothing else.** Before the operation the right ventricle ejected 76 mL, and 43 mL of it ran back. If the forward part stayed as it was, the new stroke volume would be 33 mL.A leak closed, and nothing else \| Of 76.0 mL ejected, 43.1 mL ran back \| 76.0 − 43.1 = 32.9 mL So the fall of the stroke volume could be foretold without a model. What the model adds is the rise of the forward flow. On the right it goes from 33 to 47 mL, close to the measured 48 mL. On the left it goes from 39 to 46 mL, where 52 mL were measured, so the model finds half of the rise. The size of this rise is uncertain, because the flows measured before the operation do not agree: 33 mL per beat went forward on the right and 39 mL on the left [Inverse analysis of a 3D–0D closed-loop model, Clinical measurements of a repaired ToF patient, ‘Table 5’], although both should be equal in a steady state if no blood crosses between the two sides. The difference may come from errors in the measured flows, in the volumes, or in both.
- **Changing nothing at all.** For the filled and the emptied volume of the left ventricle, and for the ejection fraction on both sides, this guess would have come closer to the later measurement than the model did. For all three volumes on the right and for the left stroke volume the model was closer.
- **Closing the leak in a small loop that was fitted to nobody.** We gave the loop of §4 a leaking pulmonary valve, varied its stores, elastances, main resistances, and amount of blood at random up to a factor of two, and closed the leak. Of 200 loops, 155 reached a leak of 57%. In all of these the filled volume and the stroke volume on the right fell, and all three volumes on the left rose. The emptied volume on the right fell in 130 of them. These are the six directions of the prediction in the table, with the wrong one for the left emptied volume included. The ejection fraction on the left rose in all 155 loops, as it did in the patient, while the published model lets it fall. So the directions of the volumes follow mostly from the closed leak, and they say little about how well the model fits this patient. Only the sizes can show that.

Two reasons keep this comparison from being a verdict. The second measurement came 15 months after the operation [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment], and in this time a heart changes its size and its walls. The model describes the first beats after the operation and has no growth. It also keeps the heart rate and the amount of blood as before, although nerves and kidneys can change both. The authors therefore accept the later data only as a qualitative reference [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment]. And it is one patient. That growth explains the difference is possible, and the study cannot test it, because no measurement was made in the first days.

Models of this kind have many inputs. How hundreds of simulations of one patient’s heart are used to explore them is told in the lecture on the pumping heart in another series (hc3 §4).

Ask of every result of a whole-heart model whether it was fitted, compared with a range that guided the tuning, or predicted and measured later. For a prediction, also ask how close a guess without the model would have come.

## 6. Reflexes

**In short.** Within seconds, nerves answer a change of the arterial pressure. They alter the heart rate, the strength of the heart, the small vessels, and the amount of blood that the veins hold back. In our calculation they bring the pressure back near its old value after a rise of the resistance, but the heart then ejects even less than without them. Whether the nerves deepen the fall of the stroke volume or lessen it depends on how strongly the veins take part, and this strength is poorly known. In all our variants it stays below its value at rest.

### Two directions

Sensors in the wall of the aorta and of the arteries of the neck [Tilt test in a coupled 3D–0D model, 2015, Introduction] report how far the wall is stretched. This control is called the baroreflex. It works in both directions:

- **If the pressure falls,** the heart beats faster and stronger, the small arteries narrow, and the veins hold less blood without stretching [Tilt test in a coupled 3D–0D model, 2015, Baroreflex response]. More of the blood becomes stressed and returns to the heart.
- **If the pressure rises,** all of this is reversed [Tilt test in a coupled 3D–0D model, 2015, Baroreflex response]. The heart slows down, and the veins take blood out of the stressed part.

The parts do not act at the same speed. In one model built on experiments with dogs, the time constants are 2 s or less for the heart rate, 6 s for the resistance, 8 s for the strength of the heart, and 20 s for the veins [Tlałka et al. 2024, Mechanical one-chamber model, ‘Parameters of baroreflex model’]. Another model has 3 s for the first three [Tilt test in a coupled 3D–0D model, 2015, Baroreflex response, ‘Table 4’] and 30 s for the veins [Tilt test in a coupled 3D–0D model, 2015, Baroreflex response, ‘Table 4’]. The models agree that the veins are the slowest part, and not on the numbers. We use the first set. In our loop the second one changes the course and not the end state.

### The same resistance, four answers

Let the total resistance of our adult rise from 1.00 to 1.50 once more. Lecture 3 asked two models. Now there are four.

For the nerves we took the strengths from a published model of the circulation (Heldt et al. 2002). For each mmHg that the mean pressure lies above its normal value, the time from one beat to the next becomes 18 ms longer, 9 ms through each of two groups of nerves [Heldt et al. 2002, Architecture]. The veins of four regions of the body [Heldt et al. 2002, Tilt-table Simulation] together take 27 mL out of the stressed blood. The resistance behind the entrance falls by 0.3%, and the strength of the ventricles by a little less than 2%. We used the time constants given above, and no delays. The strength for the veins goes back to experiments with dogs, scaled to a person of 75 kg [Heldt et al. 2002, Architecture], and it decides much of what follows.

| Model                                             | Stroke volume (mL) | Heart rate (per minute) | Mean flow (mL/s) | Mean pressure (mmHg) |
|:--------------------------------------------------|:-------------------|:------------------------|:-----------------|:---------------------|
| At rest, resistance 1.00                          | 70                 | 72                      | 84               | 90                   |
| Imposed flow (see Lecture 3 §2)                   | 70                 | 72                      | 84               | 131                  |
| One ventricle, arteries, veins (see Lecture 3 §4) | 53                 | 72                      | 64               | 103                  |
| Both ventricles and the lungs (§4)                | 60                 | 72                      | 72               | 112                  |
| The same with nerves                              | 53                 | 67                      | 60               | 93                   |
| The same, but the nerves do not act on the veins  | 64                 | 60                      | 64               | 99                   |

The answer to a total resistance of 1.50 mmHg·s/mL, once each model repeats itself. The first row is the larger loop. With the imposed flow and 5 mmHg in the veins the mean at rest is 89 mmHg, and with one ventricle it is 93 mmHg. Our calculation.

With nerves the mean pressure is almost back to normal, 93 in place of 112 mmHg. The price is paid by the flow. The veins take 86 mL out of the stressed blood, so the left ventricle fills only to 121 mL. It ejects 53 mL, less than without nerves.

This result depends on the veins. The source has a second reflex, which answers to the pressure in the large veins and acts on the veins and the small arteries [Heldt et al. 2002, Architecture]. We left it out, although it works against this loss of filling. In a trial with it the veins take only about 52 mL, and the loop gives 57 mL and 96 mmHg. The stroke volume still falls below 60 mL, but by less than half as much. If the first reflex then acts on the veins with only half its strength, the loop gives 61 mL, slightly more than without nerves. The last row of the table shows the first reflex alone, without any action on the veins. There the direction is reversed clearly: the heart slows to 60 beats per minute, has more time to fill, and ejects 64 mL, more than without nerves.

So a loop without nerves does not even show in which direction the nerves would move its stroke volume. For the mean pressure and the mean flow the direction is the same in both rows with nerves: both fall. The two rows also show how to read a sentence such as “the reflex raises the stroke volume”. It is incomplete without the change that set it off and the parts that take part.

That the last loop but one gives 53 mL, as the small loop does, is a coincidence. The causes differ: there the arteries held the blood back, here the veins do.

**Figure 3.** **The same resistance, four answers.** Mean pressure in the aorta and stroke volume for the chosen resistance, in four models. The dashed lines are 90 mmHg and 70 mL, the state at rest. The loop with one ventricle starts from 93 mmHg. *Try:* go from 1.00 to 1.50 and see which model keeps the pressure and which keeps the stroke volume. Then leave the veins out of the answer of the nerves. *Simplified:* the nerves see only the mean pressure of the last beat, and a real change of the resistance is seldom the only change. Our calculation.

### Standing up

When a person stands up, blood sinks into the legs and the abdomen, and less of it returns to the heart. For the loop this looks like a loss of blood. Take 128 mL, a fifth, out of the stressed blood of our adult. The amount is our choice.

Without nerves every pressure falls by a fifth, and the mean goes from 90 to 72 mmHg.A fifth less blood, without nerves \| Every pressure and every volume above the volume at zero pressure falls by the same share \| 0.8 × 89.9 = 72 mmHg With nerves the pressure falls for a moment to 77 mmHg and then returns to 87 mmHg. The heart beats 77 times per minute, and the veins have given back 80 mL. The stroke volume stays below its value at rest, 63 in place of 70 mL.

So the model without nerves predicts a lasting fall of the pressure by a fifth, where the model with nerves keeps all but 3 mmHg. The first is not a rough version of the second. It answers a different question, namely what would happen if nothing in the body reacted. A study of this reflex states the point in general: there is no unregulated state in physiology [Tlałka et al. 2024, Introduction]. The numbers fitted to a person at rest already contain the work of the nerves at rest.

### Compared with people

One group joined a detailed model of one patient’s large arteries [Tilt test in a coupled 3D–0D model, 2015, Abstract] to a lumped circulation with this reflex and turned the patient upright in the computer. Without the reflex the pressure in the vessels of neck and arms settled about 10 mmHg lower [Tilt test in a coupled 3D–0D model, 2015, Hemodynamics of tilt test: control and no-control cases] than when lying. The authors explain this by the change of position and the missing control [Tilt test in a coupled 3D–0D model, 2015, Hemodynamics of tilt test: control and no-control cases]: the neck now lies higher than the heart. In this model the pressure in the veins hardly changed [Tilt test in a coupled 3D–0D model, 2015, Hemodynamics of tilt test: control and no-control cases], and the cause is another one than the loss of blood that we calculated above. With the reflex, the pressure in the neck recovered to near its value when lying. The model had no lungs and no right heart [Tilt test in a coupled 3D–0D model, 2015, Limitations and future work]. Compared with measured data from another study, and not from this patient, the course was similar only in kind, and heart rate, pressure, and the time to recover differed [Tilt test in a coupled 3D–0D model, 2015, Limitations and future work]. After 10 s upright the slow parts of the reflex had not yet settled.

The model from which we took the strengths was compared more closely. It is purely lumped, with both ventricles, lungs, and several parts of the body. The authors computed the tilt and a suction on the lower body at several levels, and set the results beside published mean values of groups of people. The simulation was not statistically different from the 39 measured points [Heldt et al. 2002, Statistical Analysis]. Two things belong to this result. The strength of the reflex on the resistance had first been adjusted to such data [Heldt et al. 2002, Matching Experimental Data] for the tilt, and then kept for the suction. And a test that finds no difference is weak support when the measured values scatter widely. For the arterial pressure the authors themselves found the measurements less conclusive [Heldt et al. 2002, Tilt Table Simulation].

The reflex covers seconds to minutes. The same authors limit their model to the first five minutes or so [Heldt et al. 2002, DISCUSSION], because hormones begin to act after that. Over weeks the heart and the vessels change themselves (see Lecture 9).

Before a model may say how a person responds to a change, ask whether the nerves are in it, on which parts they act, and in which direction. A loop without them says only what the heart and the vessels would do if nothing regulated them.

## 7. Summary

**In short.** A detailed model of the heart needs a circulation around it. At each border one side gives the flow and the other the pressure. If the two sides exchange old values, the calculation can run away, and whether a shorter time step prevents this depends on the way of exchange. A closed loop is finished when its volumes repeat over a time longer than its slowest part. Without nerves the amount of stressed blood remains as it was put in. Models of the whole heart can be tuned to normal numbers. In the one patient described here, the direction of the changes was predicted correctly on the right side of the heart, and only partly on the left. Most of our small loops, which were fitted to nobody, give the directions that the model predicted for the volumes, the wrong one included. For the answer of a person to a sudden change, the nerves belong in the model.

- **The border.** Each side receives one number and answers with the other. The distribution over the cross-section is an assumption. A border should not lie in a narrow place.
- **The exchange.** For 5 cm of a rigid aorta with a given inlet pressure, one exchange per step is stable up to about 20 ms, and an undamped repeated exchange up to about 10 ms. Solved together there is no such limit. In all cases a long step remains inaccurate. These limits are our calculation for this arrangement.
- **The surroundings.** Prescribe only what would stay the same after the change you study. The bag around the heart and the unknown shape without load belong to the surroundings as well.
- **The closed loop.** From our guess the loop needs about five beats, and typically seven from a random start. In 38 of 100 random starts the volumes settled later than the mean pressure, if they have to repeat within 1% of the stroke volume. Without nerves a wrong amount of blood is never corrected.
- **The whole heart.** Normal numbers after tuning show what a model can do. A prediction needs a measurement that was not used, and a comparison with a guess that needs no model.
- **The nerves.** For the same rise of the resistance to 1.50, our four models give mean pressures of 131, 103, 112, and 93 mmHg, and stroke volumes of 70, 53, 60, and 53 mL. With nerves that leave the veins alone the stroke volume is 64 mL. The strengths of the nerves come from one published model, and with a much weaker action on the veins the nerves would raise the stroke volume, compared with the loop without nerves, in place of lowering it. In all our variants it stays below the 70 mL at rest.

|                                   | Heart in a closed loop, without nerves                                                                      | The same with nerves                                                                                        |
|:----------------------------------|:------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------|
| **What does it calculate?**       | Volumes, pressures, and flows of all parts, once the beat repeats                                           | Also heart rate, and the course over seconds to minutes after a change                                      |
| **What does it leave out?**       | Every reaction of the body, waves unless a detailed part contains them                                      | Hormones, local control of organs, growth                                                                   |
| **Which data does it need?**      | Stiffness of both ventricles in both states, resistances, stores, heart rate, amount of stressed blood      | Also the strengths and speeds of the reflex, which differ between people                                    |
| **When is a simpler one enough?** | If the flow is known for the state in question and only the pressure in the arteries is asked, a Windkessel | If only a steady state is described and its heart rate and pressures were measured, the loop without nerves |

The four questions of the series for the two models of this lecture.

## 8. Open questions

- **How much stressed blood does a person have?** It decides every pressure in a closed loop and cannot be measured directly. Two models with the same heart and different amounts of blood give different pressures, and neither contains a mistake.
- **How good is a prediction in the first days after an operation?** In the study of §5 the second measurement came after 15 months. A measurement within days would leave out most of the growth. Heart rate, nerves, and amount of blood would still differ from those in the model, so they have to be measured too.
- **How strong is the reflex of one particular person?** The strengths used here come from groups and partly from animals. Some of the models adjust them to the data that they then describe.
- **How does an exchange behave when a valve closes?** The flow then changes within a few milliseconds. Our example with a smooth half wave says nothing about this moment.
- **How do the nerves act together with the slow growth of the heart?** In the models that we read, one or the other is held fixed.

## 9. Check yourself

**Explain**

1.  A lumped model gives the pressure at the outlet of a detailed model. Why can it not give the flow there as well?
2.  Why does a longer time step make a late answer more dangerous for the rigid segment of §2? Name an arrangement in which a shorter step does not help.
3.  A closed loop runs for a hundred beats and repeats itself perfectly. Which wrong input could still make all its pressures too high?

**Estimate**

4.  A rigid piece of an artery is 2 cm long, and the pulse wave in a vessel of this kind travels at 5 m/s. The inlet pressure is given, and the outlet fits the vessel. Up to which step is one exchange per step stable? What if the exchange is repeated without damping?
5.  The inertance divided by the time step is 0.04, the entrance resistance 0.05, and the friction zero, all in mmHg·s/mL. What does an error do with one exchange per step, and what with repeated exchange?
6.  A loop without nerves, in which every pressure is proportional to the stressed volume of its store at each moment of the beat, as in §4, has a mean pressure of 95 mmHg. One removes 10% of its stressed blood. What is the new mean pressure?

**Diagnose**

7.  In the second beat of a simulation the left ventricle ejects 8 mL more than the right. A colleague suspects a hole between the chambers. What do you ask?
8.  A joined calculation is stable with one exchange per step. To be safe, somebody repeats the exchange until both sides agree, and it runs away. Is there a mistake in the program?

**Decide**

9.  A group wants to know how a drug that narrows the small arteries changes the stroke volume of a person within minutes. They have a loop with both ventricles and the lungs. What is missing, and does it matter for the direction of the result?
10. A whole-heart model gives a normal stroke volume, a normal ejection fraction, and a normal pressure. Is it validated?

**Research**

11. Plan a test that would show whether a fitted whole-heart model predicts the effect of a new valve better than a simple guess.

Answers

1.  The detailed model needs one number at each border and computes the other. If both were given, its own answer to the pressure would be fixed before it is calculated, and the two statements would in general contradict each other (§1).
2.  The pressure that belongs to the old flow acts during the whole step. The longer it acts, the further it pushes the flow, until the correction is larger than the error. A shorter step does not help if the late answer is itself an inertia: with the roles of the two models exchanged, or with a light wall around heavy blood (§2).
3.  The amount of stressed blood. A loop without nerves conserves it. Resistances, stores, and the strength of the heart can also be wrong (§4).
4.  A wave to the end and back needs 2 × 0.02 ÷ 5 = 0.008 s. One exchange per step is stable up to about 8 ms, and slightly less with the store included. The undamped repeated exchange is stable up to about 4 ms (§2).
5.  One exchange: (0.04 − 0.05) ÷ 0.04 = −0.25. The error changes its sign and falls to a quarter. Repeated exchange: −0.05 ÷ 0.04 = −1.25 per repetition, so it grows (§2).
6.  0.9 × 95 = 85.5, about 86 mmHg, because all pressures of such a loop follow the amount of stressed blood. In a person the nerves would react, and the fall would be smaller (§§4 and 6).
7.  Has the loop reached its end state? In the first beats the two sides differ because the blood was put in the wrong place at the start. If the difference stays after the volumes repeat, look for a leaking valve, a hole, or an error in the balance of blood (§4).
8.  Not necessarily. For a rigid segment the undamped repeated exchange has half the limit of the single exchange. Apply only a part of each correction, shorten the step, or solve both together (§2).
9.  The nerves. A higher pressure lets them slow the heart, weaken it, and take blood out of the stressed part. In our example the stroke volume falls to 60 mL without nerves, to 53 mL with them, and to 64 mL if they leave the veins alone. All three lie below the 70 mL at rest, but the size of the fall, and whether the nerves deepen it, depend on how strongly each part takes part. The drug may also act on the veins or the heart itself (§6).
10. It depends on where the numbers come from. If the model was tuned to these ranges, they are its target and no test. Several different models can meet them. Validation needs a measurement that was not used, for the purpose in question (§5, Lecture 12 §5).
11. One possibility: fit the model in several patients before the operation and write down the predictions before the second measurement. Measure within days, so that growth has little time, and again after months, each time with the heart rate and the pressures, because these change as well. Compare the errors with those of three guesses fixed in advance: nothing changes, only the leak disappears, and the leak is closed in a small loop. Judge the filled and emptied volumes of both sides, and not only the right stroke volume, and state the uncertainty of the measurement. The model is useful if its errors are smaller than those of all three guesses by more than the measurement scatters. One patient cannot show this (§5).

## 10. Limits of the evidence

**In short.** Most numbers of this lecture are our own calculations with small models of a made-up adult. They explain mechanisms and are no evidence about people. Most of the published studies are simulations of one heart or one patient. Three are compared with measurements after a change: the new valve in one patient, and two simulations of tilt, one of them only in kind and the other with the mean values of groups.

- **The time step.** The limits of §2 belong to a rigid segment without any detail inside. In three dimensions other limits come first, and valves add sudden changes that our example does not have.
- **The loop.** Right heart, lungs, and veins were chosen, and the amount of blood was fitted to a stroke volume of 70 mL. Our loop has no atria and lets the valves open and close at once. With other stores the filling can react differently to a higher resistance.
- **The nerves.** The strengths come from one published model whose own values have different origins, among them experiments with dogs. We used them in a smaller loop, without delays, and equally in both directions. A real reflex is limited in strength and need not be symmetric.
- **The patient.** One person, volumes corrected to agree with the flows, and a second measurement after 15 months.
- **Standing up.** Our loss of a fifth of the stressed blood is a stand-in. It has no legs, no gravity, and no blood that sinks slowly.

Table of evidence

This table lists the main published results on which the lecture rests, with the kind of evidence. Further published numbers stand in the text with their sources.

| Result                                                                                | Source                                          | Kind of evidence                                                                                              | Cases                                                                   |
|:--------------------------------------------------------------------------------------|:------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------|
| One condition at each border, no model for all purposes                               | Shi et al. 2011                                 | review                                                                                                        | none                                                                    |
| A prescribed condition at the aorta hides the extra load on the heart                 | Formaggia and Veneziani 2005                    | simulation, shown in lecture notes                                                                            | 1 tree of 55 arteries                                                   |
| Support around the heart lowers pressure and ejection fraction, motion closer to MRI  | Brown et al. 2025                               | review of simulations, one of them compared with images                                                       | 1 whole-heart model in the first study, number not given for the others |
| Normal numbers after tuning by hand, faults of filling and pressure                   | Zingaro et al. 2023                             | simulation compared with ranges                                                                               | 1 average heart                                                         |
| New valve: direction of the changes agrees on the right side, only partly on the left | the study of a patient with tetralogy of Fallot | fit, prediction, and a later measurement                                                                      | 1 patient                                                               |
| About 6 beats with remembering outlets, 2 with constant pressure                      | Vignon-Clementel et al. 2006                    | simulation                                                                                                    | 1 idealised branch                                                      |
| Pressure 10 mmHg lower upright without the reflex                                     | the tilt simulation                             | simulation, compared in kind with data                                                                        | arteries of 1 patient                                                   |
| Tilt and suction not statistically different from 39 points                           | Heldt et al. 2002                               | lumped simulation against published mean values, after adjusting the strength of the reflex on the resistance | groups of people                                                        |
| Time constants of the reflex                                                          | the study with several sets of chambers         | values of an earlier model, from dogs                                                                         | none                                                                    |
| Numbers without a source in the text or in this table                                 | ours                                            | choices, and calculations with lumped models                                                                  | made-up adult                                                           |

A simulation of one heart shows that something can happen. Whether it does happen in people needs more hearts, and measurements that were not used to build the model.

Trust our numbers for the order of effects inside these models. Do not carry them to a person, and least of all where the nerves decide.

## Further reading

- Shi et al. (2011): lumped models and their use around larger ones, broad and readable (Shi et al. 2011).
- Brown et al. (2025): a review of models of the heart muscle, with chapters on what surrounds the heart and on its circulation (Brown et al. 2025).
- Zingaro et al. (2023): a whole heart with blood flow, and an open account of its tuning and its faults (Zingaro et al. 2023b).
- The patient with the new valve: fit, prediction, and later measurement in one paper (Inverse analysis of a 3D–0D closed-loop model).
- Heldt et al. (2002): a lumped circulation with nerves, compared with groups of people who were tilted (Heldt et al. 2002).
- Background modules: M2 S2 for steps in time and their stability, M5 S6 for the Windkessel in short form.
- Related lectures: Lecture 3 for lumped models and the smaller loop, Lecture 5 for the open ends of a model in three dimensions, Lectures 6 and 7 for activation and muscle, Lecture 9 for growth, Lecture 10 §6 for the cost of a beat, and Lecture 11 for the fit of a model to one patient.

## References

- Blood flow lecture notes, Warsaw 2005. Blood Flow Modelling and Diagnostics (lecture notes). http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Brown et al. 2025. Cardiac mechanics modeling: recent developments and current challenges. https://arxiv.org/abs/2509.07971
- Heldt et al. 2002. Computational modeling of cardiovascular response to orthostatic stress. https://incci.mit.edu/wp-content/uploads/2024/07/heldt-et-al-2002-computational-modeling-of-cardiovascular-response-to-orthostatic-stress.pdf
- Inverse analysis of a 3D–0D closed-loop model. Inverse analysis of patient-specific parameters of a 3D–0D closed-loop cardiovascular model with an exemplary application to an adult tetralogy of Fallot case. https://pmc.ncbi.nlm.nih.gov/articles/PMC12618424/
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Tilt test in a coupled 3D–0D model, 2015. Simulation of short-term pressure regulation during the tilt test in a coupled 3D–0D closed-loop model of the circulation. https://pmc.ncbi.nlm.nih.gov/articles/PMC4490186/
- Tlałka et al. 2024. Sensitivity analysis of closed-loop one-chamber and four-chamber models with baroreflex. https://pmc.ncbi.nlm.nih.gov/articles/PMC11706439/
- Vignon-Clementel et al. 2006. Outflow boundary conditions for three-dimensional finite element modeling of blood flow and pressure in arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/08/BC-CMAME-2006.pdf
- Yusuf et al. 2026. Advances in Modeling Techniques for Ventricular Assist Devices: A Comprehensive Review and Future Directions. https://arxiv.org/abs/2609.20518
- Zingaro et al. 2023b. An electromechanics-driven fluid dynamics model for the simulation of the whole human heart. https://arxiv.org/abs/2301.02148
