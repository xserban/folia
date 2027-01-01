# Blood flow in three dimensions and moving walls

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm5-flow-and-fsi/ · Version 0.19 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture describes models that calculate the flow of blood at every point of an artery, with a rigid or a moving wall. It explains what has to be given at the ends of such a model, what the usual numbers for the friction on the wall contain, how much pressure is lost behind a narrowing, why blood that comes back through an outlet can make a calculation fail, and why blood is so heavy for a thin wall. Lecture 1 gives the ladder of models and the made-up adult, and Lecture 3 §5 the outlets. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

At a branch the stream of blood divides. On the outer side of a daughter vessel it moves slowly and may turn back, while on the inner side it runs fast along the wall. Behind a narrowing it leaves as a jet. A model with one value per cross-section shows none of this, because an average has no sides. This lecture goes to the top step of the ladder of models (see Lecture 1 §5): the flow is calculated at every point in three dimensions, and if necessary the wall moves with it.

The equations of the flow are the same in every artery. What differs from vessel to vessel, and from one research group to the next, has to be added: the shape, the flow at the entrance, a condition at every place where the model ends, and the behaviour of the wall. The question of the lecture is therefore: **what has to be given to a model in three dimensions, and which of its results can be trusted if part of this is only assumed?**

**Running example.** We cut the carotid artery out of the adult whom the series follows. **The person is made up,** and the values come from different groups of people. The artery is 8 mm wide. It carries 6 mL/s on average, and 12.4 mL/s at the peak of an invented beat. In §2 it is healthy. In §3 one place is narrowed to 4 mm, half the diameter. For a wall that moves, §5 needs stiffness and thickness. There the example is a tube of the size of a carotid artery from a published simulation, 6 mm wide.

**Outline.** §1 lists what has to be given where the model ends, and shows one tube with three different ends. §2 explains how the friction on the wall over a heartbeat is condensed into three numbers, and what these cannot tell. §3 calculates by hand how much pressure is lost for good behind a narrowing. §4 treats blood that comes back through an open end. §5 lets the wall move and explains why the blood is so heavy for it. §6 asks when a rigid wall is enough.

**To remember.** A simulation in three dimensions calculates the flow that belongs to its assumptions. Before looking at the coloured picture, ask for the shape, the inflow, the outlets, and the wall, and which of them were measured in this person.

## Background

Four ideas are used in what follows. The equations of the flow stand in the background module on blood flow (M5 §4).

**Force on a surface.** Imagine a cut through the vessel. The blood on one side pushes on the blood on the other side. The force per area is called the traction. Most of it is pressure, at right angles to the cut. On the wall there is also a part along the surface, the wall shear stress, in pascals (Pa). It is tiny against the pressure: about 0.4 Pa in our carotid artery, where the pressure is about 13,000 Pa. Where this lecture speaks of the friction on the wall, it means this stress.

**What a stream carries.** Blood that passes a cross-section takes something with it. A volume flow $Q$ with the speed $U$ carries the momentum $\rho Q U$ per second, where $\rho$ is the density. Each volume also carries the energy of its motion, $\tfrac12\rho U^2$. If the speed doubles at the same volume flow, the momentum per second doubles, and the energy becomes four times as large. §3 and §4 rest on this difference.

**Steady part and swing.** The flow over a beat is a mean plus sine waves (see Lecture 1). Here we often use the mean and one sine wave per beat. The size of the wave is given as a multiple of the mean flow. At 1.0, the flow falls just to zero once in every beat.

**Errors that grow.** A program divides the space into many small cells, the *mesh*, and advances the flow in small steps of time. A finer mesh has more and smaller cells. Any small error is handed on to the next step. If each step multiplies it by a factor larger than one, it grows without limit and the calculation fails. This is called *unstable* (M2 §4 and §5). A failure of this kind is a property of the method of calculation and not of the blood.

**To remember.** Pressure keeps the vessel open and drives the flow, and wall shear stress is a far smaller force along its surface. A model can get one of them right and the other wrong.

## 1. What has to be given at the ends

**In short.** A model of an artery ends where the image ends. At each of these places somebody has to decide what the flow does there, because the equations cannot know it. In a published simulation, one and the same tube with a moving wall gave a pulse pressure of about 20, 64, or 10 mmHg, depending only on the condition at its far end. In a single vessel, the inflow and the width decide the friction on the wall: if a straight tube is drawn 5% too narrow, we calculate 17% more at the same flow. Behind a branch, the outlets decide it as well, because they divide the flow.

### Two laws in three dimensions

The flow in three dimensions obeys the two laws of Lecture 1, now at every point. With constant viscosity $\mu$, velocity $\boldsymbol u$, and pressure $p$ they are the Navier–Stokes equations:

$$
\rho\left(\frac{\partial \boldsymbol u}{\partial t} + (\boldsymbol u\cdot\nabla)\boldsymbol u\right) = -\nabla p + \mu\,\Delta\boldsymbol u, \qquad \nabla\cdot\boldsymbol u = 0.
$$

The first equation says that a piece of blood changes its speed because the pressure pushes it and because friction slows it down. The second says that no volume is lost. The first bracket has two parts. The speed at a fixed place changes with time, and a piece of blood also meets another speed because it moves to another place. The second part vanishes in a long straight tube. In a real artery it creates everything that simpler models cannot show: streams across the main direction in a bend, eddies behind a branch, and the jet behind a narrowing. Blood that becomes thinner in fast flow would need another friction term (see Lecture 1 §3).

Only differences of pressure appear in the equations. In a model with a rigid wall one may add 50 mmHg at all ends, and no speed and no wall shear stress changes. A calculated friction can therefore be right at a wrong blood pressure. This is no longer true if the wall moves, because the pressure then decides the width.

### Three kinds of surface

| Surface  | What is usually given                                           | Where it comes from                                                                                                                                                                                                                                                                                    | What it decides                                            |
|:---------|:----------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|
| Entrance | Flow over the beat, and its distribution over the cross-section | Ultrasound or magnetic resonance imaging [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain], or a mean from other people. The distribution is often flat, a parabola, or the profile of a swinging flow [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain] | Level of the wall shear stress                             |
| Wall     | At rest, or moving with stiffness and thickness                 | Mostly assumed rigid [Colebank et al. 2024, Fluid Mechanics Models]                                                                                                                                                                                                                                    | Storage and pulse wave                                     |
| Outlets  | A pressure, a resistance, or a small lumped model               | Rarely measured, because pressure inside a vessel needs a catheter [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain]                                                                                                                                                            | Division of the flow among branches, level of the pressure |

What is given at the surfaces of a vessel model. The statements on measurement come from a review of models of the abdominal aorta (Ramazanli et al. 2025), and the one on rigid walls from a guideline (Colebank et al. 2024).

The distribution at the entrance matters longer than one might expect. In steady flow at the average rate, the profile in our carotid artery needs about 13 cm to forget how it entered (see Lecture 2 §4). Most models of this artery are shorter. The assumed profile is then still visible at the place of interest, unless a bend or a branch has changed it.

### One tube with three ends

Lecture 3 §5 shows how outlets divide the flow between two branches. With a moving wall, the outlet does even more. Figueroa et al. (2006) simulated a straight tube of the size of a carotid artery, with the same inflow and the same elastic wall in every run (Figueroa et al. 2006). Only the condition at the far end changed.

| Condition at the far end               | Pulse pressure at the entrance or in the tube                                                                  | Largest stretch around the tube                                                                              |
|:---------------------------------------|:---------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------|
| Tree of small vessels, as an impedance | 19.96 mmHg [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model]                                  | about 5% [Figueroa et al. 2006, 3.1.2. Deformable model using different types of outlet boundary conditions] |
| A single resistance                    | 64.10 mmHg [Figueroa et al. 2006, 3.1.2. Deformable model using different types of outlet boundary conditions] | 15% [Figueroa et al. 2006, 3.1.2. Deformable model using different types of outlet boundary conditions]      |
| A constant pressure of 100 mmHg        | 9.72 mmHg [Figueroa et al. 2006, 3.1.2. Deformable model using different types of outlet boundary conditions]  | 2.6% [Figueroa et al. 2006, 3.1.2. Deformable model using different types of outlet boundary conditions]     |

One elastic tube with three conditions at its end, simulated by Figueroa et al. The first pulse pressure was read at the entrance, the other two in a cross-section inside the tube.

The authors call the pulse with the resistance unrealistically high [Figueroa et al. 2006, 3.1.2. Deformable model using different types of outlet boundary conditions]. The reason is known from Lecture 3 §2. A resistance alone stores nothing, so the pressure must follow the flow up and down. A constant pressure forbids the pulse at the outlet, and only the short tube is left to produce one. The impedance stands for vessels that resist and store. All three runs are simulations, and none was compared with a measurement. The single resistance and the constant pressure are extremes that no circulation resembles, and nothing was fitted to a measured pressure. The runs show that the type of the outlet matters. They do not show how uncertain the pulse pressure is in a patient whose outlets were fitted to a measured pressure. The method keeps the mesh of the blood at rest, and its authors expect other results than from a moving mesh where the wall deforms by 10% or more [Figueroa et al. 2006, 1. Introduction]. The run with the resistance, with its 15%, lies beyond this limit. Its 64 mmHg show the direction of the effect, and their size is uncertain.

### How an error reaches the wall

In a long tube with steady flow, the wall shear stress is $\tau = 8\mu U/D$, with the mean speed $U$ and the diameter $D$. At a given volume flow $Q$ it is proportional to $Q/D^3$. This gives two rules of thumb. An inflow that is 20% too high makes the wall shear stress 20% too high. A diameter that is 5% too small makes it 17% too high. In our carotid artery 5% are 0.4 mm. In a branching vessel the numbers differ from place to place. The direction remains for the average over the wall, but not at every place: where the stream turns back or meets the wall again, more flow can shift the pattern and lower the friction.

> **Calculation.** A width that is 5% too small: At the same flow, wall shear stress grows with 1 ÷ width³; (1 ÷ 0.95)³ = 1.17, or 17% too high

A flow borrowed from other people is therefore a source of error in its own right. When 26 groups received the same images of five aneurysms and chose everything else themselves, the middle half of their results for the wall shear stress, averaged over the aneurysm, reached from 2.24 to 6.31 Pa [Valen-Sendstad et al. 2018, Wall Shear Stress Variability]. The table of the study counts 27 sets of results. Two groups had sent two sets each, and the sets of three groups were incomplete. As a share of the value in the artery in front of it, the results lay closer together, with a middle half from 0.41 to 0.58 [Valen-Sendstad et al. 2018, Wall Shear Stress Variability]. The series on physics-informed models tells this test in detail (hc6 §2).

**To remember.** For every simulated artery, ask which flow entered, what stood at each outlet, and how exactly the width is known. In the tube above, a pure resistance gave about three times, and a constant pressure about half, the pulse pressure of an outlet that also stores blood.

## 2. Wall shear stress over a heartbeat

**In short.** Over a heartbeat the friction at a place on the wall changes its strength and sometimes its direction. Three common numbers condense this into an average strength, a measure of changing direction, and a “residence time”. They contain only two independent facts, so the third adds nothing new. Two quite different movements can give the same three numbers. In the papers that we hold, no study compared the calculated values with a direct measurement at the same place in the same living person.

### What is not known

The wall shear stress is the main reason for simulating arteries in three dimensions. The cells that line the vessel sense it, and it cannot be measured directly in a patient. Imaging gives velocities, and the change of the velocity close to the wall has to be estimated from them. In the papers that we hold, calculated values are compared with other calculations, with laboratory models, or with such estimates. A review reports, for example, that estimates by a trained network from magnetic resonance imaging correlated with calculated values [Fan et al. 2025, Section 3.3 4D-flow MRI]. This is an agreement between two indirect methods. No study there compares calculated values with a direct measurement in the same living artery. Everything in this section concerns numbers that a model produces.

### Two facts in three numbers

At one place on the wall the wall shear stress is an arrow $\boldsymbol\tau$. It lies along the surface, and its length and direction change over the beat. One can average in two ways:

- **Average strength.** Take the length of the arrow at every moment and average it. The result is called time-averaged wall shear stress, TAWSS.
- **Strength of the average.** Average the arrows themselves, so that opposite directions cancel. Then take the length of the result, $|\overline{\boldsymbol\tau}|$.

If the direction never changes, both are equal. The more the arrow turns, the smaller the second becomes against the first. The other common numbers are made of these two:

$$
\text{OSI} = \frac12\left(1 - \frac{|\overline{\boldsymbol\tau}|}{\text{TAWSS}}\right), \qquad \text{RRT} = \frac{1}{(1 - 2\,\text{OSI})\,\text{TAWSS}} = \frac{1}{|\overline{\boldsymbol\tau}|}.
$$

The oscillatory shear index OSI is 0 if the direction stays the same, and 0.5 if everything cancels. The relative residence time RRT is meant to reflect how long blood stays near the wall [Xiang et al. 2011, Hemodynamic Parameters Calculation, ‘Relative Residence Time (RRT)’]. But if the first formula is put into the second, the average strength cancels. The RRT is one divided by the strength of the average, and it contains no time. The background module M5 §8 lists the definitions of these numbers side by side.

The table shows four movements at a place on a wall (our calculation). Each consists of a steady part along the vessel and one sine wave.

| Movement, in Pa                              | TAWSS | OSI  | RRT, per Pa | Largest strength |
|:---------------------------------------------|:------|:-----|:------------|:-----------------|
| A. Steady 1                                  | 1.00  | 0    | 1.0         | 1.00             |
| B. Steady 1, swing 1 along the vessel        | 1.00  | 0    | 1.0         | 2.00             |
| C. Steady 0.25, swing 1 along the vessel     | 0.66  | 0.31 | 4.0         | 1.25             |
| D. Steady 0.25, swing 0.92 across the vessel | 0.65  | 0.31 | 4.0         | 0.95             |

Four made-up movements of the wall shear stress and their indices.

A and B cannot be told apart, although the strength in B rises to twice the value in every beat. C and D agree as well, up to the rounding of the swing. In C the friction runs backwards for 42% of the beat. In D it never runs backwards, and the arrow swings from side to side. The numbers also do not tell how fast something changes, since the order of the moments does not enter an average.

**Figure 1.** Different movements of the wall shear stress can have the same three indices. Left: the path of the tip of the arrow over a beat. The ochre arrow is the average of all arrows. Right: the strength over the beat, with the average strength (dashed) and the strength of the average (ochre). *Try:* note the three indices of the opening state, which is movement C. Then set the swing along the vessel to 0 and the swing across it to 0.92. The indices return, and the reversal has disappeared. *Simplified:* one sine wave per beat, made-up values.

### The carotid artery

In our healthy carotid artery the steady part is 0.42 Pa, with constant viscosity. Thinning blood would give more (see Lecture 1 §3). Let the flow swing around its mean of 6 mL/s by another 6 mL/s in one sine wave, which comes close to its invented peak of 12.4. The speed of the swinging part rises more steeply at the wall than a parabola. In this artery it therefore counts 1.80 times as much at the wall as a steady flow of the same size (see Lecture 2 §3). In addition, the blood near the wall has little momentum and turns back early (see Lecture 2 §2). The friction then swings by 0.75 Pa around 0.42 Pa. It runs backwards during 31% of the beat, although the total flow never turns back. TAWSS is 0.55 Pa, OSI 0.12, and RRT 2.4 per Pa.

> **Calculation.** Wall shear stress in the carotid artery over one beat: Steady part: 8 × 0.0035 × 0.119 ÷ 0.008 = 0.42 Pa; Swing at the wall: 1.80 × 0.42 = 0.75 Pa; Average strength, calculated over the sine wave: 0.55 Pa; OSI: ½ × (1 − 0.42 ÷ 0.55) = 0.12; RRT: 1 ÷ 0.42 = 2.4 per Pa

For one sine wave the friction at the wall turns back as soon as the swing exceeds 0.56 times the mean flow. This limit belongs to the width, the heart rate, and the shape of the beat. A beat with a steep rise and a long constant part can have the same peak and no reversal. So a reversal in a straight artery need not be a sign of disease, and an OSI above zero needs no branch.

> **Calculation.** Swing of the flow at which the blood at the wall turns back: The swinging part counts 1.80 times at the wall; 1 ÷ 1.80 = 0.56 of the mean flow

### What the numbers are used for

Low friction with a changing direction is thought to influence atherosclerosis [Shibeshi and Collins 2005, Section 1 INTRODUCTION], the disease in which deposits form in the wall. The evidence is not uniform: a review also cites studies in which such places did not necessarily coincide with the disease [Ramazanli et al. 2025, 6. Recent Findings]. Other studies look for links with the bleeding of aneurysms. One of them compared 38 brain aneurysms that had bled with 81 that had not (Xiang et al. 2011). The simulated average strength was lower in the first group, 0.33 against 0.68 [Xiang et al. 2011, Differences between ruptured and unruptured groups from univariate analyses, ‘Table 2’] as a share of the value in the neighbouring artery, and the OSI was higher, 0.016 against 0.0035 [Xiang et al. 2011, Differences between ruptured and unruptured groups from univariate analyses, ‘Table 2’]. This does not show that weak friction makes an aneurysm bleed. The images were taken after the event, and the bleeding itself may have changed them [Xiang et al. 2011, Limitations of This Study]. The simulations used published average flows [Xiang et al. 2011, Computational Fluid Dynamics Modeling] and not those of the patients. And a single measure of the shape separated the two groups about as well as the flow did [Xiang et al. 2011, Multivariate logistic regression on the significant variables]. Other studies have linked bleeding to high friction [Valen-Sendstad et al. 2018, Introduction].

The numbers also need a finer mesh than the velocity. In 38 aneurysms the velocity, taken over the whole vessel, changed by less than 1.2% [Evju et al. 2017, Results] between a coarse and a fine mesh. In five of them the two finest meshes still differed by up to 5% in the average strength and up to 12% in the OSI [Evju et al. 2017, Results]. Lecture 10 §6 explains what a finer mesh costs and what it cannot repair.

**To remember.** Read TAWSS and OSI at the same place together and treat RRT there as a repetition. If the direction and the timing of the friction matter, ask for the whole curve over the beat.

## 3. Flow through a narrowing

**In short.** In a narrow place blood is fast and its pressure is low. Behind it a part of the pressure returns, and the rest is lost for good in eddies. In our calculation for the carotid artery, narrowed to half its diameter, the pressure falls by 5.4 mmHg to the narrowest place and 3.2 mmHg remain lost. The rule of ultrasound gives 5.8. These three numbers hold for a flow of 15 mL/s, above the peak of its beat. At the average flow, only 0.5 mmHg are lost. For a sudden widening without friction, the share that returns depends only on how much of the area is left. We calculate 40% at half the diameter, and 11% if 76% of the diameter is lost. A full simulation of a similar tube lost 1.6 to 1.9 times as much as the formula says.

The degree of a narrowing, or stenosis, needs a word before any number. Half the diameter is a quarter of the area. The same narrowing is therefore called “50%” by one paper and “75%” by another. We always name the diameter or the area.

### Fall, return, and lasting loss

At one place our carotid artery is narrowed from 8 to 4 mm. We calculate for a speed of 0.30 m/s in front of it. In the narrow place it is four times higher, 1.2 m/s. **This is a moment near the peak of the beat and not the average.** It belongs to a flow of 15 mL/s, 2.5 times the average of our adult. Our invented beat reaches only 12.4 mL/s, or 0.25 m/s. In 17 young volunteers the highest speed in the cross-section, which is larger than the mean over the cross-section used here, reached 108 cm/s at the peak of the beat [Holdsworth et al. 1999 (abstract), ¶4], 2.8 times its own average over the beat.

> **Calculation.** The flow that belongs to 0.30 m/s: Cross-section: π × (0.8 cm)² ÷ 4 = 0.50 cm²; 30 cm/s × 0.50 cm² = 15 mL/s

- **Down to the narrowest place** the pressure falls by 5.4 mmHg. [Calculation: Fall down to the narrowest place: ½ × 1060 × (1.2² − 0.3²) = 716 Pa; 716 ÷ 133.3 = 5.4 mmHg] This is the price for the higher speed.
- **Behind it** 2.1 mmHg return while the stream slows down. [Calculation: Pressure that returns: 1060 × 0.3 × (1.2 − 0.3) = 286 Pa; 286 ÷ 133.3 = 2.1 mmHg]
- **Lost for good** are 3.2 mmHg. [Calculation: Lasting loss: ½ × 1060 × (1.2 − 0.3)² = 429 Pa; 429 ÷ 133.3 = 3.2 mmHg; Check: 715.5 − 286.2 = 429.3 Pa] (The three numbers are rounded.)
- **The rule of ultrasound** gives 5.8 mmHg. [Calculation: The rule of ultrasound: 4 × 1.2² = 5.8 mmHg] It uses only the highest speed $V$ and calculates $4V^2$.

All these numbers grow with the square of the flow. At the average flow of 6 mL/s the lasting loss is only 0.5 mmHg. The average loss over a beat is larger than the loss at the average flow, because of the square: 1.5 times as large if the flow swings by 6 mL/s around its mean in one sine wave. All these numbers also grow quickly with the narrowing. At 2 mm in place of 4, the same average flow would lose about 13 mmHg, the value that Lecture 1 §5 uses.

> **Calculation.** The same narrowing at the mean flow: 6 mL/s: 0.12 m/s before the narrowing, 0.48 m/s in it; ½ × 1060 × (0.48 − 0.12)² = 68 Pa = 0.5 mmHg, with unrounded speeds

### Where the lost pressure goes

The calculation needs three steps. Let $A$ be the area of the open vessel and $U$ the speed there. In the narrow place, the *throat*, they are $A_t$ and $U_t$.

**Step 1: from the vessel into the throat.** Along the way in, the stream becomes narrower and faster and stays orderly. Little energy is lost. What the pressure loses, the motion gains (see Lecture 1 §1):

$$
p - p_t = \tfrac12\rho\,(U_t^2 - U^2).
$$

**Step 2: from the throat to a place where the stream has filled the vessel again.** Now the energy is no help, because an unknown part of it goes into eddies. Momentum helps. Behind the throat the blood leaves as a jet, surrounded by blood that hardly moves. Just there the pressure is still about $p_t$ over the whole cross-section $A$, in the jet and beside it. Further downstream the stream fills the vessel with the speed $U$ and has the pressure $p_2$. Consider the blood between these two cross-sections.

- The pressure pushes it back with the net force $(p_2 - p_t)A$.
- The momentum that enters per second is $\rho Q U_t$, and the momentum that leaves is $\rho Q U$.
- In steady flow the loss of momentum per second equals the force that slows the blood: $(p_2 - p_t)A = \rho Q (U_t - U)$.

With $Q = AU$ the pressure that returns is

$$
p_2 - p_t = \rho\,U\,(U_t - U).
$$

**Step 3: the difference.** What fell in step 1 and did not return in step 2 is the lasting loss:

$$
p - p_2 = \tfrac12\rho\,(U_t^2 - U^2) - \rho U (U_t - U) = \tfrac12\rho\,(U_t - U)^2.
$$

The last form follows from $U_t^2 - U^2 = (U_t - U)(U_t + U)$. The loss is the energy of motion that belongs to the *difference* of the two speeds. This energy has not vanished. It drives the eddies between the jet and the slow blood, and friction turns it into heat.

The return of the pressure is called pressure recovery. Dividing step 2 by step 1 gives the share that returns:

$$
\frac{p_2 - p_t}{p - p_t} = \frac{2U}{U_t + U} = \frac{2m}{1 + m}, \qquad m = \frac{A_t}{A} = \frac{U}{U_t}.
$$

Speed and density cancel. With a quarter of the area left, 40% return.

> **Calculation.** Share that returns: 2 × 0.25 ÷ (1 + 0.25) = 0.40

| Diameter lost | Area left | Share of the fall that returns |
|:--------------|:----------|:-------------------------------|
| 30%           | 49%       | 66%                            |
| 50%           | 25%       | 40%                            |
| 70%           | 9%        | 17%                            |
| 76%           | 6%        | 11%                            |

Pressure that returns behind a sudden widening, our calculation with the formula above.

The rule of ultrasound measures something else. Half the density of blood, expressed in mmHg and m/s, is almost exactly 4, so $4V^2$ is step 1 without the speed in front of the narrowing. It estimates the fall down to the throat. For a mild narrowing it is much larger than the lasting loss, and for a severe one the two come closer. In the aorta the difference between them can decide about a treatment (hc5 §2), and at the valves of the heart they are the daily business of ultrasound (hc3 §5).

**Figure 2.** The pressure falls to the throat, and only a part of it returns. Top: the vessel, with the edge of the jet dashed. Bottom: the pressure along the vessel (teal), the lasting loss (ochre), and the rule of ultrasound (dashed). *Try:* move the diameter lost from 50% to 70%. The fall becomes much larger, and the share that returns drops from 40% to 17%. Then go back to 50% and change the speed. The share stays at 40%. At last let the jet become narrower than the opening. *Simplified:* steady flow, flat profiles, no friction, and a jet that mixes completely. The shape of the curve behind the throat is drawn and not calculated.

### What the 40% depend on

The 40% are often quoted as a property of a 50% narrowing. They hold only under the conditions of the derivation:

- **The jet is as wide as the opening.** A stream that enters a sharp edge goes on contracting behind it. If the jet has only 80% of the area of our throat, its speed is 1.5 m/s, the loss rises from 3.2 to 5.7 mmHg, and 33% return in place of 40%. [Calculation: A jet that is narrower than the opening: Jet with 80% of the area of the opening: 1.2 ÷ 0.8 = 1.5 m/s; Lasting loss: ½ × 1060 × (1.5 − 0.3)² = 763 Pa = 5.7 mmHg; Fall to the narrowest place of the jet: ½ × 1060 × (1.5² − 0.3²) = 1,145 Pa = 8.6 mmHg; Returned: 1 − 5.7 ÷ 8.6 = 33%]
- **The widening is sudden.** Behind a long, gentle widening the stream stays attached to the wall, and more returns. Behind a crooked one less may return.
- **The pressure is read far enough behind.** The return needs a distance of several diameters. A reading inside this distance gives a larger loss.
- **The profiles are flat, and friction is small.** Friction in a long narrow piece adds a loss that never returns. By the formula for a long tube, each centimetre of our throat costs 0.6 mmHg at 15 mL/s and 0.25 mmHg at the average flow, where the lasting loss is only 0.5 mmHg. In a mild or long narrowing, or at low flow, friction can therefore be the larger part.
- **The flow is steady.** During the beat, blood also needs pressure to speed up, and this part changes its sign.

The formulas are therefore a first estimate from three numbers: density, speed, and share of the area.

### The formula against simulations

Figueroa et al. simulated a narrowing with the same share of the area, 75% lost [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery], in their 6 mm tube with a moving wall. At the peak of the beat we read a flow of about 13.6 mL/s from their plot.

| At the peak of the beat                            | Formula (ours) | Simulation                                                                                         | Simulation over formula |
|:---------------------------------------------------|:---------------|:---------------------------------------------------------------------------------------------------|:------------------------|
| Fall to the throat                                 | 13.8 mmHg      | about 30 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery] | 2.2                     |
| Between 1.5 cm before and 1.5 cm behind the throat | 8.3 mmHg       | 15.72 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]    | 1.9                     |
| Between the two ends of the tube                   | 8.3 mmHg       | 13.20 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]    | 1.6                     |

Pressure differences in a tube narrowed from 6 to 3 mm. The simulated wall can move.

The simulation confirms the pattern. The fall to the throat is about twice what remains lost, and the loss read 1.5 cm behind the throat is larger than the one at the end of the tube, because the pressure is still returning. But all three values are 1.6 to 2.2 times as large as the formula says, about twice. The conditions of the list above can explain a factor of this size. A jet of 80% alone would raise the lasting loss 1.8 times. But a narrower jet cannot be the whole explanation, because it lowers the share that returns, to 33%, and friction lowers it as well. In the simulation about half of the fall returns. A widening that is less sudden would raise the share. Several conditions may act together, and we cannot tell how much each contributes.

> **Calculation.** Formulas for the tube of the simulation: Peak flow 13.6 mL/s, read from a plot: 0.48 m/s in 6 mm, 1.92 m/s in 3 mm; To the narrowest place: ½ × 1060 × (1.92² − 0.48²) = 1,839 Pa = 13.8 mmHg; Lasting loss: ½ × 1060 × (1.92 − 0.48)² = 1,104 Pa = 8.3 mmHg, both with unrounded speeds; Simulation over formula: 30 ÷ 13.8 = 2.2, 15.72 ÷ 8.3 = 1.9, 13.20 ÷ 8.3 = 1.6

A second comparison points the same way. Mirramezani and Shadden (2020) report from an earlier study of their own that, in realistic narrowings of coronary arteries, the loss at the sudden widening had to be multiplied by 1.52 [Mirramezani and Shadden 2020, 2.3. Expansions] to agree with simulations in three dimensions. Their model counts friction separately, so the factor concerns the widening alone. A factor that was fitted to one group of vessels need not hold for another.

### Irregular eddies behind the throat

Behind a severe narrowing the jet can break up into irregular eddies. Mancini et al. (2019) simulated the carotid arteries of a man of 75 years whose inner carotid had lost 76% of its diameter [Mancini et al. 2019, Methods], measured against the healthy artery beyond the narrowing. In a run with a constant flow, chosen as the worst case [Mancini et al. 2019, Methods], the flow was already unsteady in front of the narrowing [Mancini et al. 2019, General Flow Features], because of the branch and the bend there, and it became smooth again further downstream [Mancini et al. 2019, General Flow Features]. Two further choices limit this result. The liquid had the viscosity of water, so its Reynolds number was 3.3 times that of blood [Mancini et al. 2019, Discussion], and the authors expect weaker eddies in the living artery. The wall was rigid, and a soft one might damp a part of them [Mancini et al. 2019, Discussion]. The place and the onset of such eddies in a patient remain uncertain.

**To remember.** Ask of every pressure difference whether it is the fall to the narrowest place or the lasting loss, and at which flow. The 40% for half the diameter belong to idealised conditions. The formulas give the pattern, and simulations have found losses 1.5 to 2 times as large.

## 4. Backflow at an open end

**In short.** A model ends at a cut through a vessel that in reality continues. For a part of the beat, blood can come back through this cut, at least near the wall. The usual condition at an outlet gives a pressure and says nothing about the speed of the blood that enters. The calculation can then receive energy that nobody has specified, and it may fail. A small correction at the outlet prevents this. It is a device of the calculation, and it falsifies the flow close to the cut.

### When blood comes back

Our carotid artery ends in a cut. Let the flow swing by 0.8 times its mean, in one sine wave. The total flow always leaves the vessel, and yet blood enters through a thin ring at the wall during 26% of the beat (our calculation for a long straight tube). It is little, at most 3% of the mean flow. At a swing of 1.5 times the mean, the whole flow turns back for a moment, and up to 50% of the mean flow enters. The energy that comes in differs far more. At its highest moment it is less than a hundredth of a percent of the energy that the mean flow carries out for a swing of 0.8, and 11% for a swing of 1.5.

The reason is the same as in §2: the slow blood near the wall turns first. Behind a narrowing or an aneurysm, eddies that drift to the outlet can bring in much more.

### The energy that nobody specified

At most outlets the traction is given, for example a pressure from a lumped model (see Lecture 3 §5). If blood leaves, this is enough, because the blood arrives with a speed that the model has calculated. If blood enters, it comes from a part of the body that the model does not contain. The condition gives its pressure and not its speed.

The energy shows why this is dangerous. Blood that enters with the speed $u$ carries the energy $\tfrac12\rho u^2$ per volume, and the volume per second also grows with $u$. The energy brought in per second and area is therefore

$$
\tfrac12\rho\,u^3 .
$$

It grows with the third power of the speed. A little more inflow brings more energy, the flow becomes faster, and nothing in the condition sets a limit. This is the origin of the backflow instability, a well-known failure of simulations with open ends [Dong 2015, Section 1 Introduction]. A part of the inflow does no harm at low Reynolds numbers [Dong 2015, Section 1 Introduction]. Above several hundred to a thousand, depending on the shape [Dong 2015, Section 1 Introduction], a calculation can break down at once. The limits come from other flows than those in arteries. The peak Reynolds number of our carotid artery, about 600, lies in this range.

Two reflexes do not help. Neither a finer mesh nor a smaller time step [Dong 2015, Section 1 Introduction] cures the failure. Both reduce the error in solving the equations. Here a piece of information is missing.

### The correction

The usual remedy adds a traction at the outlet that acts only where blood enters and pushes against it. With $u$ for the speed of the entering blood, the push is $\beta\rho u^2$, and it takes away the energy $\beta\rho u^3$ per second and area. What remains is

$$
\left(\tfrac12 - \beta\right)\rho\,u^3 .
$$

For $\beta = \tfrac12$ the energy carried in by the motion is cancelled exactly, and for larger values more is taken away than comes in. Smaller values reduce it only. The pressure at the outlet can still do work on the entering blood, so even $\beta \ge \tfrac12$ is no guarantee for every outlet model.

**Figure 3.** Blood can enter at the wall of an outlet while the total flow still leaves. Left: speed across the vessel at the chosen moment, with inflow in magenta. Right: energy that the entering blood carries in, over the beat. *Try:* the opening state has a swing of 0.8 times the mean flow. Move the time until the ring of inflow disappears. Then raise the swing to 1.5, and the energy grows about a thousand times (the scale adjusts itself). Switch the correction on, and it is zero at every moment. *Simplified:* the profile of a long straight tube. The figure shows the energy of the inflow and does not simulate a failure.

The price is a wrong flow close to the outlet, because the added traction does not exist in the body. Speeds and wall shear stress there should not be interpreted. Another way is to move the cut far downstream [Dong 2015, Section 1 Introduction], which costs computing time. For a closing heart valve, where the direction of the flow changes quickly, one group judges the corrections to be not always reliable [Kaiser et al. 2020, Section 3.4 Fluid-structure interaction] and built a model without an open end.

Two meanings of the number β

This box helps to compare the values of β in papers and programs. The number means different things, depending on what stands in front of it. In this lecture the added traction is $\beta\rho u^2$. Dong (2015) lists papers with a factor of one half [Dong 2015, Section 1 Introduction] and others without it [Dong 2015, Section 1 Introduction], which are $\beta = \tfrac12$ and $\beta = 1$ here. The program lifex-cfd puts $\rho/2$ in front of its β [Africa et al. 2023, Section 2.2 Boundary conditions, ‘2.2.3 Neumann boundary conditions’], so that its value of 1 is our one half.

**To remember.** A value of β without its formula cannot be judged. Look at the factor in front.

**To remember.** If a simulation breaks down while flow is slowing, look at the outlets before refining the mesh. Report whether a correction was used, and leave out the results close to the cut.

## 5. The moving wall and its coupling to the blood

**In short.** Arteries widen with every beat. In a model, blood and wall must move together at their common surface and push each other with equal force. The mesh of the blood has to follow. The harder part is a question of inertia: when a thin wall moves outwards by a little, a long column of blood has to stream along the tube to fill the space. For the longest movement of a tube of the size of a carotid artery, the wall feels a mass 3,800 times its own (our calculation). If blood and wall are then calculated one after the other, and only force and movement are exchanged once per time step, the calculation fails at the usual small steps. A smaller time step does not help. Solving both together does, and so does a repeated exchange with damping.

### Two conditions at the surface

A model in which the blood loads the wall and the wall changes the flow is called a model of fluid–structure interaction, or FSI. At the inner surface of the vessel two conditions hold:

- **Same movement.** Blood sticks to the wall, so both have the same velocity, outwards as well as along the wall.
- **Same force.** The traction of the blood on the wall and the traction of the wall on the blood are equal and opposite.

Inside the wall the law of force holds with the stress of the wall (see Lecture 1 §4). The new difficulty is the space itself. The region filled with blood changes its shape, and the mesh on which the flow is calculated has to know about it.

### A mesh that follows the wall and not the blood

A mesh that is fixed in space loses the wall. A mesh that swims with the blood is soon torn apart. The way out is a mesh that moves by a rule of its own: at the wall with the wall, at the entrance not at all, and in between smoothly. This is the arbitrary Lagrangian–Eulerian description, or ALE.

The equations must then account for the movement of the mesh. A point of the mesh with the velocity $\boldsymbol w$ meets blood that passes it with the velocity $\boldsymbol u - \boldsymbol w$. So the first law of §1 becomes

$$
\rho\left(\left.\frac{\partial\boldsymbol u}{\partial t}\right|_{\text{mesh}} + \big((\boldsymbol u - \boldsymbol w)\cdot\nabla\big)\boldsymbol u\right) = -\nabla p + \mu\,\Delta\boldsymbol u .
$$

With $\boldsymbol w = 0$ this is the equation for a fixed mesh. At the wall $\boldsymbol w = \boldsymbol u$: no blood passes the mesh there, but the force is still handed over [Yao 2026, tutorial report, Section 7.6 FSI interface conditions and energy exchange]. The physical change that a piece of blood undergoes is the same for every mesh. Only its division into “seen by the mesh point” and “carried past the mesh point” differs.

**Figure 4.** Three meshes describe the same motion. Blood fills a space whose right end is a wall that moves to the right. *Try:* move the time from 0 to 1 for each mesh. The fixed mesh loses the wall, the mesh that moves with the fluid leaves the entrance, and the stretching mesh keeps both. The readout shows that the two parts of the change always add up to the same sum. *Simplified:* one dimension, and one speed everywhere, after an example in a tutorial by Yao (2026).

The method works as long as the mesh is only stretched. It cannot show surfaces that touch or separate [Yao 2026, tutorial report, Section 8.1 Limits of a boundary-fitted ALE description]. For an artery that widens by 5 to 10% this is no obstacle. For a valve that closes it is, as the box at the end of this section explains.

If the wall moves little, one can leave the mesh in place. The method of Figueroa et al. adds the stiffness and the mass of a thin wall to the equations of the fluid at its edge [Figueroa et al. 2006, Abstract]. The model then stores blood and carries waves on a mesh that does not move. In the authors’ own words its results differ from those of a moving mesh where the wall deforms by 10% or more [Figueroa et al. 2006, 1. Introduction].

### How heavy the blood is for the wall

Take the elastic tube of Figueroa et al.: 126 mm long, with a radius of 3 mm and a wall of 0.3 mm. For each area of the wall, the tube holds 5.3 times as much blood as wall. Now let the wall bulge outwards in the shape of half a sine wave along the tube, while the pressure is held at both ends. The bulge has to be filled, and the blood can only come from the ends. It must stream along a tube that is long and narrow. At its fastest place it moves 27 times as fast as the wall moves outwards.

> **Calculation.** Mass of the blood and mass of the wall: Per area of the wall: 1060 × 0.003 ÷ 2 = 1.59 kg/m² of blood; 1000 × 0.0003 = 0.30 kg/m² of wall; 1.59 ÷ 0.30 = 5.3

> **Calculation.** Speed along the tube against speed of the wall: Half a sine wave along the tube: 2 × length ÷ (π × radius); 2 × 126 ÷ (π × 3) = 26.7

The energy of motion grows with the square of the speed. Blood that streams 27 times as fast as the wall takes up 27² times the energy that it would need if it only moved along with the wall. All of it has to be supplied through the wall. The wall therefore feels blood of 5.3 × 27², or about 3,800 times its own mass.

> **Calculation.** Added mass over mass of the wall: 5.3 × 26.7² = 3,789, or about 3,800

This apparent mass is called added mass. For the movement of the example, its ratio to the mass of the wall is

$$
\frac{m_A}{\rho_s h} = \frac{\rho R}{2\rho_s h}\left(\frac{2L}{\pi R}\right)^2,
$$

with length $L$ and radius $R$ of the tube, and thickness $h$ and density $\rho_s$ of the wall. Blood and wall have almost the same density. The large number comes from the shape: long, narrow, and thin-walled. A wider and thicker tube of the size of an aorta (100 mm long, 10 mm radius, 1.5 mm wall of 1,100 kg/m³) has a ratio of about 130. Short movements along the tube have small ratios, because the blood has a short way.

### For which exchange a smaller time step helps

Many programs calculate the blood and the wall separately and exchange force and movement at the surface. This is called partitioned coupling. What happens then depends on how often they exchange and which values they use.

Suppose that the exchange takes place once per time step, and that the force on the wall is the one from the step before. The acceleration of the wall has a small error. In the next step the blood answers with a force that is wrong by the added mass times this error. The light wall follows this wrong force, and its acceleration is now wrong by a multiple of the first error, with the opposite sign. The multiple is the added mass divided by the mass of the wall. With a ratio of only 2, an error of 1 becomes −2, then 4, then −8. With the ratio of 3,800 it explodes within a few steps. The size of the time step does not appear in this argument, because force and inertia of the wall are both tied to the acceleration. This requires that the blood is taken as incompressible, as in this lecture, so that its pressure answers at once along the whole tube.

| Way of coupling                              | If the added mass exceeds the mass of the wall | Does a smaller step help?        |
|:---------------------------------------------|:-----------------------------------------------|:---------------------------------|
| One exchange per step                        | Fails at every step size                       | No                               |
| Exchange repeated, with damped corrections   | Converges if the damping is strong enough      | No, it requires stronger damping |
| Both solved as one system, called monolithic | No delay, no failure of this kind              | Not needed for stability         |

Ways of coupling a light wall to heavy blood. Our calculation for the longest movement of the tube above, with a thin elastic wall and without friction. In the first row the wall is advanced with the elastic force from the beginning of the step, its *old* elastic force. In the other two rows the force at the end of the step is used, the *new* elastic force. Two further ways stand in the box “Three conditions for stability in formulas”.

The sentence “a smaller time step does not help” thus belongs to the first two rows. In the second, the damping makes the calculation work, and not the step. The first row is the case that the tutorial by Yao reports from an analysis by Causin and others: the usual loosely coupled schemes can fail however small the time step is [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling]. The analysis holds for particular ways of coupling [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling]. We know it only through the tutorial, and the results in the table are our own. The rule about the smaller time step does not hold for every pair of models. Where blood in a rigid vessel meets a lumped model, a shorter step can help (see Lecture 8 §2).

**Figure 5.** With one exchange per step and the old elastic force, a smaller time step does not rescue the calculation. Left: size of the movement of the wall after each step. Right: added mass over mass of the wall for tubes of different length. *Try:* the opening state has one exchange and a step of 1 ms. Go down to 0.1 ms, and the movement still grows without limit. Then choose the new elastic force: 20 ms is stable, and 10 ms is not. Choose “solved together”, and every step works. *Simplified:* one movement of a tube of the size of a carotid artery, pressure held at both ends, no friction, and one simple rule for the steps in time, on which the limit between 10 and 20 ms depends. For tubes of a few millimetres the thin-wall model no longer holds.

### What works

**Repeat and damp.** Within one time step the exchange is repeated until both sides agree, and only a share of each correction is applied. For the movement above and very small steps, this share must stay below 0.0005, while a step of 1 ms would allow 0.03 with the rule in time of the box on stability. Shorter movements in the same tube would allow much more, but one share does not suit all of them [Yao 2026, tutorial report, Section 7.10 Worked partitioned time step: added mass and relaxation]. A fixed share is therefore slow, and practical programs adapt it from one repetition to the next.

> **Calculation.** Largest share of a correction: 2 ÷ (1 + 3,800) = 0.0005

**Solve both together.** A monolithic method has no delay. The blood is as heavy as before [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling], and the common system of equations is harder to solve.

**Exchange something else.** If the two sides exchange a combination of force and velocity, a single exchange can be enough. The tutorial cites a method that stayed stable for light walls in simplified test problems [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling].

Derivation of the added mass

This box derives the ratio from the two basic laws, without friction and for small movements. Let $\eta(z,t)$ be the widening of the radius and $u(z,t)$ the mean speed along the tube.

- *Volume.* Where the tube widens, less blood leaves a slice than enters it: $\partial u/\partial z = -(2/R)\,\partial\eta/\partial t$.
- *Force.* The pressure accelerates the blood: $\rho\,\partial u/\partial t = -\partial p/\partial z$.

Take the second equation along the tube and insert the first:

$$
\frac{\partial^2 p}{\partial z^2} = \frac{2\rho}{R}\,\frac{\partial^2\eta}{\partial t^2}.
$$

For a widening in the shape $\sin(\kappa z)$ the left side is $-\kappa^2 p$. So the pressure opposes the acceleration of the wall with the mass per area

$$
m_A = \frac{2\rho}{\kappa^2 R}.
$$

If the pressure is held at both ends, the longest movement is half a wave, and $\kappa = \pi/L$. This gives the formula of the text. If the inflow is given at one end, a quarter of a wave fits into the tube, $\kappa = \pi/(2L)$, and the added mass is four times as large. The published simulation had this second kind of entrance. The exact factor for a round tube differs from the formula by less than 1.5% for the two tubes named in this section, and by more for shorter ones. The derivation is ours. It leaves out bending of the wall and tension along it, which matter for short movements.

**To remember.** The added mass follows from the volume that has to move. Longer and narrower tubes make the blood heavier for the wall.

Three conditions for stability in formulas

This box gives the limits behind the table, for one movement of the wall with the stiffness $k$ per area, the time step $\Delta t$, and the ratio $r = m_A/(\rho_s h)$. All were derived for this lecture and tested by stepping the equations in time.

- *One exchange, old elastic force.* Unstable for every step if $r > 1$. If $r < 1$, stable for $k\,\Delta t^2 < 4(\rho_s h - m_A)$.
- *One exchange, new elastic force.* For $r > 1$ stable only if $k\,\Delta t^2 > 4(m_A - \rho_s h)$. For a very light wall this means $\Delta t > 2L/(\pi c)$, with the speed $c$ of the pulse wave in the tube. This limit belongs to an acceleration formed from the last three positions of the wall. With another common rule, the trapezoidal rule, the scheme is unstable for $r > 1$ at every step.
- *Repeated exchange, share $\omega_r$ of each correction.* For very small steps it converges if $0 < \omega_r < 2/(1 + r)$.

For the tube of the text the conditions mean:

| Way of coupling                                            | If the added mass exceeds the mass of the wall    | Does a smaller step help?         |
|:-----------------------------------------------------------|:--------------------------------------------------|:----------------------------------|
| One exchange per step, elastic force taken at the new time | Fails unless the step is large, here above 16 ms  | No, it makes the calculation fail |
| Exchange repeated within the step, full corrections        | The repetition diverges, unless the step is large | No                                |

Two further ways of coupling. The 16 ms are 64% of the time that the pulse needs to pass through this tube, and they hold only for the rule in time that we used.

A numerical example with $r = 2$ stands in the tutorial by Yao. Without damping the repeated values run 0, 3, −3, 9, −15 and move away from the right value of 1. With $\omega_r = 1/4$ the fourth repetition is at 0.996 (Yao 2026, tutorial report). The tutorial adds that its limit is no general criterion for all methods [Yao 2026, tutorial report, Section 7.10 Worked partitioned time step: added mass and relaxation]. The same is true of ours.

**To remember.** A statement on stability belongs to one scheme. Before applying it, check when the force and when the elastic answer are taken.

Native heart valves

This box describes how a heart valve is put into a flow in three dimensions. It is the hardest case of this section. The valves open and close passively [Shi et al. 2011, Models of the heart valves], moved by the blood. Their leaflets are thin and light, so the blood acts on them as an added mass [Zakerzadeh et al. 2017, Section 4.1 -. Methods for coupling blood flow with valve dynamics]. And they touch each other [Zakerzadeh et al. 2017, Section 4 -. Simulation approaches for BHV] when they close, which a stretching mesh cannot follow. In a lumped model (see Lecture 3 §4) a valve is only a door without a jet. Three descriptions place it in the flow.

| Description                                                     | Movement of the leaflets                                                                                                               | What it gives                                                                                  | What it cannot give                                                                                                                                                                                                                           |
|:----------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Surface that resists the flow                                   | Prescribed [Reduced 3D-0D aortic valve model 2025, Introduction], or from a simple equation                                            | Jet and opening, at almost no extra cost [Reduced 3D-0D aortic valve model 2025, Introduction] | Stress in the leaflets                                                                                                                                                                                                                        |
| Leaflet in a mesh that does not follow it (*immersed boundary*) | Calculated, free of the mesh of the blood [Zakerzadeh et al. 2017, Section 4.1 -. Methods for coupling blood flow with valve dynamics] | Movement, contact, and load on the leaflets                                                    | A reliable friction on the leaflet without a very fine mesh or a special variant of the method, since the layer next to it is resolved less well [Zakerzadeh et al. 2017, Section 4.1 -. Methods for coupling blood flow with valve dynamics] |
| Mesh that follows the leaflet                                   | Calculated                                                                                                                             | Flow resolved up to the surface                                                                | Full closure, because the mesh becomes strongly distorted [Zakerzadeh et al. 2017, Section 4.1 -. Methods for coupling blood flow with valve dynamics]                                                                                        |

Descriptions of a valve in a flow, from simple to detailed. One source is a review on artificial valves made of tissue (Zakerzadeh et al. 2017), the other a paper on a simplified model of the aortic valve (Reduced 3D-0D aortic valve model 2025).

Kaiser et al. (2020) built a model of the native aortic valve with the second method. It closes tightly and opens freely over several beats [Kaiser et al. 2020, Abstract]. This shows that the method works. It does not show that the valve of a certain patient would move in this way. What a narrowed or leaking valve means for the patient is a subject of the series on physics-informed models (hc3 §5).

**To remember.** A resisting surface is enough for the jet behind a valve. For the load on the leaflets, their movement and contact have to be calculated.

**To remember.** When a simulation with a moving wall fails, ask first how often blood and wall exchange their values in a time step, and only then about the size of the step.

## 6. Rigid or moving wall

**In short.** A rigid wall stores no blood and carries no wave. In two published simulations it made the pulse pressure 28% and 81% higher than a moving wall. For the wall shear stress two reviews report values up to 50% and 61% too high, and by our calculation the widening of the artery explains only a part of the 61%. Another paper cites a study in which the movement of the wall changed the velocities little. A rigid wall is enough for averages over the beat in a piece that is short against the pulse wave and stores little blood. For the flow or the friction at a certain moment, a short piece alone is no guarantee. A moving wall needs stiffness, thickness, and support, and these are seldom known for a patient.

### Pressure and wave

Two comparisons with everything else equal stand in the paper by Figueroa et al. (Figueroa et al. 2006). Both compare simulations with each other.

| Vessel                                                                                                                                             | Given at the ends                                                                                                                     | Pulse pressure, rigid                                                                           | Pulse pressure, moving                                                                          |
|:---------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|
| Tube of the size of a carotid artery, stretched by at most 5% [Figueroa et al. 2006, 3.1. Flow in an idealized model of the common carotid artery] | Inflow, and an impedance at the outlet                                                                                                | 25.56 mmHg [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model]                   | 19.96 mmHg [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model]                   |
| Abdominal aorta of a healthy person, widened by about 10% [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta]     | Measured inflow, and resistances at nine outlets [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] | 86.91 mmHg [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] | 47.98 mmHg [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] |

Rigid and moving wall in two simulated vessels.

With the rigid wall the pulse is 28% higher in the first vessel and 81% higher in the second. The reason is storage. A moving wall takes up blood during the ejection and gives it to the outlets afterwards [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model]. The second value is an upper case. Resistances store nothing, so the wall was the only store. With about 10%, the movement of this wall also reaches the limit from which the authors expect other results than from a moving mesh (§5). In the first vessel, the impedance at the outlet stores as well. This also shows a way out: with a rigid wall, the missing store can be added to the outlet as a compliance (see Lecture 3 §2). The pulse pressure is then better, but the wave is still missing.

> **Calculation.** Rigid against moving wall: 25.56 ÷ 19.96 = 1.28, or 28% higher; 86.91 ÷ 47.98 = 1.81, or 81% higher

In a rigid vessel, inflow and outflow are the same at every moment [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model]. The moving tube delayed the flow by 0.024 s [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model] over its 12.6 cm. For a wave alone, one dimension is enough (see Lecture 4).

### Wall shear stress

Here the reports are hard to compare, because they do not speak of the same quantity.

- **Little effect on the velocities.** Figueroa et al. cite an earlier study: under normal conditions the movement of the wall does not change the velocities much [Figueroa et al. 2006, 1. Introduction]. They add that this may not hold for the thoracic aorta [Figueroa et al. 2006, 1. Introduction], which widens more. The passage speaks of the velocities and not of the wall shear stress itself.
- **Up to 50% too high with a rigid wall.** This stands in a review on aneurysms of the abdominal aorta, with a reference and without the conditions [Ramazanli et al. 2025, 2.4. Coupling of Solid and Fluid Domains: Fluid–Structure Interaction (FSI)].
- **61% too high with a rigid wall.** This is the largest value at the peak of the beat, in laboratory models of healthy carotid arteries, as a survey reports it [Williamson et al. 2024, Background]. The survey speaks of a *relative* wall shear stress and does not say what it is related to. The calculation below assumes that the two models are compared directly.

We hold neither of the studies behind the last two values. Can the widening of the artery explain them? At the same flow, a wider vessel has less friction. To lower the wall shear stress by the factor 1.61, the soft model must have widened by 17 to 27% (our calculation). The elastic tube above stretched by 5%, which explains 10 to 16%. Something else must have contributed, for example another flow in the two models, or a single spot at the branch where a small shift of the stream matters much. The 61% are thus one laboratory result, and no factor with which rigid models could be corrected.

> **Calculation.** Width needed to explain 61%: If the stress falls with the width³: 1.61^(1/3) = 1.17; If it falls with the width²: √1.61 = 1.27

The two reviews disagree about the direction of the friction. The first says that rigid models give too high an OSI [Ramazanli et al. 2025, 6. Recent Findings]. The second says that they show too little backward flow [Williamson et al. 2024, Compliant Phantoms In-Vitro], which suggests the opposite. The first also reports that rigid models show too little of the eddies [Ramazanli et al. 2025, 2.4. Coupling of Solid and Fluid Domains: Fluid–Structure Interaction (FSI)]. The question is open.

### Loss of pressure in a narrowing

For a steady flow the wall seems to matter little. Gamilov et al. (2026) simulated symmetric narrowings with a rigid wall in three dimensions and compared the loss with a published model that has an elastic wall (Gamilov et al. 2026). The two differed by 2.17% on average [Gamilov et al. 2026, Validation of the synthetic database]. The number has to be read with care, because the models differ in two ways: in the wall, and in the number of dimensions. The second model assumes that the flow is the same all around the axis [Gamilov et al. 2026, Validation of the synthetic database], which is true for these narrowings as long as the flow is smooth. The authors conclude that the elastic wall adds little to the loss [Gamilov et al. 2026, Validation of the synthetic database], for steady flow and the narrowings of the study. In steady flow nothing is stored, so the result says nothing about the pulse. For crooked narrowings, the authors refer to an earlier study by which the asymmetry itself changes the loss considerably [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses].

### What a moving wall has to be told

A moving wall adds physics and also adds unknowns:

- **Stiffness and thickness.** In both simulations of the table, the stiffness was chosen so that the wall moved by a desired amount. It was not measured in the person.
- **Support.** An artery is embedded in tissue. Most studies of aortic aneurysms leave the outer side free, which can lead to wrong movements [Ramazanli et al. 2025, 4.2. External Wall Boundary]. Some use a constant pressure of 12 mmHg from outside [Ramazanli et al. 2025, 4.2. External Wall Boundary], others springs and dampers.
- **The load at the start.** An image shows an artery that is already under pressure. If the model takes this shape as unloaded and then applies the pressure, the artery is stretched twice. The stress that belongs to the image, the *prestress*, has to be found first.

With wrong values here, a moving wall can be further from the patient than a rigid one.

### The choice

A piece of 5 cm of our carotid artery is about 1% of the length of the pulse wave. The pressure is nearly the same at both ends, but the piece still stores blood: inflow and outflow differ by up to 30% of the swing of the flow, if the pressure swings by 20 mmHg to each side in one sine wave (see Lecture 1 §5). During a steep rise of the pressure they differ by more. Over a whole beat this averages to zero. For the mean flow, a rigid wall is therefore enough. For the mean loss of pressure in a narrowing it is a good approximation only if the piece stores little, because this loss grows with the square of the flow and so depends on the swing as well. For the flow at a certain moment behind the piece, a rigid wall is not enough.

| Question                                                           | Wall                                                  | Reason                                                                                                                                   |
|:-------------------------------------------------------------------|:------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| Average loss of pressure in a short, stiff narrowing               | Rigid                                                 | A short, stiff piece stores little, so the flow through it hardly changes                                                                |
| Pattern of the average friction in a short piece that moves little | Rigid, with the width at the mean pressure            | At one moment, the error is about two to three times the relative deviation of the width. Over the beat it is about half of that or less |
| Pulse pressure                                                     | Moving, or rigid with the missing store at the outlet | Storage                                                                                                                                  |
| Delay, reflection                                                  | Moving, or one dimension (see Lecture 4)              | A rigid vessel has no wave                                                                                                               |
| Flow in a vessel that widens by 10% or more                        | Moving, with a mesh that follows                      | The space itself changes                                                                                                                 |
| Stress inside the wall                                             | A model of the solid wall, loaded with the pressure   | The flow alone contains no stress of the wall                                                                                            |

Which wall for which question, our summary.

**To remember.** Let the wall move if the question is about the pulse, about the flow or the friction at a certain moment behind a piece that stores much, or if the vessel widens much, and only if stiffness, support, and the load at the start can be given. Otherwise take a rigid wall, state its width and the pressure that belongs to it, and leave the pulse pressure out of the results.

## 7. Summary

**In short.** The equations of the flow are known. The result depends on what is given at the ends, on the shape, and on the wall. The friction over a beat is condensed into numbers that hold only two facts. The loss behind a narrowing follows from a balance of momentum, up to a factor of about two against simulations. Backflow and a light wall make calculations fail for reasons that a smaller time step does not remove. A rigid wall is enough for averages over the beat in short pieces that store little blood.

- **Ends.** One elastic tube had a pulse pressure of about 20, 64, or 10 mmHg with three conditions at its end (simulation). At the same flow, a width that is 5% too small makes the friction 17% too high (our calculation for a straight tube).
- **Wall shear stress.** TAWSS is the average strength, RRT is one divided by the strength of the average, and OSI compares the two. Two quite different movements can have the same three numbers. In the papers that we hold, no calculated value was compared with a direct measurement in the same living artery.
- **Narrowing.** The lasting loss is $\tfrac12\rho(U_t - U)^2$. Half the diameter at 0.30 m/s, a moment near the peak, gives a fall of 5.4 mmHg, a lasting loss of 3.2 mmHg, and 5.8 mmHg by the rule of ultrasound (our calculation). The 40% that return hold for flat profiles, a jet as wide as the opening, a sudden widening, and steady flow without friction.
- **Backflow.** Blood that enters through an outlet brings an energy that nobody has specified. A correction removes it and falsifies the flow close to the cut.
- **Moving wall.** For the longest movement of a tube of the size of a carotid artery, the blood is 3,800 times as heavy as the wall (our calculation). With one exchange per time step and the old elastic force, the calculation fails at every step size. Solving both together avoids this.
- **Rigid wall.** It made the pulse pressure 28% and 81% higher in two simulations. Two reviews report a friction up to 50% and 61% too high, while another paper cites a study with little change of the velocities.

|                                   | Three dimensions, rigid wall                                                                                                                   | Three dimensions, moving wall                                                                                                                                                                                                            |
|:----------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **What does it calculate?**       | Velocity, pressure differences, and wall shear stress at every point                                                                           | The same, and in addition storage, the pulse wave, and the movement of the wall                                                                                                                                                          |
| **What does it leave out?**       | Storage and wave, the rest of the body, thinning of the blood if one viscosity is used                                                         | The rest of the body, often the support by the tissue around, and the stress at the start                                                                                                                                                |
| **Which data does it need?**      | Shape, flow at the entrance, a condition at every outlet                                                                                       | All this, and the stiffness and thickness of the wall, its support, and the pressure at the time of the image                                                                                                                            |
| **When is a simpler one enough?** | If an average over the cross-section answers the question: a lumped model for mean pressure and flow, a formula for a first estimate of a loss | If averages over the beat are asked for and the piece moves and stores little: a rigid wall. For the pulse pressure alone: a rigid wall with the missing store at the outlet. If only pressure and flow of the wave count: one dimension |

The four questions of the series for models in three dimensions.

## 8. Open questions

- **Is a calculated wall shear stress right in a person?** A test would need the velocity close to the wall at a much finer resolution than today’s imaging, in the same artery, at the same time, and without a model in between.
- **Does one of the indices predict an event?** The study of aneurysms in §2 looked back at images taken after the bleeding. A limit fixed in advance and tested on new patients would be needed.
- **How much does the movement of the wall change the friction?** Two reviews report values up to 50% and 61% too high with a rigid wall, and an earlier study found little change of the velocities. A comparison that keeps the average flow at every outlet equal, and reports the width of the rigid model, could separate the widening from the other causes.
- **How irregular is the flow behind a narrowing in a living artery?** The simulation in §3 used the viscosity of water and a rigid wall. Both probably make the eddies stronger than in the person.
- **Which support does the surrounding tissue give?** The studies of aortic aneurysms use a free outer side, a constant pressure, or springs. Which of them comes closest to a person has to be measured.

## 9. Check yourself

**Explain**

1.  Why can a model with a rigid wall give the right wall shear stress at a wrong blood pressure? Why not a model with a moving wall?
2.  RRT is presented as a third index beside TAWSS and OSI. Explain why it adds nothing.
3.  Behind a narrowing one uses the balance of momentum and not the balance of energy. Why?

**Estimate**

4.  An artery of 6 mm is narrowed to 3 mm. In front of the narrowing the speed is 0.40 m/s. Calculate the fall to the throat, the lasting loss, and the value by the rule of ultrasound, with 1,060 kg/m³ and 133.3 Pa per mmHg.
5.  The elastic tube of §5 is shortened from 126 to 20 mm. How large is the ratio of added mass to the mass of the wall now?

**Diagnose**

6.  A simulation of a branching artery always breaks down shortly after the peak of the beat. A finer mesh and half the time step change nothing. The wall is rigid. What do you check?
7.  A group calculates blood and wall with two programs and one exchange per step. At 1 ms the run fails, at 0.1 ms it fails earlier. They conclude that 0.01 ms is needed. What do you answer?
8.  A paper reports that 40% of the pressure returned behind a narrowing of “50%” in a patient, and calls this a confirmation of the formula. What do you want to know?

**Decide**

9.  A clinic wants to know where on the wall of a carotid branch the average friction is low, and also how large the pulse pressure in the artery is. The arm pressure and the flow by ultrasound are available. Which wall do you choose?

**Research**

10. Design a study that tests whether a rigid wall is good enough for the average wall shear stress in the carotid artery. What must be equal in both models, and which result would settle the question?

Answers

1.  The equations contain only differences of pressure. A constant added at all ends changes no speed. If the wall moves, the pressure sets the width, and the width sets the friction (§1).
2.  RRT is one divided by the strength of the average arrow. TAWSS and OSI together already give this strength: (1 − 2 OSI) × TAWSS (§2).
3.  Behind the throat an unknown part of the energy goes into eddies. The momentum is not affected by this. It changes only through the force of the pressure, if friction at the wall is neglected (§3).
4.  The speed in the throat is 1.6 m/s. The fall is ½ × 1060 × (1.6² − 0.4²) = 1,272 Pa = 9.5 mmHg. The lasting loss is ½ × 1060 × 1.2² = 763 Pa = 5.7 mmHg. The rule gives 4 × 1.6² = 10.2 mmHg (§3).
5.  The ratio grows with the square of the length: 3,800 × (20 ÷ 126)² = 96. This is still far above 1, so one exchange per step with the old elastic force still fails at every step size. With the new elastic force and the rule in time of the box on stability, it would be stable only above about 2.5 ms (§5).
6.  The outlets. After the peak the flow slows down, and blood can come back through the cut, first at the wall. A finer mesh and a smaller step do not supply the missing condition. Look at the direction of the flow at the outlets, then use a correction or move the cut downstream (§4).
7.  The size of the step does not appear in the factor by which the error grows, if the wall is advanced with its old elastic force. If it is advanced with the new one, a smaller step does not help either, and with some rules in time it even makes things worse. In both cases the remedy is to repeat the exchange with damping, or to solve both together (§5).
8.  Whether 50% means the diameter or the area. Where and when the pressure was read behind the narrowing. How large the fall and the loss were, and not only their ratio. The formula gives 40% for half the diameter under conditions that a patient does not meet: a sudden widening, flat profiles, a jet as wide as the opening, no friction, and steady flow. Two deviations can cancel (§3).
9.  For the pattern of the average friction in a short piece, a rigid wall with the width at the mean pressure is enough. It must not be used for the pulse pressure. This needs a store: a moving wall, or a compliance at the outlets. If the store is fitted to the pressure at the arm, the model returns the pulse pressure of the arm, because it was put in. The pulse changes along the arteries, so the pulse pressure of the carotid artery has to be measured there or estimated, for example with a model in one dimension that reaches from the arm to the neck. The two questions can be answered by two models (§6 and Lecture 4).
10. One possibility: the same shape at the mean pressure, the same inflow, and the same average flow in both branches. The flow cannot be equal at every moment at the entrance and in both branches, because only the moving wall stores blood. The stiffness has to be measured, for example from the change of width over the beat in ultrasound. Fix beforehand which quantity counts, such as the area of wall below a certain average friction, and which difference would be too large. The comparison shows the effect of the movement. It does not show that either model is right, since this needs a measurement near the wall (§§2 and 6).

## 10. Limits of the evidence

**In short.** Nearly all published results of this lecture compare models with each other. The laboratory value for the effect of the wall reaches us through a survey. The formulas for the narrowing and the added mass are for simple shapes and idealised flow. They show what is large and what is small.

- **A made-up person.** The speed of 0.30 m/s in §3 was chosen because it gives round numbers. It is higher than the peak of the invented beat. At this peak, the lasting loss would be 2.2 and not 3.2 mmHg.
- **One paper for many numbers.** The three ends of a tube, the narrowed tube, and the comparison of rigid and moving walls all come from Figueroa et al. (2006). The authors themselves write that their method still has to be validated [Figueroa et al. 2006, 4. Conclusions and future work], against other methods and against experiments.
- **A value read by eye.** The peak flow of 13.6 mL/s in the narrowed tube was read from a plot, to within about 0.2 mL/s. This changes the formula values by about 3%. The paper prints a largest Reynolds number of 2,100 [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery] at the narrowing and does not define it. From the plotted flow, the width of the throat, and the viscosity in the paper we obtain about 1,530.
- **Second-hand values.** The 50% and 61% for the wall shear stress, the statement that the movement of the wall changes the velocities little, and the analysis of the coupling by Causin and others are known to us only through papers that cite them.
- **Narrowing in steady flow.** The 2.17% hold for symmetric narrowings and steady flow, and they compare two models. The same authors also compared their simulation with a bench experiment on an asymmetric narrowing [Gamilov et al. 2026, Validation of the synthetic database] and found a mean difference of 3.55%. The liquid was water, and the flow was steady.
- **Coupling in one movement.** The limits in §5 were calculated for one movement of a thin elastic tube without friction. In a real mesh many movements occur together. The longest one has the largest added mass.
- **Points where sources disagree.** Low as well as high friction has been linked to the bleeding of aneurysms (§2). The effect of a rigid wall on the reversal of the friction is reported differently, and the reports on the size of the friction do not speak of the same quantity (§6).

Table of evidence

This table lists the published results on which the lecture rests, with the kind of evidence.

| Result                                                     | Source                                                  | Kind of evidence                                 | Cases                                                      |
|:-----------------------------------------------------------|:--------------------------------------------------------|:-------------------------------------------------|:-----------------------------------------------------------|
| Pulse pressure with three kinds of end                     | Figueroa et al. 2006                                    | simulation, moving wall                          | 1 idealised tube                                           |
| Rigid against moving wall, pulse pressure                  | Figueroa et al. 2006                                    | model against model                              | 1 tube, 1 healthy person’s aorta                           |
| Loss in a narrowed tube                                    | Figueroa et al. 2006                                    | simulation, moving wall                          | 1 tube                                                     |
| Factor 1.52 on the loss at the widening                    | Mirramezani and Shadden 2020, citing their earlier work | formula against simulation                       | realistic coronary narrowings, number not stated           |
| Irregular flow behind a narrowing                          | Mancini et al. 2019                                     | simulation, rigid wall, water, constant flow     | 1 patient                                                  |
| 2.17%                                                      | Gamilov et al. 2026                                     | model against model, steady flow                 | symmetric narrowings of several degrees                    |
| 3.55%                                                      | Gamilov et al. 2026                                     | simulation against bench                         | 1 asymmetric narrowing                                     |
| Weak friction in aneurysms that had bled                   | Xiang et al. 2011                                       | simulation in patients, looking back, rigid wall | 119 aneurysms, 38 had bled                                 |
| Indices on two meshes                                      | Evju et al. 2017                                        | simulation in patients, rigid wall               | 38 aneurysms, finest meshes in 5                           |
| Spread between groups                                      | Valen-Sendstad et al. 2018                              | simulation, rigid wall                           | 26 teams with 27 sets of results in the table, 5 aneurysms |
| 61% too high with a rigid wall                             | Geoghegan et al., quoted by Williamson et al. 2024      | laboratory, velocity measured by light           | not stated in the survey                                   |
| 50% too high with a rigid wall                             | quoted by Ramazanli et al. 2025                         | not stated in the review                         | not stated                                                 |
| Failure of loosely coupled methods                         | Causin et al. 2005, quoted by Yao 2026                  | mathematical analysis                            | simplified model                                           |
| 40%, 3.2 mmHg, 3,800, the four movements, the limits in §5 | ours                                                    | calculations                                     | made-up values                                             |

**To remember.** Look for a row in which a calculated wall shear stress meets a directly measured one in the same person. There is none.

**To remember.** Agreement between two simulations shows that they solve the same problem alike. Whether it is the problem of the patient has to be shown by a measurement in the patient.

## Further reading

- Figueroa et al. (2006): blood flow with a moving wall on a mesh at rest, with clear examples of what the ends decide (Figueroa et al. 2006).
- Vignon-Clementel et al. (2006): the outlets of models in three dimensions (Vignon-Clementel et al. 2006).
- Ramazanli et al. (2025): a review of models of the abdominal aorta with an aneurysm, with a long part on the conditions at the ends (Ramazanli et al. 2025).
- Yao (2026): a tutorial on moving meshes and on coupling, with examples that can be calculated by hand (Yao 2026, tutorial report).
- Dong (2015): the energy balance at an open end (Dong 2015).
- Zakerzadeh et al. (2017): methods for the aortic valve and its replacements (Zakerzadeh et al. 2017).
- Background modules: M5 §4 for the equations of the flow, M5 §7 for pulsating flow in a tube, M5 §8 for the indices of the wall shear stress, and M2 §4 and §5 for stability in time.
- Related lectures: Lecture 1 §5 for the ladder of models, Lecture 2 for the straight tube, Lecture 3 §5 for outlets, Lecture 4 for waves, Lecture 8 §2 for the exchange with a model of the circulation, Lecture 10 for mesh, time step, and splitting, and Lecture 12 for the tests that a model has to pass.
- Series on physics-informed models: hc5 §2 for a narrowed aorta in patients, hc6 §2 for the test with 26 teams, and hc3 §5 for the valves of the heart.

## References

- Africa et al. 2023. lifex-cfd: an open-source computational fluid dynamics solver for cardiovascular applications. https://arxiv.org/abs/2304.12032
- Colebank et al. 2024. Guidelines for mechanistic modeling and analysis in cardiovascular research. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Dong 2015. A Convective-like Energy-Stable Open Boundary Condition for Simulations of Incompressible Flows. https://arxiv.org/abs/1506.01320
- Evju et al. 2017. Robustness of common hemodynamic indicators with respect to numerical resolution in 38 middle cerebral artery aneurysms. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0177566
- Fan et al. 2025. Integrated multidisciplinary approach to aneurysm hemodynamic analysis: numerical simulation, in Vitro experiment, and deep learning. https://pmc.ncbi.nlm.nih.gov/articles/PMC12172625/
- Figueroa et al. 2006. A coupled momentum method for modeling blood flow in three-dimensional deformable arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/07/CMM-CMAME-2006.pdf
- Gamilov et al. 2026. Physics-informed neural network for evaluating pressure drop in arterial stenoses based on simulation data. https://crm-en.ics.org.ru/uploads/crmissues/crm_2026_3/14_gamilov_en.pdf
- Holdsworth et al. 1999 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/10475577?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/10475577?resultType=core&format=json
- Kaiser et al. 2020. A Design-Based Model of the Aortic Valve for Fluid-Structure Interaction. https://arxiv.org/abs/2010.02346
- Mancini et al. 2019. High-Frequency Fluctuations in Post-stenotic Patient Specific Carotid Stenosis Fluid Dynamics: A Computational Fluid Dynamics Strategy Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC6527791/
- Mirramezani and Shadden 2020. A distributed lumped parameter model of blood flow. https://pmc.ncbi.nlm.nih.gov/articles/PMC7725998/
- Ramazanli et al. 2025. Modeling Techniques and Boundary Conditions in Abdominal Aortic Aneurysm Analysis: Latest Developments in Simulation and Integration of Machine Learning and Data-Driven Approaches. https://pmc.ncbi.nlm.nih.gov/articles/PMC12108684/
- Reduced 3D-0D aortic valve model 2025. A reduced 3D-0D fluid–structure interaction model of the aortic valve that includes leaflet curvature. https://pmc.ncbi.nlm.nih.gov/articles/PMC12245969/
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Shibeshi and Collins 2005. The Rheology of Blood Flow in a Branched Arterial System. https://pmc.ncbi.nlm.nih.gov/articles/PMC1552100/
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- Vignon-Clementel et al. 2006. Outflow boundary conditions for three-dimensional finite element modeling of blood flow and pressure in arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/08/BC-CMAME-2006.pdf
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Xiang et al. 2011. Hemodynamic-Morphologic Discriminants for Intracranial Aneurysm Rupture. https://pmc.ncbi.nlm.nih.gov/articles/PMC3021316/
- Yao 2026, tutorial report. Arbitrary Lagrangian-Eulerian (ALE) Formulation. https://research.chalmers.se/publication/551355/file/551355_Fulltext.pdf
- Zakerzadeh et al. 2017. Computational Methods for the Aortic Heart Valve and its Replacements. https://pmc.ncbi.nlm.nih.gov/articles/PMC6542368/
