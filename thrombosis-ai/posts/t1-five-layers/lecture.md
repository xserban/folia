# Five layers and three shear regimes

Source: https://xserban.github.io/folia/thrombosis-ai/posts/t1-five-layers/ · Version 0.31 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Shankar et al. 2022, Author summary], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what a blood clot is, how the flow influences the way in which it forms, and why a model of clotting is divided into layers. This lecture opens the series. It assumes experience with machine learning and no knowledge of blood flow or clotting.*

## Introduction

A thrombus is a blood clot that forms inside a blood vessel or on a medical device. It can block the flow, or break off and block a vessel further downstream. Such clots initiate heart attacks and strokes [Shankar et al. 2022, Author summary], and a scientific statement on digital models of thrombosis puts its share at one quarter of all deaths worldwide [de Vecchi et al. 2026, Introduction]. In other situations a clot is wanted, because it stops a bleeding or closes a dangerous bulge of a vessel. In both cases a model that predicts where a clot forms, how fast, and how firmly it holds would be useful, and this series asks where machine learning can improve such models.

This first lecture explains what such a model has to compute. Two facts make the task difficult. The first is that the mechanism of clotting depends on the flow. In slow blood a clot is built by chemistry, whereas in very fast blood it is built by a long protein that the flow itself unrolls. A model made for one of these cases omits what matters in the other. The second is that the process extends over very different sizes and times. Some bonds between two molecules form within microseconds, a clot grows within minutes or hours, and its consequences for a patient appear after months. No single set of equations covers this range at an affordable cost, so the work is divided into layers, each with its own equations and its own difficulty.

**Running example.** An aneurysm is a bulge in the wall of an artery. In the arteries of the brain, aneurysms are found in about 2–3% of the population. If one ruptures, the bleeding is fatal in more than 30% of cases [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Introduction]. One treatment is the flow diverter, a braided tube of fine wires that is brought in through a catheter and expands by itself in the artery, across the opening of the aneurysm [Sarrami-Foroushani et al. 2021 (FD-PASS), In-silico trial of intracranial flow diverters replicates and expands insights from conve…]. It reduces the flow into the bulge, so that a clot forms there and closes it [Sarrami-Foroushani et al. 2021 (FD-PASS), In-silico trial of intracranial flow diverters replicates and expands insights from conve…]. Here the clot is wanted, and it forms in slow blood. Many numbers on this case come from a *virtual trial* (an in silico trial) called FD-PASS, in which the device was placed by computer in the vessels of 82 patients [Sarrami-Foroushani et al. 2021 (FD-PASS), Results]. In that trial the sacs were on average 9.0 mm in size and the necks 5.5 mm wide . Both are our pooled means of two published groups, 8.9 mm for 34 aneurysms with a side branch and 9.1 mm for 48 without [Sarrami-Foroushani et al. 2021 (FD-PASS), Results], and 5.6 and 5.4 mm for the necks [Sarrami-Foroushani et al. 2021 (FD-PASS), Results]. Figure 1 shows the parts and their names. The case returns in most lectures of the series.

> **Calculation.** Mean size of sac and neck: Sac: (34 × 8.9 + 48 × 9.1) ÷ 82 = 9.0 mm; Neck: (34 × 5.6 + 48 × 5.4) ÷ 82 = 5.5 mm; The spread is large: standard deviations of 3.1 and 4.5 mm for the sac, 1.4 and 1.3 mm for the neck

**Figure 1.** The running example in three states. The *parent artery* carries blood past an opening, the *neck*, into the bulge, the *sac*. Without the device, blood circulates in the sac. With the device, less blood enters and the blood in the sac is slow, while the artery stays open. In the last state a clot fills the sac. *Try:* go through the three states and watch the flow in the sac. *Simplified:* a drawing and not a simulation. The sizes of neck and sac are the pooled means given above, and the artery is drawn 4 mm wide, an assumed value (§2). The wires are drawn much too thick and too few.

The second case is a small vessel with a stenosis, a local narrowing. Shankar and colleagues simulated the growth of a clot in a tube 60 µm wide, about the width of a hair, with a narrowing in its middle [Shankar et al. 2022, Thrombus growth in a stenosis]. In the narrowing the blood is fast, and the clot is not wanted. The lecture calls this case *the narrowed vessel* and uses it for fast flow, whereas the aneurysm stands for slow flow and for the layers.

**Outline.** The background section introduces blood, the reactions that lead to a clot, and the flow near a wall. §1 describes what clots consist of, under which conditions they form, and how long they take. §2 calculates the wall shear rate, how fast the velocity changes near a wall, and how a narrowing changes it, and it introduces the residence time. §3 uses the result to order the mechanisms of clotting into three regimes. §4 divides the modelling into five layers and follows the aneurysm through all of them, and §5 names the main difficulty of each layer. §6 compares the ways in which the layers are tested. §10 lists the evidence for the main results.

**To remember.** Before you choose or judge a model of clotting, establish two things: how fast the blood flows where the clot forms, because this helps determine which mechanism dominates, and which question the model is to answer, because this decides the layer.

## Background: blood, clotting, and flow near a wall

**In short.** Blood is a protein solution that carries red cells and platelets. A clot is built from platelets, which stick to a damaged wall and to each other, and from fibrin, a mesh of fibres that a chain of reactions produces. The flow brings the material, carries reaction products away, and pulls at everything that sticks to the wall. The shear rate measures how fast the velocity changes near the wall, and the shear stress is the resulting force per area.

A model of clotting combines three subjects that are usually taught apart: the components of blood, the chemistry of clotting, and fluid mechanics. This section introduces the terms from each that the lecture needs. Readers who know them can proceed to §1.

### Blood and its components

Blood is a suspension. Its liquid part, the plasma, is water with dissolved salts and proteins. Red blood cells carry oxygen and occupy about 45% of the volume [van Kempen et al. 2016, Introduction]. This share is called the haematocrit. Platelets are much smaller and take up far less of the volume. They are disc-shaped fragments of larger cells without a nucleus, of the order of one micrometre in size [Shankar et al. 2022, Introduction], and their task is to seal damaged walls.

A platelet at rest does not stick to a healthy vessel. It becomes sticky when it is *activated*: it changes its shape, releases substances from its interior, and switches receptors on its surface into a binding state. The signals that activate it are called agonists. Collagen, a protein of the vessel wall that is exposed by damage, is one of them, and others such as ADP and thromboxane are released by the platelets themselves [Shankar et al. 2022, Introduction]. Because an activated platelet releases signals that activate its neighbours, activation can spread through a growing clot.

### From tissue factor to fibrin

The second building material of a clot is fibrin. It is made from fibrinogen, a protein dissolved in plasma. The enzyme thrombin cuts small pieces off fibrinogen, and the remaining molecules join into fibres, which form a mesh.

Thrombin is not present in active form in flowing blood. It is produced when needed, by the coagulation cascade. This is a chain of enzymes, the *clotting factors*, in which each activates the next. The factors carry Roman numerals, and an added “a” marks the active form, so that factor X is the inactive and factor Xa the active enzyme. One way to start the chain is tissue factor, a protein in the wall that meets the blood when the wall is damaged. It binds to factor VIIa, of which a little is always present in the blood. This pair activates factor X, and it does so about 10⁵ times faster than factor VIIa without tissue factor [Okorie et al. 2008, Introduction]. Factor Xa in turn leads to the production of thrombin. Thrombin stands at the end of the chain and has three effects: it produces fibrin, it activates platelets, and it accelerates earlier steps of its own production.

This last effect is a positive feedback, and it is opposed by losses. Inhibitors in the plasma bind the active enzymes, and the flow carries enzymes away. A system with feedback and losses behaves like a switch. Below a certain stimulus the losses dominate and almost nothing happens, whereas above it the production of thrombin accelerates by itself. Readers can think of the threshold at which a branching process no longer dies out. That the cascade has such a threshold matters throughout the series, because near a threshold a small error of the input changes the outcome completely.

### Flow near a wall

Blood moves fastest in the middle of a vessel and not at all directly at the wall. Between the two, the velocity changes with the distance from the wall. The rate of this change is the shear rate $\dot\gamma$. It is a velocity divided by a distance, so its unit is 1/s, written s⁻¹. A shear rate of 1,000 s⁻¹ means that blood one micrometre further from the wall moves faster by one millimetre per second. In a vessel the shear rate is usually largest at the wall, and this value is the wall shear rate. In this lecture $\dot\gamma$ always means the value at the wall, unless stated otherwise.

Layers of a fluid that slide over each other exert a force on each other, and the lowest layer exerts it on the wall. The force per area is the shear stress. For a fluid with constant viscosity $\mu$ it is

$$
\tau = \mu\,\dot\gamma .
$$

At the wall, $\tau$ is called the wall shear stress. Blood does not have a constant viscosity: it becomes thinner as the shear rate rises [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Hemodynamics simulations]. Many simulations of larger vessels still use one value, for example 0.0035 Pa·s [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods], and this lecture does the same. A wall shear rate of 1,000 s⁻¹ then corresponds to a wall shear stress of 3.5 Pa . Some papers use the unit dyn/cm², of which 10 are one pascal.

> **Calculation.** Wall shear stress from the shear rate: 0.0035 Pa·s × 1,000 per second = 3.5 Pa; 1 Pa = 10 dyn/cm², so this is 35 dyn/cm²

The two quantities answer different questions. The shear rate describes the motion: how fast blood passes at a given distance from the wall, and how quickly neighbouring parts of the blood move apart. The shear stress describes the force: how strongly the flow pulls at a cell or a molecule that is attached to the wall. With a constant viscosity they are proportional, and papers often use one as a measure of the other. Outside the body they can be separated, for example by an experiment in a thinner or thicker liquid, and a threshold measured there as a rate need not hold as a rate in blood. §3 contains such a case.

Viscosity also determines whether a flow is smooth. The Reynolds number compares the inertia of the moving fluid with its viscous forces. If it is far below 1, the flow follows a smooth wall closely. If it is in the hundreds, the flow can separate from the wall behind an obstacle and form eddies. The background module on flow and transport of blood (M5 §5) explains the Reynolds number and its limits.

**To remember.** Establish for every threshold in a paper whether it is a shear rate or a shear stress, and in which liquid it was measured. The two can be converted only if the viscosity is known.

## 1. Clots in the body

**In short.** A clot consists of platelets and of fibrin, with red cells trapped in the mesh. The groups whose work is read here describe clots of fast blood as mostly platelets, which can grow within minutes, and clots of slow blood as mostly fibrin with trapped red cells, which can take hours to begin. Three conditions favour the slow kind: slow flow, a changed wall, and blood that clots easily. A second set of three conditions describes the fast kind. The flow at the site, and not the name of the vessel, indicates which of the two is more likely to apply, and an aneurysm on an artery is an example.

The components of the background section can be combined in different proportions, and the result differs in firmness, in colour, and in the time that it needs. These differences are not accidental. They reflect the conditions under which the clot formed, and they indicate what a model of it has to contain. We begin with the material, continue with the conditions, and then compare the time courses.

### The material of a clot

All clots contain platelets and fibrin, but not in equal shares. Three groups that model clotting describe a similar dependence on the flow. Fogelson and colleagues write that in very slow flow a clot is mostly fibrin, and platelets are few but indispensable. Clots behind the valves of veins are of this kind. In fast flow a clot is mostly platelets, which is typical of arteries and arterioles, the smallest arteries [Fogelson group, Earlier modeling of blood clotting (web page), ¶44]. Mohammadi Bagheri and colleagues also associate slow flow with fibrin-rich clots that trap many red cells [Mapping Computational Thrombosis Modelling to Shear Regimes:, 1.1. Regime 1 (\<200 s\<sup\>−1\</sup\>)], and the fast flow of narrowed arteries with clots rich in platelets [Mapping Computational Thrombosis Modelling to Shear Regimes:, 1.3. Regime 3 (1000–10,000 s\<sup\>−1\</sup\>)]. Méndez Rojano and colleagues report the contrast for devices, and in terms of the shear stress rather than the flow. Where it is low, as in blood oxygenators and their tubing, platelets are activated little and most clots are rich in fibrin and red [Méndez Rojano et al. 2022 (fibrin-enhanced device thrombosis model, PLoS Comput Biol), Introduction], whereas clots rich in platelets are reported where the shear stress is high, in prosthetic heart valves and in pumps that support the heart [Méndez Rojano et al. 2022 (fibrin-enhanced device thrombosis model, PLoS Comput Biol), Introduction].

These statements stand on a group’s own web page, in the introduction of a modelling paper, and in a survey that maps models of clotting to shear regimes. They summarise earlier experiments that were not read for this lecture, and they give no shares of platelets or fibrin for a given shear rate. For the two ends, very slow and very fast flow, the three accounts agree. For the ordinary flow of arteries between them they do not: Mohammadi Bagheri and colleagues still name fibrin as the main structural material [Mapping Computational Thrombosis Modelling to Shear Regimes:, 1.2. Regime 2 (200–1000 s\<sup\>−1\</sup\>)] there. The lecture therefore uses the composition as a tendency and not as a rule with a threshold.

Red cells do not build the clot, but the fibrin mesh traps them. A clot with many red cells is dark and is called a *red thrombus*, whereas a clot of platelets with few red cells is pale and is called a *white thrombus*. The composition changes the mechanical behaviour. A modelling study summarises older mechanical tests in its introduction: clots with contracting platelets were stiffer, and clots with red cells were softer [van Kempen et al. 2016, Introduction].

**The material in the aneurysm.** Whether a sac is closed by a white or a red thrombus may matter for the patient. The authors of the virtual trial, who also simulated clots, describe the white kind as rich in fibrin and platelets [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods], and the red kind as less organised and constantly renewed. They cite a suggestion that red thrombi could be a sign of a later rupture [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. This is a hypothesis and not an established relation. For a model it has a consequence all the same: “a clot has formed” may be too coarse a result, and the composition has to be computed as well.

### Two sets of conditions

Clotting in the wrong place needs more than one cause. For slow flow the classical summary is Virchow’s triad: damage to the vessel lining, stasis of the blood, and hypercoagulability [Tuna et al. 2024 (platelet biorheology review), 1. Introduction]. *Stasis* means that the blood stands almost still. *Hypercoagulability* means that it clots more readily than normal, for example because of a changed amount of a clotting factor. The lining of the vessels is the endothelium, a layer of cells that keeps healthy walls from triggering a clot.

Each condition corresponds to an input of a model. Stasis is a property of the flow, so the model needs a velocity field. Damage is a property of the wall, so the model needs a boundary condition that states where the wall starts the reaction and how strongly. The surface of a device takes this place where the blood touches metal or plastic. Hypercoagulability is a property of the blood, so the model needs concentrations and reaction rates, ideally those of the patient.

The triad is incomplete for fast flow. There, a review of platelet mechanics describes an alternative triad: von Willebrand factor, a high shear rate, and a surface on which clots can form [Tuna et al. 2024 (platelet biorheology review), 1. Introduction]. Von Willebrand factor is a very long protein in the plasma to which platelets can bind, and §3 describes how the flow activates it. In this second list, stasis is replaced by its opposite. Fast flow thus does not protect against clots. It prevents one kind and makes another possible.

**The conditions in the aneurysm.** An aneurysm of the brain lies on an artery, and arterial clots are commonly described as clots of fast flow. Behind a flow diverter, however, the blood in the sac is slow. The virtual trial therefore modelled the clot in the sac as a clot of stasis: stasis alone starts and spreads it, whereas damage of the wall and strong shearing of platelets are not modelled as triggers [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. This is an assumption of the model. It shows that a mechanism is chosen by the flow at the site, and not by the name of the vessel.

### The time course of a clot

The two kinds of clot also differ in pace. The table collects times from the sources of this lecture, ordered from the first contact to the closure of an aneurysm.

| Process                                                                          | Time                                                                                                                                                                        | Kind of evidence                                                                                                                                             |
|:---------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Platelets in contact with collagen are activated and release signals             | about 1 minute [Shankar et al. 2022, Thrombus growth in a microfluidic device]                                                                                              | simulation of one small channel                                                                                                                              |
| A platelet clot closes a strongly narrowed vessel, 60 µm wide, drawn in Figure 2 | about 3 minutes [Shankar et al. 2022, Thrombus growth in a stenosis]                                                                                                        | simulation                                                                                                                                                   |
| Fibrin forms on a surface with sufficient tissue factor                          | within 5 minutes [Okorie et al. 2008, Discussion]                                                                                                                           | bench test with human blood                                                                                                                                  |
| Production of thrombin accelerates in a vein                                     | hours, where an arterial clot takes minutes [Fogelson group, Earlier modeling of blood clotting (web page), ¶14]                                                            | simulation, described by its authors                                                                                                                         |
| Platelets pull the fibrin mesh together                                          | 20–90 minutes [Pancaldi et al. 2022 (fibrin network modelling review), Table 1]                                                                                             | review                                                                                                                                                       |
| An aneurysm is closed after treatment with a flow diverter                       | in 73.6–86.8% of cases after six months to one year, and in 95.2% after five years in the one trial with this follow-up [Sarrami-Foroushani et al. 2021 (FD-PASS), Results] | patients in three clinical trials, with 109, 207, and 141 aneurysms [Sarrami-Foroushani et al. 2021 (FD-PASS), Results], the five-year result from the first |

Two observations follow. First, the venous process is slower to begin, by a factor of the order of ten to a hundred. A vein valve produces no fast sequence of platelets on collagen: in the model of the fourth row, platelets and other cells collect slowly on a wall that exposes no collagen [Fogelson group, Earlier modeling of blood clotting (web page), ¶14], and thrombin follows only after enough of them have arrived. Second, the last row is of another kind than the others. The closure of an aneurysm, called *occlusion* in the papers, is judged on an image after months, and it depends on more than the first clot. The clot has to persist, and the vessel wall has to heal over the device. A simulation of 400 seconds of clotting therefore does not simulate closure. The authors of the virtual trial state that simulating outcomes after one year is not feasible, because the long response of the body is not understood well enough [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods].

**To remember.** Characterise a clot by the flow at its site, because the sources read here relate composition, conditions, and pace to it. “Arterial” or “venous” is a reliable label only if the flow is typical of that vessel. Compare the time that a model covers with the time that the question asks about.

## 2. Wall shear rate and residence time

**In short.** The wall shear rate describes how fast the blood moves close to the wall. In a tube it grows with the flow and falls with the third power of the radius. A narrowing that removes three quarters of the area halves the radius and therefore raises the shear rate at the wall eightfold, by the formula for a round tube with a parabolic profile and the same flow rate at both places. The factor compares two places at one moment, and not the throat before and after a clot has grown. In slow flow a second quantity is needed as well, the residence time, which states how long the blood has already been in a region. A slow region in which the blood is constantly exchanged is less likely to clot than one in which it stays.

§1 used the words slow and fast without a number. To order the mechanisms of clotting, a measure is needed that can be computed for any vessel. The mean velocity is not suitable, because platelets and proteins react at the wall, where the velocity is zero, and the same mean velocity acts differently in a wide and in a narrow vessel. The wall shear rate is the usual choice. We first compute it for a straight tube and then for a narrowing, which is the main calculation of this lecture.

### The shear rate in a straight tube

Consider a steady flow through a straight round tube with rigid walls. The volume that passes per time is the flow rate $Q$, and the radius is $R$. The velocity then has the shape of a parabola across the tube, which is called Poiseuille flow, and the slope of this parabola at the wall gives

$$
\dot\gamma = \frac{4Q}{\pi R^3}.
$$

The same parabola relates this value to the mean velocity $U$, which is the flow rate divided by the area, $U = Q/(\pi R^2)$. If $Q$ is replaced accordingly and the diameter $D = 2R$ is used, the formula becomes

$$
\dot\gamma = \frac{8U}{D}, \qquad\text{or}\qquad U = \frac{\dot\gamma D}{8}.
$$

A known wall shear rate and diameter thus give the mean velocity, which is needed below to estimate how long blood takes to pass a place.

The third power in the first formula is explained in two steps. The mean velocity is the flow rate divided by the area, so it falls with $R^2$. The velocity rises from zero to its maximum over a distance $R$, so the slope contains one more factor of $1/R$.

The formula can be tested on the narrowed vessel. In its wide part, $R$ is 30 µm, and the simulation started with a flow rate of 1.3 µL/min, for which the authors report a wall shear rate of 1,000 s⁻¹ [Shankar et al. 2022, Thrombus growth in a stenosis]. The formula gives about 1,020 s⁻¹ .

> **Calculation.** Shear rate at the inlet of the narrowed vessel: Q = 1.3 µL/min = 2.2 × 10^-11 m³/s, R = 30 µm; 4 Q / (π R³) = 1,022 per second; The paper reports 1,000 per second

**The shear rate in the parent artery.** For normal blood pressure, the virtual trial on flow diverters scales the inflow of each of the 82 anatomies so that the wall shear stress at the inlet of the artery is 1.5 Pa on average over the heartbeat, which it regards as the physiological value [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. The inflow at high blood pressure is derived from this one with a model of the regulation of blood flow in the brain [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. With the viscosity of the background section this corresponds to a shear rate of about 430 s⁻¹ . The blood in the artery below the aneurysm is thus moderately fast, whereas the blood in the sac behind the device is to become slow.

> **Calculation.** Shear rate in the parent artery: 1.5 Pa ÷ 0.0035 Pa·s = 429 per second; This assumes the constant viscosity that the virtual trial uses

### The shear rate in a narrowing

A stenosis removes a fraction $s$ of the area of the vessel. A value of $s = 0.75$ means that three quarters of the area are closed. The question is by which factor the wall shear rate increases at the narrowest point, the *throat*.

The calculation has three steps.

1.  *The flow rate is the same at every cross-section.* No blood is lost along the tube, so at any moment the same $Q$ passes through the wide part and through the throat.
2.  *The radius at the throat follows from the area.* The open area is $(1-s)$ times the original one. The area is proportional to the square of the radius, so the radius at the throat is $R\sqrt{1-s}$.
3.  *The formula for the tube is applied at both places.* The flow rate cancels, and the ratio of the shear rates is the inverse ratio of the radii to the third power:

$$
\frac{\dot\gamma_{\text{throat}}}{\dot\gamma_{\text{upstream}}} = \left(\frac{R}{R\sqrt{1-s}}\right)^{3} = (1-s)^{-3/2}.
$$

For $s = 0.75$ the radius is halved, and the factor is $2^3 = 8$. A shear rate of 1,000 s⁻¹ upstream becomes 8,000 s⁻¹ at the throat. The increase is very uneven. The first half of the area to be removed raises the shear rate by a factor of 2.8, and half of the remaining area raises it by the same factor once more. At $s = 0.85$ the factor is already 17.

The narrowed vessel was simulated for four values of $s$, so the estimate can be compared with a full computation of the flow .

> **Calculation.** The four narrowings, from 1,000 per second upstream: s = 0.37: (1 − s)^(−3/2) = 2.00, so 2,000 per second, reported 2,000, difference 0%; s = 0.5: (1 − s)^(−3/2) = 2.83, so 2,828 per second, reported 3,000, difference 6%; s = 0.63: (1 − s)^(−3/2) = 4.44, so 4,443 per second, reported 5,000, difference 11%; s = 0.75: (1 − s)^(−3/2) = 8.00, so 8,000 per second, reported 8,000, difference 0%; s = 0.85: factor 17.2

| Area removed $s$ | Factor $(1-s)^{-3/2}$ | Our estimate at the throat | Reported for the simulation [Shankar et al. 2022, Thrombus growth in a stenosis] |
|:---------------------|---------------:|---------------------------:|---------------------------------------------------------------------------------:|
| 37%                  |            2.0 |                  2,000 s⁻¹ |                                                                  about 2,000 s⁻¹ |
| 50%                  |            2.8 |                  2,830 s⁻¹ |                                                                  about 3,000 s⁻¹ |
| 63%                  |            4.4 |                  4,440 s⁻¹ |                                                                  about 5,000 s⁻¹ |
| 75%                  |            8.0 |                  8,000 s⁻¹ |                                                                  about 8,000 s⁻¹ |

The estimate deviates by at most 11%, although the flow in a short narrowing does not have the parabolic shape that the formula assumes. Part of the deviation is probably due to the rounding of the reported values.

Figure 2 shows the shear rate along the whole vessel. It also marks one value that the simulation needs. In this model, platelets attach more readily where the shear rate exceeds 3,000 s⁻¹ [Shankar et al. 2022, Thrombus growth in a stenosis]. The reason is a protein that the flow unrolls, and §3 explains it. For the present section it is sufficient that the throat lies above this value for the severe narrowings and below it for the mild one.

**Figure 2.** A narrowing raises the wall shear rate at its throat, and the increase is steep when much of the area is removed. Above, the vessel, with the wall coloured by the shear rate. Below, the shear rate along the vessel on a logarithmic axis. The opening state is the narrowed vessel with 75% of the area removed, where 1,000 s⁻¹ upstream become 8,000 s⁻¹ at the throat. The circles are the four values that the paper reports. The dashed line at 3,000 s⁻¹ is the threshold described above. *Try:* reduce the narrowing to 37%, and the throat stays below the threshold. Then lower the shear rate upstream to 100 s⁻¹, a value for a slow vein, and compare. *Simplified:* the formula for a straight tube is applied at every point, with a steady flow and rigid walls. The flow behind the throat is not computed.

One condition of the calculation deserves attention. The factor compares two places at the same moment. It does not say how the shear rate at the throat changes with time while a clot grows. This depends on what drives the flow. If a pump holds the flow rate constant, as in many bench experiments, the shear rate at the throat rises as the opening closes. In the body, blood that meets a resistance can take another way. The simulation of the narrowed vessel therefore held the pressure difference constant and not the flow [Shankar et al. 2022, Thrombus growth in a stenosis], so its flow decreases as the vessel closes. The table above compares the values at the start, for which the difference does not matter.

**To remember.** Estimate the shear rate at a narrowing with $(1-s)^{-3/2}$ before you use a simulation. The estimate shows whether a small error in the measured opening is important, and for a severe narrowing it is. State as well whether the flow or the pressure is held constant, because this decides what happens as a clot grows.

Narrowing, vessel size, and recirculation

A narrowing can also create a region of slow flow behind it, and the size of the vessel decides whether it does. The measure is the Reynolds number $\mathrm{Re} = UD/\nu$. Here $\nu$ is the *kinematic viscosity*, the viscosity divided by the density, for which we use 1,060 kg/m³, the value of a simulation study [Abdehkakha et al. 2021, iPM CFD Method Workflow]. With $U = \dot\gamma D/8$ from above, it becomes

$$
\mathrm{Re} = \frac{\dot\gamma D^2}{8\nu}.
$$

At the same wall shear rate the Reynolds number grows with the square of the diameter. In the narrowed vessel, 60 µm wide, it is about 0.14 upstream and 0.27 at the throat of the 75% narrowing . The flow follows a smooth wall closely at such values, and no large eddy forms behind the throat. This statement is ours. The paper does not describe the shape of the narrowing in its text, and we assume that it is smooth. In an artery 3 mm wide, with the same wall shear rate, the Reynolds number is about 340. There the flow can separate behind a severe narrowing and circulate slowly.

> **Calculation.** Reynolds number: ν = 0.0035 Pa·s ÷ 1,060 kg/m³ = 3.3 × 10^-6 m²/s; 60 µm, 1,000 per second: 0.14; Throat at s = 0.75: four times the velocity and half the diameter, so twice the value, 0.27; 3 mm, 1,000 per second: 341

For this reason a narrowed artery can hold both kinds of clot: a platelet clot at the throat, where the blood is fast, and a fibrin clot behind it, where the blood is slow. A small vessel shows only the first. A model of the throat alone would omit the second.

**To remember.** Compute the Reynolds number as well as the shear rate. The shear rate shows how strongly the flow acts at the throat, and the Reynolds number shows whether slow blood has to be expected behind it.

Table of wall shear rates in the circulation

The values are typical ranges from the table of one review (Tuna et al. 2024 (platelet biorheology review)). They overlap strongly, and a vessel can leave its range where it is narrowed or widened.

| Site                                      |                                                                 Wall shear rate, s⁻¹ |
|:------------------------------------------|-------------------------------------------------------------------------------------:|
| Veins                                     |                   20–2,000 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Smallest veins, behind the capillaries    |                     50–200 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Sites of clots in deep veins              |                      0–200 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Capillaries                               |                  200–2,000 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Large arteries                            |                    300–800 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Arteries of the heart (coronary arteries) |                  300–1,500 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Arterioles                                |                  500–1,600 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Narrowed coronary artery                  |              5,000–100,000 [Tuna et al. 2024 (platelet biorheology review), Table 1] |
| Pumps that support the heart              | 5,000 to more than 100,000 [Tuna et al. 2024 (platelet biorheology review), Table 1] |

### Residence time in slow flow

In slow flow the shear rate alone is not sufficient. Clotting by chemistry takes time, so it matters how long the reacting blood stays together. The residence time at a point is the time that the blood there has already spent in a chosen region. The clock starts when the blood enters the region. The value is therefore a property of the path that the blood has taken, and not of its velocity at the point. In a simulation it is computed like a dissolved substance that is carried by the flow and increases by one second per second.

Shear rate and residence time are related but not equivalent. Slow blood has often been in a region for long, but a slow region can be supplied steadily with new blood, for example behind a leaking device. Conversely, blood in an eddy can move at a moderate speed and still remain in the region for many heartbeats. One simulation of a cavity shaped like an aneurysm shows the consequence. At points that exchange fluid with the artery, the residence time stops growing at a maximum [Guerrero-Hurtado et al. 2023, Flow patterns and residence time], and a calculation without flow severely overestimated the thrombin at such points [Guerrero-Hurtado et al. 2023, Multi-fidelity modeling of the coagulation cascade]. The exchange of blood limits the reaction.

**Two conditions in the sac.** The model of clotting in the virtual trial uses both quantities. After the device is placed, clotting starts where the shear rate, averaged over the heartbeat, is below 25 s⁻¹ and the residence time is above 5 s [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. The authors took both values from earlier studies, which were not read for this lecture.

They can be compared with the flow in the artery. The shear rate there is about 17 times the threshold . For the time, the diameter of the artery is needed, which the trial does not state. We assume 4 mm, the value that a simulation study chose for the same artery. The study adds that measurements in adults typically lie between 3 and 6 mm [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Dataset]. The mean velocity is then about 21 cm/s, and blood passes a neck of 5.5 mm within about 26 ms. This width is our pooled mean of 5.6 and 5.4 mm in two groups of the trial [Sarrami-Foroushani et al. 2021 (FD-PASS), Results]. In the sac it has to stay for 5 s, or about 190 times as long. With the diameters of 3 and 6 mm the factor would be about 150 and 290 .

> **Calculation.** Artery and threshold: 429 per second ÷ 25 per second = 17

> **Calculation.** Time to pass the neck: Mean velocity in a tube: shear rate × diameter ÷ 8 = 429 per second × 4 mm ÷ 8 = 21 cm/s; Neck 5.5 mm (pooled mean of the virtual trial) ÷ 21 cm/s = 26 ms; 5 s ÷ 26 ms = about 190; The diameter of 4 mm is an assumption of another simulation study, which cites 3 to 6 mm for adults; 3 mm: 146 times as long, 6 mm: 292 times

How much a device slows the blood was computed in another study, by Paliwal and colleagues. They collected 84 treated aneurysms of real patients, and published the averages for 64 of them, the part on which they trained a classifier (§6). The shear rates are simulated, and averaged over the heartbeat and over the sac. In the 48 aneurysms that later closed, the shear rate fell from 177 s⁻¹ without the device [Paliwal et al. 2018, Patient Population and Statistical Analysis, ‘Table 2’] to 52 s⁻¹ with it [Paliwal et al. 2018, Patient Population and Statistical Analysis, ‘Table 2’], to less than a third . In the 16 that stayed open it fell only from 305 to 150 s⁻¹. The difference between the groups after treatment may be due to chance (p = 0.08).

> **Calculation.** Shear rate in the sac, before and after treatment: Closed after six months: 177.45 ÷ 52.14 = 3.4; Still open: 304.56 ÷ 150.27 = 2.0; Means over the sac, 48 and 16 aneurysms

Even in the closed group the average remains above 25 s⁻¹. The threshold is applied at each point and not to the average, so by this rule clotting would start in the slowest parts of the sac and not everywhere at once. This last step is our reading, because the two studies treat different aneurysms, and those of Paliwal and colleagues are smaller, about 5 mm on average [Paliwal et al. 2018, Patient Population and Statistical Analysis, ‘Table 2’].

**To remember.** In slow flow, ask for the residence time together with the shear rate, and for the region in which its clock starts. A low shear rate shows that enzymes can stay, and only the residence time shows that they do.

## 3. Three shear regimes

**In short.** In slow flow the enzymes of the cascade stay near the wall and strengthen each other, so chemistry decides whether a clot forms. In ordinary arterial flow they are diluted, and the growth of the clot depends on platelets that are first activated and then hold on to each other. In very fast flow the bond that holds activated platelets is no longer efficient. There a long protein, von Willebrand factor, is unrolled by the flow and catches platelets that have not been activated. The mechanisms replace each other gradually. The borders between the regimes are a convention, and different sources draw them in different places.

A platelet or an enzyme near a wall is subject to two competing processes. The flow removes it, and a bond or a reaction retains it. At a low shear rate, slow processes are sufficient to retain it. As the shear rate rises, only faster ones are. This competition orders the mechanisms along the shear rate, and the following three parts go from slow to fast.

### Slow flow and the chemistry of coagulation

In slow flow the cascade dominates. The reason is the switch described in the background section. Each enzyme that stays near the wall contributes to the production of the next, whereas each enzyme that the flow carries away is lost. In a model of clotting over a small injury, removal by the flow was the strongest inhibitor of the reactions [Fogelson group, Earlier modeling of blood clotting (web page), ¶6]. The slower the flow, the smaller the stimulus that is sufficient.

An experiment has measured this threshold. Okorie and colleagues let human blood flow over spots of collagen that carried different amounts of tissue factor, and measured the fibrin after five minutes. Between about 2 and 25 molecules of tissue factor per square micrometre, the fibrin rose from almost nothing to its maximum [Okorie et al. 2008, Surface TF titration]. The amount for half of the maximum was 3.6 molecules at 100 s⁻¹, 8.4 at 500 s⁻¹, and 10.2 at 1,000 s⁻¹ [Okorie et al. 2008, Abstract]. The threshold thus rises with the flow, as expected, but only 2.8-fold while the shear rate rises tenfold. Two conditions belong to these numbers. The second way to start the cascade, which does not need tissue factor, had been blocked by an inhibitor [Okorie et al. 2008, Materials], and the time was limited to five minutes. For comparison, the paper cites an estimate of about 6 molecules per square micrometre under plaques, the deposits in diseased arteries [Okorie et al. 2008, Introduction]. This lies within the narrow range in which the outcome changes.

The slow regime includes the deep veins and any region in which blood circulates without being exchanged. A model of this regime needs the concentrations of the clotting factors, their reactions, and their transport by the flow. Platelets matter as well, because many of the reactions take place on their surface, but their individual motion matters less.

**The regime of the sac.** The clot model of the virtual trial belongs to this regime. It computes five proteins, from prothrombin, the inactive form of thrombin, to fibrin, together with platelets in three states [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. Von Willebrand factor does not occur in it. For the slow blood in the sac this is a reasonable omission. The same model would be unsuitable for the narrowed vessel.

**To remember.** In slow flow the outcome depends on a threshold. Examine how close the assumed stimulus is to it before you trust a predicted clot or its absence, because near the threshold a small error in the input reverses the result.

### Arterial flow and activated platelets

In faster flow the enzymes are diluted, and the activated platelets decide whether and where a clot grows. Whether platelets or fibrin make up most of the finished clot is described differently (§1). Three steps lead to a stable clot.

**Reaching the wall.** Platelets are not distributed evenly in flowing blood. The red cells, which are larger, more numerous, and easily deformed, move towards the middle of the vessel. They collide with the platelets and push them outwards. This displacement is called margination. It raises the concentration of platelets near the wall [Tuna et al. 2024 (platelet biorheology review), 2. Platelet Margination]. It also takes a considerable distance. In a simulation, full margination in a vessel 40 µm wide required about 20 mm, and this length grew with the third power of the vessel width [Tuna et al. 2024 (platelet biorheology review), 2. Platelet Margination]. The model of the narrowed vessel does not compute the red cells and prescribes an excess of platelets at the inlet instead [Shankar et al. 2022, Materials and methods].

**Activation.** A platelet that touches collagen is activated. It releases ADP and thromboxane, which activate platelets that pass nearby. In the simulated clot of a small channel, these substances formed a layer up to 10 µm thick around the clot [Shankar et al. 2022, Thrombus growth in a microfluidic device]. Only platelets that pass through this layer are recruited in this way.

**Holding.** An activated platelet switches on a receptor called integrin αIIbβ3. Fibrinogen can bind to it with both of its ends, and so it connects two platelets. This bond is strong, but it needs a platelet that has already been activated. According to the review, it is efficient at 50–500 s⁻¹ [Tuna et al. 2024 (platelet biorheology review), 3. Platelet Adhesion].

These steps give the clot an inner structure. Near the damaged wall, platelets are strongly activated and densely packed. Further out they are only weakly activated and more loosely bound. This arrangement is called *core and shell*. It has been observed in mice, and the simulation of the small channel reproduced such a gradient [Shankar et al. 2022, Thrombus growth in a microfluidic device].

A model of this regime needs the state of activation of the platelets and the concentrations of the signals between them. A model that only counts platelets at the wall lacks the feedback by which the clot grows.

**To remember.** For a model of arterial flow, check how it represents three things: the excess of platelets near the wall, their activation, and the signals between them. If one of them is prescribed instead of computed, the model cannot predict how it changes.

### Very fast flow and von Willebrand factor

At several thousand per second a new difficulty arises, because the flow leaves a platelet little time at the wall. One micrometre from a wall with 8,000 s⁻¹, the blood moves at 8 mm/s. A platelet, about one micrometre in size, moves past its own length there in about 0.13 ms. At 200 s⁻¹ the same distance takes 5 ms . A bond that is to stop a platelet has to form while the two partners pass each other.

> **Calculation.** Time to pass one micrometre: Velocity one micrometre from the wall: shear rate × 1 µm; 8,000 per second: 8 mm/s, so 1 µm takes 0.125 ms; 200 per second: 0.2 mm/s, so 1 µm takes 5 ms; Bond of von Willebrand factor, once the partners are close: about 0.01 ms, 12.5 times shorter than the passage at 8,000 per second

The bond between fibrinogen and its receptor becomes inefficient under these conditions. In flow experiments, as noted above, it was efficient up to about 500 s⁻¹. Platelets have a second receptor, called GPIb, that binds to von Willebrand factor. Its bond is supported by shear rates above 6,000 s⁻¹ [Tuna et al. 2024 (platelet biorheology review), 3. Platelet Adhesion], far above the range in which the fibrinogen bond is efficient. The review explains this by speed. The bond with von Willebrand factor forms within about 10 microseconds once the two partners are close [Tuna et al. 2024 (platelet biorheology review), 3.1. Recent Progress on Quantifying Shear-Dependent Binding Kinetics]. This is short even against the 0.13 ms at 8,000 s⁻¹. Fibrinogen binds more slowly. This was measured on receptors that a drug had brought into the binding state [Tuna et al. 2024 (platelet biorheology review), 3.1. Recent Progress on Quantifying Shear-Dependent Binding Kinetics], and as a rate that also depends on the concentration of the partners, so no time of bonding can be stated for it here. The order of the regimes does not depend on such a time, because it rests on the measured ranges of the two bonds.

The bond with von Willebrand factor has a further property that is essential here: it needs no activated platelet, and it can open again [Tuna et al. 2024 (platelet biorheology review), 3. Platelet Adhesion]. It catches a platelet and slows it, so that activation and firmer bonds can follow.

One question remains. Von Willebrand factor is always present in the blood, and yet platelets do not stick to it all the time. The flow decides. Schneider and colleagues observed the protein in a transparent channel. Up to a shear rate of about 5,000 s⁻¹ it remained a compact ball about 2 µm in size, and above this rate it was stretched to about 15 µm [Schneider et al. 2007, Shear-Induced Stretching]. When the flow stopped, it folded again. On a surface of collagen, its adhesion began at the same shear rate [Schneider et al. 2007, Force-Induced VWF Adhesion and Network Formation]. Stretching exposes many binding sites at once, and therefore this protein holds better in fast flow than in slow flow, which is the reverse of what one would expect.

This experiment was made with the purified protein in a salt solution, and here the difference between shear rate and shear stress matters. The protein is stretched by a force. Blood is more viscous than the solution, so the same force arises at a lower shear rate. The authors expect a somewhat lower threshold in the body for this reason, and because platelets that bind to the protein increase the pull on it [Schneider et al. 2007, Force-Induced VWF Adhesion and Network Formation]. In first experiments with platelets they found a reduction by at least a quarter, which they give as below 3,500 s⁻¹ [Schneider et al. 2007, Force-Induced VWF Adhesion and Network Formation]. The value of 5,000 s⁻¹ is therefore a property of the experiment and not of blood.

The narrowed vessel shows the consequence. The model of Shankar and colleagues represents this by a factor. Where the shear rate exceeds 3,000 s⁻¹, platelets attach faster, and above 8,000 s⁻¹ they attach 20 times as fast [Shankar et al. 2022, Materials and methods]. The protein itself does not occur in the model. The factor stands for its effect and was chosen by the authors, and it is not a measured rate of attachment. The four narrowings of §2 then gave three different outcomes:

- At 37%, with about 2,000 s⁻¹ at the throat, almost no platelets collected [Shankar et al. 2022, Thrombus growth in a stenosis].
- At 50%, with about 3,000 s⁻¹, the clot formed with a delay [Shankar et al. 2022, Thrombus growth in a stenosis]. The first platelets narrowed the opening further, and this raised the shear rate.
- At 63% and 75%, with 5,000 and 8,000 s⁻¹, the vessel closed within about three minutes [Shankar et al. 2022, Thrombus growth in a stenosis].

Within this model, a moderate difference in the opening decides between no clot and a closed vessel. The steep factor of §2 and the threshold act together. The authors regard the result as consistent with experiments of another group, in which complete closure was observed when the initial wall shear rate was above 4,000 s⁻¹ [Shankar et al. 2022, Thrombus growth in a stenosis]. That experiment was not read for this lecture, and the passage does not state its setup or its number of cases.

At even higher shear rates the first step can be omitted. Above about 10,000 s⁻¹, platelets can form clusters without being activated, held only by von Willebrand factor [Tuna et al. 2024 (platelet biorheology review), 5. Platelet Aggregation]. Such values occur in severe narrowings and in blood pumps. In addition, a strong pull can activate platelets mechanically. Models of devices add up the stress along the path of each platelet for this reason, and Lecture 9 treats them.

**To remember.** For fast flow, check whether a model contains von Willebrand factor or a rule that stands for it. Ask as well from which liquid and which experiment its threshold was taken, because a shear rate measured in a thin solution is too high for blood.

The attachment rule of the narrowed vessel

The model multiplies the rate at which platelets attach by a factor $E$ (Equation 9 of the paper) that depends on the local shear rate $\dot\gamma$ around the platelet, given here in s⁻¹:

$$
E(\dot\gamma) = \begin{cases} 1 & \dot\gamma \le 3000, \\[2pt] 1 + 19\,\dfrac{\dot\gamma - 3000}{5000} & 3000 < \dot\gamma \le 8000, \\[6pt] 20 & \dot\gamma > 8000. \end{cases}
$$

At the start of the four simulations the factor at the throat is 1, 1, 8.6, and 20 . The authors justify the largest value by the number of binding sites that the stretched protein exposes [Shankar et al. 2022, Materials and methods]. In a comparison without the factor, far fewer platelets attached, and the flow tore them off [Shankar et al. 2022, Thrombus growth in a stenosis].

> **Calculation.** Attachment factor at the throat: 2,000 and 3,000 per second: 1; 5,000 per second: 1 + 19 × 2,000 ÷ 5,000 = 8.6; 8,000 per second: 1 + 19 × 5,000 ÷ 5,000 = 20

The shape of the factor, a straight line between two corners, is a choice of the authors.

**To remember.** A factor that stands for a mechanism is a parameter and not a measurement of that mechanism. Outside the range for which it was chosen, it carries no information.

### The borders between the regimes

Figure 3 places the measured ranges on one axis. The order is the same in all sources that were read: first chemistry, then activated platelets, then von Willebrand factor. The borders are not the same. The review does not separate chemistry from activated platelets. It divides the aggregation of platelets at 1,000 and 10,000 s⁻¹ [Tuna et al. 2024 (platelet biorheology review), 5. Platelet Aggregation]. Between 100 and 1,000 s⁻¹ this aggregation needs activated platelets [Tuna et al. 2024 (platelet biorheology review), 5. Platelet Aggregation], above 10,000 s⁻¹ von Willebrand factor alone can hold platelets together, and the review describes the range between them as a mixture, in which loose clusters are first held by von Willebrand factor and then made firm by activated platelets. A recent map of the subject begins its arterial regime at 200 s⁻¹ [Mapping Computational Thrombosis Modelling to Shear Regimes:, 1.2. Regime 2 (200–1000 s\<sup\>−1\</sup\>)] and counts four regimes instead of three. The two bonds, by contrast, overlap between 500 and 6,000 s⁻¹ [Tuna et al. 2024 (platelet biorheology review), 3. Platelet Adhesion]. The model of the narrowed vessel changes its rule at 3,000 s⁻¹, and the protein unrolls at 5,000 s⁻¹ in a salt solution.

These numbers do not contradict each other, because each belongs to another observation: the efficiency of a bond, the course of an aggregation, the shape of a molecule, or a parameter of a model. The regimes are a convention for sorting them. At 1,000 s⁻¹ nothing changes abruptly. A model that switches a mechanism on at exactly this value makes a decision that the measurements do not support, and its result close to the border has to be examined with particular care.

**Figure 3.** The mechanisms take over from each other in a fixed order as the shear rate rises, but over ranges that overlap widely. The rows show the bonds, the ways in which platelets gather, the amount of tissue factor that starts the cascade, and the rates at which von Willebrand factor unrolls. The vertical line is at 430 s⁻¹, the artery of the running example. The marks at the top show the cases of this lecture. Among the bonds and the ways in which platelets gather, the colours of the bars only mark the order from low to high shear rate, and the rows on von Willebrand factor share the colour of the highest. No common borders are drawn, because the sources place them differently. *Try:* move the line from 25 s⁻¹, the threshold in the sac, to 8,000 s⁻¹, the throat of the narrowed vessel, and read which rows contain it. *Simplified:* the ranges come from different experiments and are drawn with sharp ends, although the changes are gradual. The rows on von Willebrand factor were measured outside the body.

**To remember.** Read a border between regimes as a statement about which mechanism to include, and not as a physical threshold. If the shear rate of your case lies within a factor of a few of a border, include the mechanisms of both sides.

## 4. Five layers of a model

**In short.** Models of clotting are divided into five layers: the chemistry, the cells, the clot as a material, the flow in the vessel, and the patient. One model for everything is not possible, because the time steps of the smallest processes and the duration of a treatment differ by about eighteen orders of magnitude. The layers are therefore computed separately and joined. A lower layer can be condensed into a simple rule, one layer can prescribe the conditions of another, or two layers can run together and exchange their results. Every summary loses something, and it is useful to know what.

The regimes of §3 state which mechanisms a model has to contain. They do not state how to compute them. A bond between two molecules, the flow in an artery, and the closure of an aneurysm after half a year are described by different equations, and different data are available for each. This section divides the work into layers, follows the aneurysm through all of them, and examines how layers are connected.

### The layers and their scales

| Layer             | What it computes                                                      | Typical form of the model                             |
|:------------------|:----------------------------------------------------------------------|:------------------------------------------------------|
| 1\. Chemistry     | concentrations of clotting factors, thrombin, and fibrin              | systems of ordinary or partial differential equations |
| 2\. Cells         | motion, activation, and bonds of platelets and red cells              | particles, or rules on a grid                         |
| 3\. Clot material | firmness, permeability, contraction, and breaking of the clot         | laws that relate stress and deformation, porous media |
| 4\. Vessel flow   | velocity, wall shear rate, and residence time in a vessel or a device | flow equations on a mesh                              |
| 5\. Patient       | closure of an aneurysm, stroke, bleeding, or failure of a device      | statistical models, scores, and simulated trials      |

The *permeability* of a clot states how easily blood seeps through it. The division into five is the scheme of this series, and other authors divide the subject differently. The order goes from small to large and at the same time from fast to slow, as Figure 4 shows.

**Figure 4.** The five layers cover different ranges of length and time, and no layer covers all of them. Both axes are logarithmic. For the cells, the filled box ends at 50 microseconds, the time over which the most detailed simulation of §5 was compared with its reference. The dashed box continues to ten minutes, the time in which a clot grows. *Try:* select the layers one after another and compare their times. *Simplified:* the boxes are drawn around the examples of this lecture. They are not measured limits, and other models extend beyond them.

The range of the times excludes a single model. The finest time step in a detailed simulation of platelets is 52 picoseconds [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 4.1. Implementation]. A clot that closes a vessel within three minutes would need more than three trillion such steps. Five years, the longest follow-up in §1, contain about three billion billion steps, a number with 18 zeros . A faster computer does not remove a gap of this size. The scales have to be separated, so that each process is computed with the step that it needs.

> **Calculation.** Number of time steps of 52 picoseconds: Three minutes: 180 s ÷ 52 ps = 3.5 × 10^12; Five years: 1.6 × 10^8 s ÷ 52 ps = 3.0 × 10^18

**To remember.** Before you combine two processes in one model, compare their time scales. If they differ by many orders of magnitude, the fast one has to be replaced by its average effect, and the question is how this average was obtained.

### One case in all five layers

The virtual trial on flow diverters is suitable as an example, because one study touches every layer. It used the shapes of 82 aneurysms of real patients, each with normal and with high blood pressure, which makes 164 virtual patients [Sarrami-Foroushani et al. 2021 (FD-PASS), Results]. Clotting was simulated in four of them.

**Layer 4, flow.** The flow equations are solved on a mesh of the artery, the sac, and the wires of the device. The mesh cells are at most 0.2 mm wide in general and 0.01 mm at the wires [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. The result is the velocity, and from it follow the shear rate and the residence time.

**Layer 1, chemistry.** Where the two thresholds of §2 are met, the reactions of five proteins start. Prothrombin becomes thrombin, and thrombin converts fibrinogen into fibrin.

**Layer 2, cells.** No platelet is computed individually. Platelets appear as three concentrations, namely resting, activated, and bound to fibrin. Rules state how one becomes the other.

**Layer 3, material.** The clot is classified as red or white by its share of platelets [Sarrami-Foroushani et al. 2021 (FD-PASS), Discussion]. Its deformation is not computed. A model of another group shows what the layer can contain. It takes platelet clusters from a particle simulation and computes how the clot deforms and sheds pieces in an idealised aneurysm [Zheng et al. 2020 (phase-field thrombus model), Introduction]. That aneurysm represents one of the aorta, the main artery of the body, and not of the brain.

**Layer 5, patient.** For all 164 virtual patients, closure is not computed but inferred by a rule. An aneurysm counts as closed if the device reduces the mean velocity in the sac by more than 35%. The rule comes from a study of 12 patients [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods].

Two points are visible in this example. First, the layers are treated with very different effort. The flow is resolved down to the single wire, whereas platelets are three numbers per mesh cell, and the outcome of the patient is one threshold. This is not careless. The effort is placed where the device acts and where the equations are known. Second, the final statement about closure is only as reliable as the weakest connection, here a rule from 12 patients. A finer mesh would not improve it.

**To remember.** List for a model of several layers which of them are computed in detail, which are reduced to a rule, and which are absent. The conclusion can be no more reliable than the rule that connects the last computed quantity with the question.

### Three ways of joining layers

Layers can be joined in three ways. The names are ours.

**Summary.** The behaviour of a lower layer is condensed into a simple rule for the layer above. The attachment factor of §3 is a summary: it replaces the molecule by a function of the shear rate. The rule of 35%, from 12 patients, is another. A summary is inexpensive, and a trained network can also serve as one. Its weakness is that the conditions under which it was obtained are easily forgotten.

**Imposed condition.** One layer computes a quantity, and the other receives it as a given input. In the virtual trial, the flow entering the artery is prescribed, and it comes from measurements in 17 healthy young adults, scaled to each vessel [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. The influence goes in one direction only, and this is justified if the receiving layer has little effect on the other.

**Exchange.** Two layers run together, and each uses the current result of the other. This is necessary when the clot changes the flow in which it grows. In the narrowed vessel, the flow is computed anew over the growing clot, and the motion and activation of the platelets depend on this flow [Shankar et al. 2022, Abstract]. An early model of this kind treats the clot as a porous body that becomes denser as platelets arrive [Fogelson group, Earlier modeling of blood clotting (web page), ¶20]. Exchange represents the process most faithfully and costs most, because the slow layer has to follow the steps of the fast one unless the two are separated carefully. Lecture 7 treats this problem.

The three ways differ in what they neglect. A summary neglects the conditions under which it was not tested. An imposed condition neglects the effect in the other direction. An exchange neglects nothing in principle, but in practice it forces both layers to be simplified until the computation is affordable.

**To remember.** Choose exchange if the clot changes the flow that builds it within the time of the simulation. Otherwise an imposed condition or a summary is sufficient, provided that its range of validity is stated.

## 5. The main difficulty of each layer

**In short.** Each layer has one difficulty that dominates. In the chemistry, fast reactions and thin layers force small time steps and fine meshes. For detailed particle models of cells, the time step is trillions of times shorter than the growth of a clot. For the clot as a material, the laws themselves are not known well enough. For the flow, the shape of the vessel has to be meshed and its inflow is rarely measured. For the patient, there are few outcomes and no governing equation. Machine learning can contribute in each case, but by different means.

A method can only be judged if it is clear which difficulty it is meant to remove. A fast approximation does not help where the equations are unknown, and a flexible model does not help where only a few outcomes exist. The following parts name the dominant difficulty of each layer, explain its origin, and refer to the lecture that treats it.

### Chemistry: fast reactions and thin layers

If the blood in a small volume were perfectly mixed, the cascade would be a system of ordinary differential equations, one for each substance. A widely used model of this kind, by Hockin, Mann, and colleagues, has 34 equations and 42 rate constants, according to a study that uses it as its reference [Link, Janiga and Thévenin 2025 (minimal coagulation model), 2.1. Detailed Coagulation Model by Hockin]. Such a system is small for a computer. Two properties make it difficult nevertheless.

**Stiffness.** Some reactions are very fast and others slow. A system with widely separated time scales is called stiff. A simple explicit method, which computes the next state directly from the present one, has to follow the fastest reaction even when this reaction has long reached its balance. For a decay with rate $k$, the explicit Euler method is stable only for time steps below $2/k$. Suppose, as a constructed example, that two reactions have rates of 1,000 and 0.01 per second. The step then has to stay below 2 ms, and ten minutes of clotting require at least 300,000 steps, although the slow reaction alone could be followed with steps of many seconds . Implicit methods avoid the limit, but they solve a system of equations in each step. Figure 5 shows both.

> **Calculation.** Steps of the explicit Euler method: Largest stable step: 2 ÷ 1,000 per second = 2 ms; Ten minutes: 600 s ÷ 0.002 s = 300,000 steps; Time scale of the slow reaction: 1 ÷ 0.01 per second = 100 s

**Figure 5.** A fast reaction limits the time step long after it has finished. The substance B is formed quickly (50 per second) and removed slowly (0.5 per second). The grey line is the exact course. With a time step of 0.042 s, slightly above the limit of 0.04 s, the explicit method oscillates with growing amplitude, whereas the implicit method follows the course. *Try:* choose a step below 0.04 s, and then one of 0.5 s, at which the implicit method remains stable but becomes less accurate. *Simplified:* two linear reactions with constructed rates.

**Thin layers.** In flowing blood each substance is also carried by the flow and spreads by diffusion, so the ordinary equations become partial ones. Proteins diffuse very slowly. The Péclet number compares the two kinds of transport: $\mathrm{Pe} = UL/D$, with a velocity $U$, a length $L$, and the diffusion coefficient $D$. For an artery of medium size it is about ten million [Guerrero-Hurtado et al. 2023, Introduction] . Substances produced at the wall therefore remain in a very thin layer. In our estimate it is about 23 µm thick after one centimetre of wall, in a vessel one centimetre wide. The mesh has to resolve this layer, and it has to be much finer than the one for the flow. Many studies avoid the cost with a compromise: they raise the diffusion coefficient far above its real value [Guerrero-Hurtado et al. 2023, Introduction], so that the layers become thicker than in reality.

> **Calculation.** Péclet number and thickness of the layer: Pe = 10 cm/s × 1 cm ÷ 10^−6 cm²/s = 10^7; Shear rate in a tube: 8 × 10 cm/s ÷ 1 cm = 80 per second; Thickness after a length x of wall: (D x ÷ shear rate)^(1/3), with x = 1 cm: 23 µm; This is the standard scaling for a layer in a shear flow, and it gives the order of magnitude

Behind these two stands a third problem, which better computing does not solve. The minimal model of the cascade by Wagenvoord and colleagues keeps only its main steps: the start, the growth, and the inhibition [Link, Janiga and Thévenin 2025 (minimal coagulation model), 2.2. Reduced Wagenvoord Model]. For this model, the values of the rate constants proposed in the literature vary considerably and are uncertain [Link, Janiga and Thévenin 2025 (minimal coagulation model), 2.3. Optimization]. Such a model only approximates the real processes, so its constants cannot be measured directly [Link, Janiga and Thévenin 2025 (minimal coagulation model), 2.3. Optimization]. The study therefore fits them so that the minimal model agrees as closely as possible with the detailed model of Hockin and colleagues above [Link, Janiga and Thévenin 2025 (minimal coagulation model), 2.3. Optimization]. The threshold amplifies this uncertainty. In a sensitivity analysis of one model, the parameters of the model were varied between 50% and 150% of their normal values. One at a time, this always left substantial production of thrombin within 20 minutes. In combination, some groups of such changes left little or none within 20 minutes [Fogelson group, Earlier modeling of blood clotting (web page), ¶17].

The later lectures address these points separately. Lecture 6 shows how the cost of the transport can be reduced. For $N$ substances the full model solves $N$ transport equations, each in every mesh cell and at every time step. A reduced model of another kind, by Guerrero-Hurtado and colleagues, simplifies the transport and not the reactions. It starts from the residence time of §2. Without diffusion, two portions of blood with the same residence time have undergone the same reactions, so the concentrations are functions of this one quantity. The reactions then remain as $N$ ordinary differential equations, and only $p$ transport equations are left, for the statistical moments of the residence time [Guerrero-Hurtado et al. 2023, Abstract]. The first moment is the mean residence time at a point. The second is the mean of its square, and it accounts approximately for the mixing by diffusion. No reaction disappears. The model is cheaper because the ordinary equations are solved once along the residence time and not in every cell, so that on a large mesh the cost hardly depends on the number of substances [Guerrero-Hurtado et al. 2023, Computational cost estimates]. In the test case of the paper, $N$ is 9 and $p$ is 1 or 2. Lecture 4 asks which rates can be inferred from measurements at all.

**To remember.** Ask of a simulation of the cascade in flowing blood which diffusion coefficient it used, and whether its parameters were varied together. A mesh fine enough for the flow is not automatically fine enough for the chemistry.

### Cells: short time steps and long processes

A detailed model represents each platelet and the plasma around it by many particles that push and pull at each other. The largest such simulation that was read for this lecture represents 250 platelets. It contains 102 million particles, and 70 of the platelets flow, whereas 180 have already aggregated [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), Abstract]. For comparison, billions of platelets can be captured in a severe narrowing within ten minutes [Tuna et al. 2024 (platelet biorheology review), 5. Platelet Aggregation].

The number of particles is not the main obstacle, because it can be distributed over many processors. Time cannot be distributed in the same way, since each step needs the result of the one before. The steps last picoseconds, because the stiff connections between neighbouring particles oscillate quickly. With ordinary time stepping, on 32 or 64 nodes of a supercomputer [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 4.2. Performance Analysis], the simulation advanced by less than 0.03 microseconds per day of computing [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 4.2. Performance Analysis], whereas a clot grows for minutes. A learned choice of the time step accelerated it considerably, and its results were compared with those of ordinary time stepping over 50 microseconds of simulated time [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 4.2. Performance Analysis]. Lecture 2 examines this result together with networks that replace the simulation of a platelet.

Rules are the alternative. In the narrowed vessel, platelets are points that attach and detach at rates that depend on their activation and on the local shear rate [Shankar et al. 2022, Materials and methods]. Such a model covers minutes, and it loses the shape of the platelets, the red cells, and the individual bonds. It also moves the difficulty: the rates have to be known.

**To remember.** For a cell model, compare the time that was simulated with the time in which a clot grows. If they differ by orders of magnitude, the model can support a rule for the attachment of platelets, but not a statement about the clot.

### Clot material: unknown laws

Once a clot has formed, its mechanical behaviour decides what happens next. A firm clot can seal a sac permanently, whereas a soft one can deform or lose pieces. Three properties are needed: how the clot deforms under a force, how easily blood seeps through it, and at which load it breaks.

For the flow of blood, the governing equations are known and expensive. For a clot, the laws themselves are uncertain. A clot is both elastic and viscous, so it springs back only in part and with a delay. It is porous, its properties differ between core and shell, and they change as platelets pull the fibrin together. A study that simulated the deformation of clots states that a law for the combination of porous and viscoelastic behaviour at different fibrin contents is lacking [Zheng et al. 2020 (phase-field thrombus model), Introduction]. It used data from fibrin gels to set its parameters, because data on clots rich in platelets were lacking [Zheng et al. 2020 (phase-field thrombus model), Discussion]. The time scales add to the problem. Some laws were made for clots that are years old, others for a developing clot with a time scale of hours [van Kempen et al. 2016, Introduction].

A faster solver does not help here, because it would solve the wrong equation faster. What is needed is measurements, and methods that find a law from few of them without violating mechanics. Lecture 5 treats learned laws of this kind.

**To remember.** In a model of the clot as a material, look for the sample on which the law was measured: which species, which composition, and which age. A law for a young fibrin gel says little about a clot of platelets or about one that is several months old.

### Vessel flow: shape, mesh, and inflow

For the flow, the equations are known and well tested. The Navier–Stokes equations express the conservation of mass and momentum, and computational fluid dynamics (CFD) solves them on a mesh. The cost comes from three requirements that act together. The mesh has to resolve the smallest structure that matters, the simulation has to cover several heartbeats, and the whole procedure has to be repeated for each vessel.

**The mesh of the device.** The wires of the simulated flow diverter are 30 µm thick [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods], and the sacs are 9.0 mm in size, our pooled mean of 8.9 and 9.1 mm in two groups of the trial [Sarrami-Foroushani et al. 2021 (FD-PASS), Results]. A uniform mesh of cubes with an edge of 0.01 mm, as used at the wires, would need about 380 million cells for a round sac of this size alone. With an edge of 0.2 mm, about 48,000 are sufficient . This is the reason for refining the mesh only at the wires. Even so, the device multiplies the cost, and Lecture 9 describes a model that replaces the wires by a thin porous layer.

> **Calculation.** Cells for a round sac of 9.0 mm: Volume: π/6 × 9.0³ = 382 mm³; Cubes of 0.01 mm: 382 ÷ 0.000001 = 382 million; Cubes of 0.2 mm: 382 ÷ 0.008 = 47,713

For one vessel, such a computation is feasible. It becomes a bottleneck when many are needed: for hundreds of patients, for many positions of a device, or within the time of an intervention. Networks that predict the flow directly from the shape are intended for this case. In one study, a network was trained and tested on flow simulations in 105 aneurysm shapes [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Dataset], each an idealised artery with the bulge of a patient’s aneurysm [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Dataset], and 10 of them were kept for testing against the solver [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Training]. The trained network computed 80 time steps for an aneurysm in under a minute, whereas the solver needed about an hour [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Discussion], after about 70 hours of preparation, including the training [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Discussion]. The network was trained on GPUs of the type NVIDIA L4 [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Training]. The paper does not say on which machine the solver ran, nor on which the trained network produced the 80 time steps, so the two times cannot be compared as a speed-up on equal hardware. Its accuracy on real shapes is the subject of Lecture 3, and Lecture 2 explains when such an investment is worthwhile.

A second limitation is independent of computing time. The flow in the vessel is determined by what enters it, and this is often not measured. The study of treated aneurysms in §6 assumed the course of the inflow, because measurements of the patients were not available [Paliwal et al. 2018, Limitations]. A precise solution with an assumed inflow is precise for a flow that the patient may not have. Lecture 4 treats methods that infer missing quantities from sparse measurements, and Lecture 6 carries an uncertain inflow through a model.

**To remember.** Separate two errors in every flow simulation of a patient: the error of the solver and the error of its inputs. A finer mesh or a better network reduces only the first.

### Patient: few outcomes and no governing equation

The uppermost layer asks what happens to the patient: whether the aneurysm closes, whether a stroke or a bleeding occurs, whether a device fails. No conservation law answers this. The outcome depends on the clot, on the healing of the wall, on drugs, on other diseases, and on what is counted as an outcome. The model therefore has to be learned from observed patients, and their number is small.

**The outcome of treated aneurysms.** Paliwal and colleagues collected 84 aneurysms that had been treated with a flow diverter. After six months, 63 of them were closed and 21 were not [Paliwal et al. 2018, Methods]. For machine learning this is a very small data set, and the smaller class with its 21 cases limits what can be learned. The authors describe two patients in whom the device had been placed successfully. In one the aneurysm was closed after six months, in the other it was not [Paliwal et al. 2018, Discussion], and they note that the healing after this treatment is poorly understood [Paliwal et al. 2018, Discussion].

Clinicians commonly estimate risks with scores [de Vecchi et al. 2026, Introduction], which rest on characteristics such as age, on other diseases, or on signs and symptoms [de Vecchi et al. 2026, Introduction]. They are usually determined once, although the risk changes over the years, and their predictive value is modest [de Vecchi et al. 2026, Introduction]. Simulated quantities such as the residence time could add information that the scores lack. Whether they do has to be shown with outcomes of patients, and this evidence is still sparse. Lecture 8 examines it for the risk of a patient, Lecture 9 for devices, and Lecture 10 for the dose of a drug.

**To remember.** For the patient layer, count the events in the smaller class and not the patients or the images. This number limits how complex a model can be, and no lower layer can compensate for it.

### Overview of the difficulties

The table summarises this section and shows where the series continues. “What learning can contribute” names the purpose of the methods and does not claim that they succeed.

| Layer             | Main difficulty                                     | What learning can contribute                    | Lecture  |
|:------------------|:----------------------------------------------------|:------------------------------------------------|:---------|
| 1\. Chemistry     | fast reactions, thin layers, uncertain rates        | reduced models, inference of rates              | 4, 6     |
| 2\. Cells         | time steps of picoseconds against minutes of growth | fast approximations, choice of the time step    | 2        |
| 3\. Clot material | unknown laws, few measurements                      | laws learned within the limits of mechanics     | 5        |
| 4\. Vessel flow   | cost for each new shape, unknown inflow             | networks for shapes, inference from sparse data | 2, 3, 4  |
| 5\. Patient       | few outcomes, no governing equation                 | statistical prediction with simulated inputs    | 8, 9, 10 |

The connections between the layers are a difficulty of their own, which Lecture 7 treats. Lecture 11 asks how much evidence a model needs before it may influence a decision.

**To remember.** Match the method to the difficulty. Learning can replace a known but expensive computation, or it can estimate an unknown law or input. In the first case its error can be checked against the solver, whereas in the second only new measurements can reveal it.

## 6. Two kinds of evidence

**In short.** The word “validated” has several meanings. Models of the lower layers are compared with a more exact solver or with an experiment on the bench. The patient layer can only be tested on outcomes of patients. A small error against a solver does not show that the prediction is right for a patient, and a correct prediction of outcomes does not show that the mechanism is represented correctly. A model should be tested on the layer on which its answer will be used.

§5 has shown that the layers differ in their difficulties. They differ equally in the way in which a result can be tested, and readers from machine learning should pay particular attention to this point. In a paper on thrombosis, the reference against which an accuracy is measured may be a simulation, a channel on a laboratory bench, or a group of patients. An error of 2% means something different in each case. We examine one comparison of each kind.

### Comparison with a solver and with an experiment

**Comparison with a solver.** A reduced or learned model is often tested against the more expensive simulation that it is to replace. The reduced model of §5, which computes the chemistry along the residence time, is an example. It was tested in a cavity shaped like an aneurysm, computed in two dimensions, against the full model with nine transport equations. According to the summary of the paper, the thrombin after 20 heartbeats deviated by under 20% in the version with one transport equation, and by under 2% in the version with two [Guerrero-Hurtado et al. 2023, Abstract]. The results section is less favourable for single points. At three sampled points, the peak of thrombin was underestimated by 4.8%, 21.5%, and 15% with one equation, and by 2.7%, 1%, and 4.1% with two [Guerrero-Hurtado et al. 2023, Multi-fidelity modeling of the coagulation cascade]. The rounded values of the summary are therefore no upper limits for every point. This shows that the reduction loses little. It does not show that the full simulation is right, because errors in the reaction rates or in the inflow are contained in both.

**Comparison with an experiment.** The model of the narrowed vessel was tested on the bench before it was used for the narrowing. Human blood flowed through channels 250 µm wide and 60 µm high, over a patch of collagen, at a constant wall shear rate of 200 s⁻¹ [Shankar et al. 2022, Thrombus growth in a microfluidic device]. The patch either carried tissue factor or did not. The simulation represented the same channel. The table lists what was compared.

| Quantity                                           | Experiment                                                                                    | Simulation                    |
|:---------------------------------------------------|:----------------------------------------------------------------------------------------------|:------------------------------|
| Height of the clot after 400 s, with tissue factor | about 40 µm [Shankar et al. 2022, Thrombus growth in a microfluidic device]                   | about 40 µm                   |
| Height after 400 s, without tissue factor          | about 20 µm [Shankar et al. 2022, Thrombus growth in a microfluidic device]                   | about 20 µm                   |
| Growth at the front edge of the patch              | clot extends beyond the patch [Shankar et al. 2022, Thrombus growth in a microfluidic device] | clot extends beyond the patch |
| Growth at the rear edge of the patch               | clot extends beyond the patch [Shankar et al. 2022, Thrombus growth in a microfluidic device] | clot ends abruptly            |

The agreement in height is evidence for the model, and the doubling through tissue factor is the more informative part, because two conditions were reproduced and not only one. The last row shows a disagreement, for which the authors discuss two possible reasons, namely that the flow in the experiment moves platelets together towards the rear end, and that the attachment there is sensitive to details of the flow and to the red cells.

The scope of this test is equally important. It took place at 200 s⁻¹, in the regime of activated platelets, and at a constant flow. The narrowed vessel reaches 8,000 s⁻¹ and was simulated at a constant pressure difference. The authors call this condition “fundamentally different from our experimental microfluidics condition used for validation” [Shankar et al. 2022, Thrombus growth in a stenosis], and they report that experimental data for round vessels were not available, since such channels are very difficult to produce [Shankar et al. 2022, Discussion]. In the terms of §3, the model was tested in one regime and used in another. The attachment by von Willebrand factor, which decides the outcome in the narrowed vessel, was active only in the second. The result in the narrowing is a plausible prediction, supported by the experiments of another group that §3 mentions. It is not covered by the test on the bench. Finally, the simulations and the experiments of this comparison come from the same group.

**To remember.** When a paper says “validated”, write down three things: the reference (solver, bench, or patients), the shear rates of the test, and the shear rates of the use. If the use lies in another regime than the test, the validation does not cover it.

### Comparison with outcomes of patients

For the patient layer, the reference is what happened. Two studies on the running example show how it is used.

**A prediction for single patients.** Paliwal and colleagues divided the 84 aneurysms, which came from 80 patients [Paliwal et al. 2018, Methods], at random into 64 for training and 20 for testing. The split was made by aneurysm, so in our reading two aneurysms of one patient may have fallen on both sides. The inputs of their classifiers were the simulated flow, the shape, and properties of the device. Of the 20 test cases, 15 had closed. The best network was wrong in two of the 20 cases [Paliwal et al. 2018, Model Accuracy on the Testing Cohort, ‘Table 3’], an accuracy of 90%. A rule that always answers “closed” reaches 75% on the same test set . The difference is three aneurysms. The patients came from a single centre, and the test set was split off from the same collection, so there was no external validation (see Lecture 9 §2).

> **Calculation.** A simple rule for comparison: Network: 18 of 20 correct = 90%; Always “closed”: 15 of 20 correct = 75%

**A prediction for a group.** The virtual trial did not predict single patients. With its rule of 35%, which comes from 12 patients, it obtained a closure rate of 82.9% for normal and 67.1% for high blood pressure [Sarrami-Foroushani et al. 2021 (FD-PASS), Results]. Three trials with 109, 207, and 141 aneurysms of real patients, by the table of the paper, had found 73.6–86.8% after six months to one year [Sarrami-Foroushani et al. 2021 (FD-PASS), Results] (§1). For the first trial the methods of the same paper give one aneurysm fewer: 108 patients with 108 aneurysms [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. The rate for normal pressure lies within this range, and the rate for high pressure lies below it. The authors compare their rates with those of the trials within six to twelve months of the intervention [Sarrami-Foroushani et al. 2021 (FD-PASS), Results], the window in which all three trials reported a rate, which leaves out the five-year result of one trial, and regard the result as a replication. It supports the average of the model, whereas it does not show that the right aneurysms were predicted to close (see Lecture 9 §2).

The two kinds of evidence complement each other, and neither replaces the other. The lower layers can be tested precisely, but on questions that no patient asks. The upper layer is tested on the right question, but with few cases, many influences, and an outcome that appears after months. A small error in the lower layers is therefore not transferred to the upper one. The connection between them, such as a threshold for the residence time or for the reduction of the velocity, needs its own evidence. For the rule of 35% this evidence consists of 12 patients. Lecture 8 discusses a similar case (see Lecture 8 §2) and draws the side pocket in its background section: a threshold of about 2 s for the mean residence time in a side pocket of the left atrium of the heart [García-Villalba et al. 2021, Blood Transit and LAA Thrombogenesis], which comes from a study of six patients [García-Villalba et al. 2021, Abstract].

**To remember.** Do not compare an error against a solver with an accuracy on patients. For a statement about patients, ask for the number of outcomes, a simple rule for comparison, and a test on patients from another centre.

### The layer on which a question is answered

The first decision in a project is on which layer a question should be answered. It follows from the question and not from the preferred method. The guiding rule is to choose the lowest-cost layer that contains the quantity asked for, and to add a lower layer only if its result would change the answer. The table applies this rule to four constructed questions.

| Question                                                          | Layer                                             | Reason                                                                                                                                   |
|:------------------------------------------------------------------|:--------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| Does a denser mesh of the device slow the blood in this sac more? | flow                                              | The question concerns velocity and residence time, for which the equations are known. Chemistry would add uncertainty and no information |
| Is the clot in the sac more likely to be red or white?            | chemistry and cells, with the flow as a condition | The composition depends on fibrin and platelets, which the flow alone does not contain                                                   |
| Will a clot in this narrowing break off?                          | clot material, in exchange with the flow          | The load comes from the flow, and the strength from the material. The clot changes the flow                                              |
| Will this patient’s aneurysm be closed in six months?             | patient                                           | Only outcomes can answer it. Simulated flow can be an input, and its benefit has to be shown                                             |

In the last row, a detailed simulation of the clot appears attractive because it is closer to the mechanism. It would, however, cover seconds or minutes and end where the question begins. If the mechanism is to contribute, then as an input to a model that is tested on outcomes.

**To remember.** Write down the quantity that would settle your question, and choose the layer that contains it. Evidence from another layer can support the answer, but it cannot replace a test on this quantity.

## 7. Summary

**In short.** The flow at the site of a clot helps determine which mechanisms dominate, and the sources read here describe its composition and pace as tendencies that follow the flow. The flow therefore indicates which mechanism a model has to contain. The wall shear rate measures this flow, and in slow blood the residence time is needed as well. The computation is divided into five layers, each with its own difficulty. Their results are tested against solvers, against experiments, or against outcomes, and these tests do not replace each other.

- **Clots.** Clots of slow flow are described as mostly fibrin with trapped red cells, and in one model of veins the production of thrombin accelerated only after hours. Clots of fast flow are described as mostly platelets, and in one simulation such a clot closed a narrowed small vessel within about three minutes. The composition is a tendency that three modelling groups report, without shares for a given shear rate. The flow at the site matters, and not whether the vessel is a vein or an artery.
- **Shear rate.** A narrowing that removes the fraction $s$ of the area raises the wall shear rate by the factor $(1-s)^{-3/2}$. This is an estimate for a round tube with a parabolic profile and the same flow rate upstream and at the throat. It compares two places at one moment. How the shear rate at the throat changes while a clot grows depends on whether the flow rate or the pressure difference is held constant. In slow flow, the residence time shows whether the reacting blood stays.
- **Regimes.** From slow to fast, the clot is mainly governed by the chemistry of coagulation, by activated platelets, and by von Willebrand factor. The order is well supported. The borders are a convention.
- **Layers.** Chemistry, cells, clot material, vessel flow, and patient cover too many scales for one model. They are joined by a summary, by an imposed condition, or by exchange.
- **Difficulties.** The five layers are limited by fast reactions and thin layers, by the time step, by unknown laws, by shape and inflow, and by few outcomes. A learned method helps only if it addresses the difficulty that is present.
- **Evidence.** A comparison with a solver, with an experiment, and with patients answer three different questions. A test in one shear regime does not cover the use in another.

In the running example these points come together. The device makes the blood in the sac slow, so the chemistry of slow flow applies. The flow can be computed down to the wire, but the statement that the aneurysm closes rests on a rule from 12 patients.

## 8. Open questions

- **What is the shear rate in a treated aneurysm?** The averages of §2 come from simulations with an assumed inflow. In the texts read for this lecture we found no measurement in the sac of a patient after treatment, and no test of the thresholds of 25 s⁻¹ and 5 s on patients.
- **How do the mechanisms act together when the flow changes?** Most of the ranges in §3 were measured in steady flow through straight channels. In an artery the shear rate changes with every heartbeat, and a platelet can pass a fast and a slow region within a second.
- **How much is lost at the connections?** Each summary between two layers introduces an error, for example when a rule is used outside the conditions of its origin. We found no study that follows such errors through all five layers. Lecture 6 shows how known errors can be added.
- **Which processes are missing altogether?** The models described here contain neither the living cells of the vessel wall, which release inhibitors and heal, nor the white blood cells of the immune system. Their contribution to clots in the body cannot be judged from the evidence of this lecture.
- **Does a simulated quantity improve the prediction for a patient?** This requires a comparison with a simple clinical model, on patients from other centres and with outcomes that were recorded after the prediction was made.

## 9. Check yourself

**Explain**

1.  Why can both very slow and very fast flow lead to a clot? Name the mechanism and the main material in each case.
2.  An aneurysm lies on an artery. Why is the clot behind a flow diverter nevertheless modelled with the mechanisms of slow flow?

**Estimate**

3.  A vessel has a wall shear rate of 500 s⁻¹. A narrowing removes 64% of its area. Estimate the wall shear rate at the throat. Is it above the threshold of 3,000 s⁻¹ of the model in §3? What changes if the narrowing removes 75%?
4.  Two reactions have effective rates of 200 and 0.02 per second. What is the largest stable step of the explicit Euler method, and how many steps does it need for 20 minutes?
5.  A substance is produced at the wall of a round sac 5 mm wide and stays in a layer 20 µm thick. A colleague wants to resolve this layer with five cells and to use a uniform mesh of cubes. How many cells does the sac need? How many would it need with the 0.2 mm that suffice for the flow? What do you conclude for the mesh?

**Diagnose**

6.  A paper simulates platelets at 900 s⁻¹. It leaves out von Willebrand factor and gives the reason that the regime of fast flow begins at 1,000 s⁻¹. What is wrong with the argument?
7.  A model of clot growth is described as validated. The experiment was carried out at 200 s⁻¹, and the model is applied to a narrowed coronary artery. What do you conclude?
8.  A network predicts the closure of aneurysms with an accuracy of 90%, on a test set of 20 cases of which 15 had closed. Which comparison is missing, and how many cases separate the two?
9.  In the model of §3, platelets attach 20 times as fast above 8,000 s⁻¹. A report cites this as “the measured effect of von Willebrand factor” and applies it to a pump with 50,000 s⁻¹. Which two objections do you raise?

**Decide**

10. A manufacturer asks whether a new device with thinner wires slows the blood in the sac as much as the present one. On which layer do you answer, and which layers do you leave out?
11. A team wants to predict whether an aneurysm will be closed after one year, and proposes a more detailed simulation of the chemistry. What do you recommend?

Answers

1.  In slow flow the enzymes of the cascade stay near the wall and strengthen each other until thrombin is produced in large amounts. Such clots are described as mostly fibrin with trapped red cells. In very fast flow von Willebrand factor unrolls and catches platelets without prior activation. Such clots are described as mostly platelets (§1, §3).
2.  The flow at the site, and not the kind of vessel, indicates which mechanism dominates. Behind the device the blood in the sac is slow and stays long, so enzymes accumulate. The model assumes clotting where the shear rate is below 25 s⁻¹ and the residence time above 5 s (§1, §2).
3.  The open area is 0.36 of the original one, so the radius is 0.6 of the original one, and the factor is $0.6^{-3} \approx 4.6$. The throat has about 2,300 s⁻¹, which is below the threshold. At 75% the factor is 8, which gives 4,000 s⁻¹, above the threshold. The estimate assumes a steady flow with a parabolic profile (§2).
4.  The step has to stay below 2/200 s = 10 ms. Twenty minutes are 1,200 s, so at least 120,000 steps are needed, although the slow reaction has a time scale of 50 s (§5).
5.  Five cells in 20 µm mean an edge of 4 µm, or 0.004 mm. The volume is π/6 × 5³ ≈ 65 mm³, so a uniform mesh needs about one billion cells. With an edge of 0.2 mm, about 8,000 are sufficient. A uniform mesh for the layer is wasteful, because the layer occupies only a thin region. The mesh should be refined at the wall alone, or the chemistry should be computed in another way, for example along the residence time (§5).
6.  The border at 1,000 s⁻¹ is a convention and not a physical threshold. The two kinds of bond overlap between 500 and 6,000 s⁻¹, so von Willebrand factor can contribute at 900 s⁻¹. In addition, the shear rate rises locally as a clot narrows the channel (§3).
7.  The test covers the regime of activated platelets. In a narrowed coronary artery the wall shear rate can be 5,000 s⁻¹ and more, and there von Willebrand factor dominates. The validation does not cover this use (§3, §6, and the table of wall shear rates in §2).
8.  The comparison with the rule that always answers “closed” is missing. It is right in 15 of 20 cases, or 75%. The network is right in 18, so the difference is three cases. A test on patients from another centre is missing as well (§6).
9.  First, the factor is not a measurement. The model does not contain the protein, and the authors chose a factor that stands for its effect. Second, the simulations of the narrowed vessel started with at most about 8,000 s⁻¹. The rule stays at 20 for every higher value, and this lecture has shown no test of it at 50,000 s⁻¹. Above about 10,000 s⁻¹, platelets can also gather without activation, which is another mechanism (§3).
10. On the layer of vessel flow, with the velocity, the shear rate, and the residence time in the sac as results. Chemistry, cells, and clot material are not needed for this comparison. A statement that the aneurysm closes as often would require outcomes of patients (§6).
11. A more detailed chemistry covers minutes and does not answer a question about one year. The team should begin with the outcomes: how many patients, how many of them not closed, and which simple model serves for comparison. Simulated quantities can be added as inputs and tested on outcomes (§5, §6).

## 10. Limits of the evidence

**In short.** The order of the mechanisms along the shear rate is supported by several experiments and a review. Most other results of this lecture come from simulations or from single studies, and the statements on closure rest on small groups of patients. The estimates marked as ours show orders of magnitude and are no substitute for a computation.

Three limitations concern the conclusions most.

- **The thresholds come from artificial conditions.** The experiments on tissue factor and on von Willebrand factor took place in small channels, with healthy donors’ blood or a purified protein. The thresholds in the sac and in the narrowed vessel are parameters of models. In the texts that were read, none of them was measured in a patient.
- **The running example is composed of several studies.** Flow, clot, and closure of flow-diverted aneurysms come from different groups of patients, and only one study touches all layers. Validating its clot model on patients is future work [Sarrami-Foroushani et al. 2021 (FD-PASS), Discussion], and one of its authors is a consultant for two companies, MicroVention and Oxford Endovascular, and holds shares in the second [Sarrami-Foroushani et al. 2021 (FD-PASS), Competing interests].
- **Some accounts come from the authors themselves.** The composition of clots follows the web page of the Fogelson group, the introduction of one modelling paper, and the regime survey of another group. The description of the Fogelson group’s models follows the same web page, and the model by Hockin and Mann is described through a paper that uses it.

Statements without a coloured underline are general knowledge of physiology and fluid mechanics, or our own summary. The division into five layers, the names of the three ways of joining them, and the constructed questions are ours.

**To remember.** Treat the regimes, and the scaling of the shear rate for a round tube with a parabolic profile and the same flow rate, as reliable, the numerical thresholds as dependent on their experiment or model, and the results on closure as preliminary.

Table of evidence

The table lists the main results with the kind of evidence behind each.

| Result                                                                                                                               | Source                                                              | Kind of evidence                                                                          | Cases and validation                                                                   |
|:-------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------|:------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------|
| Thrombosis accounts for one quarter of all deaths                                                                                    | De Vecchi et al. 2026                                               | scientific statement, citing another source                                               | that source was not read                                                               |
| Composition of clots in slow and fast flow                                                                                           | Fogelson group; Mohammadi Bagheri et al.; Méndez Rojano et al. 2022 | a web page, a survey of models by shear regime, and the introduction of a modelling paper | no shares of platelets or fibrin for a given shear rate, original experiments not read |
| Sizes of sac and neck                                                                                                                | FD-PASS 2021                                                        | measured on images of patients, pooled by us                                              | 82 aneurysms, large spread                                                             |
| Artery 4 mm wide                                                                                                                     | Lannelongue et al. 2026                                             | assumption of a simulation study                                                          | not measured in these patients                                                         |
| Tissue factor needed at three shear rates                                                                                            | Okorie et al. 2008                                                  | bench, human whole blood, second pathway blocked, 5 minutes                               | healthy donors, one laboratory                                                         |
| Von Willebrand factor unrolls at about 5,000 s⁻¹                                                                                     | Schneider et al. 2007                                               | bench, purified protein in a salt solution, and simulation                                | one laboratory, platelet results called first results                                  |
| Ranges of the two bonds, three regimes                                                                                               | Tuna et al. 2024                                                    | review of experiments and simulations                                                     |                                                                                        |
| Growth in the narrowed vessel                                                                                                        | Shankar et al. 2022                                                 | simulation                                                                                | tested on the group’s own bench experiments at 200 s⁻¹, not in a narrowing             |
| Clotting starts below 25 s⁻¹ and above 5 s                                                                                           | FD-PASS 2021                                                        | assumption of a model, taken from earlier work                                            | the model was compared with bench experiments in another paper, which was not read     |
| Mean shear rate in the sac before and after treatment                                                                                | Paliwal et al. 2018                                                 | simulation in the shapes of real patients, assumed inflow                                 | 48 closed and 16 open aneurysms, not measured                                          |
| Closure at more than 35% lower mean velocity                                                                                         | FD-PASS 2021, citing another study                                  | patients                                                                                  | 12                                                                                     |
| Closure rates of 82.9% and 67.1%                                                                                                     | FD-PASS 2021                                                        | simulation, 82 anatomies at two blood pressures                                           | average compared with three clinical trials                                            |
| Prediction of closure for single patients                                                                                            | Paliwal et al. 2018                                                 | patients, retrospective, one centre                                                       | 84 aneurysms, test set of 20, no external validation                                   |
| Thrombin of the reduced model: under 20% (one equation) and 2% (two equations) in the summary, up to 21.5% and 4.1% at single points | Guerrero-Hurtado et al. 2023                                        | simulation against simulation, two dimensions, nine substances                            | one idealised geometry                                                                 |
| Time step and speed of the particle model                                                                                            | Zhu et al. 2022                                                     | simulation, preprint                                                                      | compared with its own reference over 50 µs                                             |
| Flow by a graph network, times                                                                                                       | Lannelongue et al. 2026                                             | simulation against simulation                                                             | 105 semi-idealised shapes, 10 of them for testing                                      |
| Clot deformation                                                                                                                     | Zheng et al. 2020                                                   | simulation, parameters from fibrin gels                                                   | one idealised aortic aneurysm                                                          |

## Further reading

- Tuna et al., review of platelet mechanics (2024): the bonds, the regimes, and the models of cells in more depth (Tuna et al. 2024 (platelet biorheology review)).
- Schneider et al. (2007): how von Willebrand factor unrolls, with images of single molecules (Schneider et al. 2007).
- Shankar et al. (2022): a complete model of a growing platelet clot, with its test on the bench and its limits (Shankar et al. 2022).
- Sarrami-Foroushani et al. (2021): the virtual trial on flow diverters, whose section on methods shows all five layers (Sarrami-Foroushani et al. 2021 (FD-PASS)).
- Paliwal et al. (2018): the prediction of closure from simulated flow in 84 treated aneurysms (Paliwal et al. 2018).
- De Vecchi et al. (2026): a statement on digital twins for thrombosis, with the clinical view of the subject (de Vecchi et al. 2026).
- The background modules on flow and transport of blood (M5) and on coagulation and thrombosis (M7) derive and explain what this lecture only introduces.

## References

- Abdehkakha et al. 2021. Cerebral Aneurysm Flow Diverter Modeled as a Thin Inhomogeneous Porous Medium in Hemodynamic Simulations. https://arxiv.org/abs/2106.05994
- de Vecchi et al. 2026. Digital Twins for Predictive Modelling of Thrombosis and Stroke Risk: Current Approaches and Future Directions. https://livrepository.liverpool.ac.uk/3200530/1/1009539.pdf
- Fogelson group, Earlier modeling of blood clotting (web page). Earlier Modeling of Blood Clotting. https://sites.google.com/view/aaronfogelsonutahmath/research/blood-clotting-modeling-and-simulation/earlier-modeling-of-blood-clotting
- García-Villalba et al. 2021. Demonstration of Patient-Specific Simulations to Assess Left Atrial Appendage Thrombogenesis Risk. https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2021.596596/full
- Guerrero-Hurtado et al. 2023. Efficient multi-fidelity computation of blood coagulation under flow. https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1011583&type=printable
- Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics). Physics constrained graph neural network for real time prediction of intracranial aneurysm hemodynamics. https://pmc.ncbi.nlm.nih.gov/articles/PMC12987941/
- Link, Janiga and Thévenin 2025 (minimal coagulation model). Optimization of the Parameters of a Minimal Coagulation Model. https://pmc.ncbi.nlm.nih.gov/articles/PMC12562087/
- Mapping Computational Thrombosis Modelling to Shear Regimes:. Mapping Computational Thrombosis Modelling to Shear Regimes: An Application to Post-Stenotic Platelet Aggregation. https://www.mdpi.com/2076-3417/16/19/9541
- Méndez Rojano et al. 2022 (fibrin-enhanced device thrombosis model, PLoS Comput Biol). A fibrin enhanced thrombosis model for medical devices operating at low shear regimes or large surface areas. https://doi.org/10.1371/journal.pcbi.1010277
- Okorie et al. 2008. Determination of surface tissue factor thresholds that trigger coagulation at venous and arterial shear rates: amplification of 100 fM circulating tissue factor requires flow. https://pmc.ncbi.nlm.nih.gov/articles/PMC3321613/
- Paliwal et al. 2018. Outcome prediction of intracranial aneurysm treatment by flow diverters using machine learning. https://pmc.ncbi.nlm.nih.gov/articles/PMC6421840/
- Pancaldi et al. 2022 (fibrin network modelling review). Computational Biomechanical Modeling of Fibrin Networks and Platelet-Fiber Network Interactions. https://pmc.ncbi.nlm.nih.gov/articles/PMC8979495/
- Sarrami-Foroushani et al. 2021 (FD-PASS). In-silico trial of intracranial flow diverters replicates and expands insights from conventional clinical trials. https://www.nature.com/articles/s41467-021-23998-w.pdf
- Schneider et al. 2007. Shear-induced unfolding triggers adhesion of von Willebrand factor fibers. https://pmc.ncbi.nlm.nih.gov/articles/PMC1876544/
- Shankar et al. 2022. A three-dimensional multiscale model for the prediction of thrombus growth under flow with single-platelet resolution. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009850
- Tuna et al. 2024 (platelet biorheology review). Platelet Biorheology and Mechanobiology in Thrombosis and Hemostasis: Perspectives from Multiscale Computation. https://pmc.ncbi.nlm.nih.gov/articles/PMC11083691/
- van Kempen et al. 2016. A constitutive model for developing blood clots with various compositions and their nonlinear viscoelastic behavior. https://pmc.ncbi.nlm.nih.gov/articles/PMC4792371/
- Zheng et al. 2020 (phase-field thrombus model). A three-dimensional phase-field model for multiscale modeling of thrombus biomechanics in blood vessels. https://pdfs.semanticscholar.org/21cb/7867206ff6c7ef66467730ffa9629a7227f1.pdf
- Zhu et al. 2022 (AI-aided multiscale clot model, preprint). AI-aided multiscale modeling of physiologically-significant blood clots. https://arxiv.org/abs/2205.14121
