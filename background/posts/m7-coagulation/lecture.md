# Coagulation and thrombosis

Source: https://xserban.github.io/folia/background/posts/m7-coagulation/ · Version 0.4 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.

*The introduction may be added in later versions.*

## Reader’s guide

| Lecture | Sections   | Pointer                                                              |
|---------|------------|----------------------------------------------------------------------|
| t1      | S1-S6      | margination stays in t1 §5                                           |
| t2      | S3, S4     | Jeffery orbits stay in t2                                            |
| t3      | S2-S4      | thrombin (S2), Hill function, Michaelis constant (S3), agonists (S4) |
| t4      | S3         | mass-action enzyme kinetics (S3)                                     |
| t5      | S2, S3, S5 | activated protein C (S2), thrombin burst (S3)                        |
| t9      | S2-S5      |                                                                      |
| t6      | S1, S5, S6 | left atrial appendage (S1)                                           |
| t7      | S1-S6      | strain rate as shear rate (S5), D-dimer, drug targets (S6)           |
| t8      | S1         |                                                                      |

Surrogates in t2 §3 and t9 §5 take S3’s curve descriptors.

## S1. Haemostasis, thrombosis and the two triads

**In short.** Haemostasis stops bleeding from an injured vessel, and thrombosis is the same process forming a clot where none is needed. Virchow’s triad mostly governs it at low shear, as in veins, and a high-shear triad at a narrowing or in a pump.

### Haemostasis and thrombosis

Haemostasis seals an injured vessel in three steps: the wall contracts, platelets plug the injury, and coagulation builds a fibrin clot (OpenStax). A thrombus can form by the last two steps inside an intact or slightly damaged vessel. It narrows or blocks the vessel, and pieces that break off travel as emboli (OpenStax).

### Blood and the vessel wall

Blood is plasma, a protein-rich liquid, carrying red blood cells, white cells, and platelets (Fogelson and Neeves). The endothelium of a healthy vessel works against clotting, while collagen and tissue factor beneath it start platelet adhesion and coagulation when exposed (Palta et al.). A clot combines aggregated platelets with a mesh of fibrin that traps red cells: the enzyme thrombin (S2) converts the soluble plasma protein fibrinogen into insoluble fibrin (OpenStax).

### Virchow’s triad and the high-shear triad

Virchow’s triad names wall injury or dysfunction, stasis (S3), and hypercoagulability (a raised tendency to clot), and mostly governs low-shear thrombosis such as deep vein thrombosis (Tuna et al., Memtsas et al.). Thrombosis at high wall shear rates, scaling with speed over diameter (M5 S2, M5 S4), follows a second triad: von Willebrand factor (VWF, S4), a high-shear environment, and a thrombogenic surface such as collagen (Tuna et al.). For a model, stasis and shear belong to the flow, wall and surface to a reactive boundary (M5 S5), and hypercoagulability and VWF to the blood (ours).

### Clots in veins, arteries and devices

Venous clots, and those in the left atrial appendage (t6), are mostly fibrin and red cells (“red”). Arterial ones, often at a ruptured plaque, are mostly platelets (“white”) (Fogelson and Neeves, Memtsas et al.). Stenoses and pumps are high-shear sites (Tuna et al.), and a device’s foreign surface activates clotting by contact (S2, t7).

**References for this section.**

- OpenStax, *Anatomy and Physiology 2e*, section 18.5 “Hemostasis”, openstax.org (CC BY-NC-SA 4.0, text read). Text read for the three steps of haemostasis, the fibrin mesh, the time of the extrinsic and intrinsic pathways, the contact activation of factor XII by foreign materials, thrombin as an enzyme turning soluble fibrinogen into insoluble fibrin, thrombosis in an intact vessel, mural and occlusive thrombi, emboli and where they lodge, and hypercoagulation.
- Fogelson and Neeves, *Fluid mechanics of blood clot formation*, Annu. Rev. Fluid Mech. 47 (2015) 377–403, doi:10.1146/annurev-fluid-010814-014513, PMC4519838 (NIH author manuscript, no open licence, text read). Text read for the composition of blood (with white cells), platelets and the endothelium, exposure of the subendothelium, thrombin and fibrin, VWF at high shear, and the composition of venous and arterial clots.
- Palta, Saroa, and Palta, *Overview of the coagulation system*, Indian J. Anaesth. 58 (2014) 515–523, doi:10.4103/0019-5049.144643, PMC4260295 (CC BY-NC-SA 3.0). Text read for the antithrombotic endothelium and the thrombogenic subendothelium with collagen and tissue factor.
- Tuna, Yi, Crespo Cruz, Romero, Ren, Guan, Li, et al., *Platelet biorheology and mechanobiology in thrombosis and hemostasis: perspectives from multiscale computation*, Int. J. Mol. Sci. 25 (2024) 4800, doi:10.3390/ijms25094800, PMC11083691 (CC BY 4.0). Text read for Virchow’s triad, the high-shear triad, and the shear rates of vessels, stenoses, and devices.
- Memtsas, Arachchillage, and Gorog, *Role, laboratory assessment and clinical relevance of fibrin, factor XIII and endogenous fibrinolysis in arterial and venous thrombosis*, Int. J. Mol. Sci. 22 (2021) 1472, doi:10.3390/ijms22031472, PMC7867291 (CC BY 4.0). Text read for the initiation and composition of arterial and venous thrombi, and the dysfunctional but intact endothelium of venous thrombosis.
- Ours: the reading of the two triads as model inputs (flow, boundary, blood), after t1 §1; no number, no script.

## S2. The coagulation cascade and its inhibitors

**In short.** In the coagulation cascade (Figure 1) most activated clotting factors are enzymes that activate the next by cutting it, and the chain ends in thrombin, which turns fibrinogen into fibrin. Thrombin also speeds its own production and, on healthy endothelium, switches on an inhibitor of its own production: positive and negative feedback. S3 writes only the first as a rate law.

### Clotting factors, numbering and enzyme complexes on membranes

Most clotting factors circulate as zymogens, inactive precursors of protein-cutting enzymes. Factors carry Roman numerals in order of discovery, and an active form adds an “a”: prothrombin (II) becomes thrombin (IIa) (Palta et al., OpenStax). Several, among them II, VII, IX, and X, bind calcium only after a vitamin-K-dependent modification, so warfarin, which blocks vitamin K, slows clotting (Palta et al.; t11 §1).

The fast steps pair an enzyme with a cofactor, a non-enzyme protein that binds and speeds it, on a membrane. The tenase complex IXa–VIIIa activates X, and the prothrombinase complex Xa–Va turns prothrombin into thrombin. Both assemble through calcium on the phospholipid surface of activated platelets, which holds thrombin production at the injury while flow carries free enzymes away (Fogelson and Neeves, Palta et al.; M5 S5).

### Initiation, amplification and propagation

The cell-based model has three phases (Palta et al.; Depasse et al.):

1.  *Initiation.* Injury exposes tissue factor (III), a wall protein that blood does not normally touch. It binds VIIa, and the pair activates IX and X. Xa makes a little thrombin before TFPI (below) blocks the pair.
2.  *Amplification.* This trace of thrombin activates platelets (through PAR1 and PAR4 receptors, Litvinov and Weisel), the cofactors V and VIII, and XI.
3.  *Propagation.* Tenase, formed from initiation’s IXa, and prothrombinase then produce the burst of thrombin.

### The classical pathways and the clotting times

Classically, the extrinsic pathway runs from tissue factor–VIIa to X, and the intrinsic pathway from XII, activated on a foreign surface such as glass or a device (t7 §6), through XI and IXa–VIIIa to X. Both feed the common pathway, Xa–Va to thrombin to fibrin (OpenStax; Palta et al.). People lacking XII do not bleed abnormally, so the scheme fits test tubes better than injuries (Palta et al.). It does fit the clotting times, seconds to clot after a chosen trigger: the prothrombin time, behind the INR, tests the extrinsic and common pathways, and the activated partial thromboplastin time (aPTT) the intrinsic and common ones (standard background, not read; t11 §1).

### Thrombin’s targets and the feedback loops

Thrombin cleaves fibrinogen to fibrin, S3’s running step, and activates XIII, which cross-links the fibrin (Palta et al.; S5). Its amplification targets close positive loops on thrombin’s own production (Palta et al.). Bound to thrombomodulin on healthy endothelium, it activates protein C instead, which closes a negative loop (Depasse et al.; loop ours).

### Inhibitors: TFPI, antithrombin and the protein C pathway

- TFPI (tissue factor pathway inhibitor) blocks tissue factor–VIIa and so ends initiation (Palta et al.; Depasse et al.).
- Antithrombin binds thrombin, IXa, Xa, XIa, and XIIa one to one, faster with heparin, and scavenges enzymes that leak from a clot (Palta et al.; Depasse et al.).
- In the protein C pathway, activated protein C, with its cofactor protein S, inactivates Va and VIIIa, the cofactors of both complexes (Depasse et al.; Palta et al.). t5 §2 keeps it as its main inhibitor (PCa).

**Figure 1.** Who activates whom in this section, from the two classical entry points through the complexes on activated platelets to thrombin and fibrin (ours). Grey arrows activate, dashed teal arrows are thrombin’s positive loops, the magenta arrow is the negative loop, thrombin on thrombomodulin activating protein C, and magenta bars inhibit or bind (AT is antithrombin). Full models list tens of species (t1 §5).

**References for this section.**

- Palta, Saroa, and Palta, *Overview of the coagulation system*, Indian J. Anaesth. 58 (2014) 515–523, doi:10.4103/0019-5049.144643, PMC4260295 (CC BY-NC-SA 3.0). Text read for the zymogens and the factor nomenclature, the vitamin-K-dependent modification that enables calcium binding, calcium as the link to platelet phospholipid, tissue factor, tenase and prothrombinase on phospholipid, the positive feedback loops, IX activation as the bridge between the pathways, the classical pathways and their link to the clotting tests, the absence of bleeding without factor XII, the initiation, amplification, and propagation phases, factor XIII, antithrombin, TFPI, and the protein C pathway.
- OpenStax, *Anatomy and Physiology 2e*, section 18.5 “Hemostasis”, openstax.org (CC BY-NC-SA 4.0, text read). Text read for the numbering of the factors, the factor table, the extrinsic, intrinsic (contact), and common pathways, and contact activation of factor XII on glass.
- Depasse, Binder, Mueller, Wissel, Schwers, Germer, et al., *Thrombin generation assays are versatile tools in blood coagulation analysis: a review of technical features, and applications from research to laboratory routine*, J. Thromb. Haemost. 19 (2021) 2907–2917, doi:10.1111/jth.15529, PMC9291770 (CC BY-NC 4.0). Text read for the initiation, amplification, and propagation phases, thrombin’s targets, TFPI at initiation, antithrombin as a scavenger, and the thrombomodulin–protein C pathway.
- Fogelson and Neeves, *Fluid mechanics of blood clot formation*, Annu. Rev. Fluid Mech. 47 (2015) 377–403, doi:10.1146/annurev-fluid-010814-014513, PMC4519838 (NIH author manuscript, no open licence, text read). Text read for the enzyme complexes on activated platelets, thrombin’s feedback, and the dilution of enzymes by flow.
- Litvinov and Weisel, *Blood clot contraction: mechanisms, pathophysiology, and disease*, Res. Pract. Thromb. Haemost. 7 (2023) 100023, doi:10.1016/j.rpth.2022.100023, PMC9903854 (CC BY-NC-ND 4.0). Text read for platelet activation by thrombin through PAR1 and PAR4.
- Standard background, not read for this lecture: the activation of a zymogen by a cut, what a clotting time measures, which pathways the prothrombin time and the aPTT test, the name “cell-based model”, and the full list of vitamin-K-dependent factors (Palta et al. name the group).
- Ours: the definition of a cofactor and the reading of the negative loop (no number, no script), and the network figure, drawn from this section’s sentences only (checked by script).

## S3. Reaction kinetics, thresholds and thrombin generation

**In short.** A cascade model is a set of rate equations, one per species, built from rate laws such as mass action and Michaelis–Menten kinetics. Sigmoidal positive feedback with removal gives it a threshold: a stimulus below it dies out, one above it ends in a burst of thrombin, and washout by the flow raises the threshold.

### Concentrations and mass action

Concentrations are in nanomolar (nM, 10⁻⁹ mol/L). Under mass action a reaction runs at a rate proportional to the product of the concentrations of the reacting molecules, $k[\mathrm X][\mathrm Y]$ for $\mathrm X + \mathrm Y \to$ product, with $k$ in M⁻¹s⁻¹. If $[\mathrm Y]$ hardly changes, $k[\mathrm Y]$ is a first-order rate in s⁻¹, and the spread of such rates makes t1 §5’s systems stiff (M2 S2). A mass-action network gives one ordinary differential equation per species, in t1 §5’s form (standard background, not read)

$$
\frac{dc_i}{dt} = \sum_r \nu_{ir}\,k_r \prod_j c_j^{m_{jr}},
$$

with $\nu_{ir}$ the amount of species $i$ that reaction $r$ makes (positive) or uses (negative) and $m_{jr}$ its order in species $j$.

### Michaelis–Menten kinetics and when the reduction holds

An enzyme $E$ binds its substrate $S$ into a complex $C$, which falls apart or releases the product $P$ (t3 §4’s benchmark):

$$
E + S \underset{k_{-1}}{\overset{k_1}{\rightleftharpoons}} C \xrightarrow{\;k_2\;} E + P .
$$

With total enzyme $E_0 = E + C$, mass action gives $\dot S = -k_1(E_0 - C)S + k_{-1}C$, $\dot C = k_1(E_0 - C)S - (k_{-1} + k_2)C$ and $\dot P = k_2C$ (Srivastava et al.). The complex soon follows $S$, so the quasi-steady-state approximation sets $\dot C = 0$, which gives $C = E_0S/(K_M + S)$ and (ours)

$$
\dot P \approx -\dot S \approx \frac{V_{\max}\,S}{K_M + S}, \qquad K_M = \frac{k_{-1} + k_2}{k_1}, \qquad V_{\max} = k_{\mathrm{cat}}E_0, \quad k_{\mathrm{cat}} = k_2 ,
$$

Michaelis–Menten kinetics, with half the maximum rate at $S = K_M$, the Michaelis constant.

Srivastava et al. show that the reduction holds for $E_0 \ll K_M$ and outperforms competing reductions, such as the slow-product reduction, only if $E_0$ is also small against the Van Slyke–Cullen constant $K = k_2/k_1$. On t4’s constants $k_1 = k_{-1} = k_2 = 1$ with $S_0 = 2$, the reduced product curve misses the full one by up to 8.9% of $S_0$ at $E_0 = 1$ ($E_0/K_M = 0.5$, $E_0/K = 1$) and by 0.09% at $E_0 = 0.01$ (ours).

### The thrombin–fibrinogen step

In a computational model of deep vein thrombosis, Jimoh-Taiwo et al. use this law for the last step of S2’s cascade: thrombin (IIa) converts fibrinogen (I) to fibrin (Ia) at $R = k_{\mathrm{cat}}[\mathrm{IIa}][\mathrm I]/(K_M + [\mathrm I])$, with the paper’s $k_{\mathrm{cat}} = 59$ s⁻¹, $K_M = 3{,}160$ nM, and 7,000 nM fibrinogen. At a fixed 10 nM thrombin, $[\mathrm{IIa}]/K_M = 0.003$ (small, the accuracy condition), $[\mathrm I]/(K_M + [\mathrm I]) = 0.689$ and $R = 406.5$ nM/s, so the threshold of 1,000 nM fibrin, at which clot formation starts in three of the paper’s three-dimensional models, is reached in 2.46 s. Integrating $d[\mathrm I]/dt = -R$ gives

$$
K_M \ln\frac{[\mathrm I]_0}{[\mathrm I]} + [\mathrm I]_0 - [\mathrm I] = k_{\mathrm{cat}}[\mathrm{IIa}]\,t ,
$$

hence 2.52 s to the threshold as fibrinogen is used up and 59.3 s to 1 nM (ours). For $[\mathrm I] \ll K_M$ the law is mass action with $k_{\mathrm{cat}}/K_M = 1.87 \times 10^7$ M⁻¹s⁻¹ (ours).

### Positive feedback, thresholds and washout

Thrombin speeds its own production (S2), while inhibitors and flow remove it. One equation has both (ours, dimensionless):

$$
\frac{dT}{dt} = \frac{aT^2}{1 + T^2} - kT, \qquad k = k_i + k_{\mathrm{out}} ,
$$

with $T$ the thrombin level over its half-saturation value, $a = 1$ the feedback rate, and $k$ the removal by inhibition ($k_i$) and washout ($k_{\mathrm{out}}$). The feedback term is a Hill function with exponent 2, a fitted shape (t3 §5), not mass action. Near $T = 0$ it grows as $T^2$, slower than removal, so small levels decay. Besides $T = 0$, the steady states solve $kT^2 - aT + k = 0$. At $k = 0.4$ they are an unstable threshold at 0.5 and a stable thrombin burst at 2, which persists because the toy never runs out of prothrombin. From $T(0) = 0.49$ the level decays, from 0.51 it bursts. Washout $k_{\mathrm{out}} = 0.05$ ($k = 0.45$) raises the threshold to 0.627, and from 0.51 it now decays. At $k = a/2$ the two merge at $T = 1$ and above it nothing bursts. The ratio $a/k_{\mathrm{out}}$ is a Damköhler number (M5 S5).

This is the switch of t1’s primer. Fogelson and Neeves review a threshold surface density of tissue factor, rising with shear rate, for coagulation to start under flow. The threshold depends on rate constants that one thrombin curve may not identify (t1 §5, M4 S7).

### The thrombin generation curve

A thrombin generation assay starts clotting in plasma with tissue factor and phospholipids and records thrombin from a substrate it cleaves, calibrated to nM, as in the fluorogenic calibrated automated thrombogram (CAT). The curve is summarised by the lag time until thrombin appears, the peak height, the time to peak, the velocity index (the slope from lag to peak), and the endogenous thrombin potential (ETP), the area under the curve in nM·min (Depasse et al.). Lag time, peak, and time to peak do not fix the ETP (ours).

### Families of cascade models

A well-mixed model is a system of ODEs. Under flow it gains rate terms that bring in reactants and carry away products, as $k_{\mathrm{out}}$ does above (Leiderman et al.). Spatial models are advection–diffusion–reaction equations (t1 §5, M5 S5), and t5 §2’s MuFi model replaces transport by the age of the blood.

**References for this section.**

- Srivastava, Eilertsen, Booth, and Schnell, *Accuracy versus predominance: reassessing the validity of the quasi-steady-state approximation*, arXiv:2501.06406 (version 2), 2025 (CC BY 4.0). Text read for the mass-action equations of the Michaelis–Menten mechanism, the standard quasi-steady-state reduction, the Michaelis constant and the Van Slyke–Cullen constant $K = k_2/k_1$, the conditions for accuracy ($E_0 \ll K_M$) and for predominance ($E_0$ also small against $K$), and the slow-product reduction as the competitor.
- Depasse, Binder, Mueller, Wissel, Schwers, Germer, et al., *Thrombin generation assays are versatile tools in blood coagulation analysis: a review of technical features, and applications from research to laboratory routine*, J. Thromb. Haemost. 19 (2021) 2907–2917, doi:10.1111/jth.15529, PMC9291770 (CC BY-NC 4.0). Text read for the assay principle, the calibration to nM, the calibrated automated thrombogram, and the curve’s descriptors (lag time, time to peak, peak height, velocity index, endogenous thrombin potential).
- Leiderman, Sindi, Monroe, Fogelson, and Neeves, *The art and science of building a computational model to understand hemostasis*, Semin. Thromb. Hemost. 47 (2021) 129–138, doi:10.1055/s-0041-1722861, PMC7920145 (CC BY-NC-ND 4.0). Text read for well-mixed models as systems of ODEs and flow as extra rate terms, and for the translation of reaction schemes into ODEs, spatial models, parameters that must be estimated, and sensitivity analysis.
- Fogelson and Neeves, *Fluid mechanics of blood clot formation*, Annu. Rev. Fluid Mech. 47 (2015) 377–403, doi:10.1146/annurev-fluid-010814-014513, PMC4519838 (NIH author manuscript, no open licence, text read). Text read for the threshold surface density of tissue factor under flow and its rise with shear rate.
- Jimoh-Taiwo, Haffejee, and Ngoepe, *A mechano-chemical computational model of deep vein thrombosis*, Front. Phys. 10 (2022) 886193, doi:10.3389/fphy.2022.886193 (CC BY 4.0). Text read for the rate law of the thrombin–fibrinogen step, its constants ($k_{\mathrm{cat}}$ printed as 3,540 min⁻¹), the fibrinogen concentration, and the fibrin threshold.
- Standard background, not read for this lecture: mass action and its units, the effective first-order rate, the rate equations of a reaction network, the time-scale reading of the quasi-steady-state approximation, and the saddle-node merging of two steady states.
- Ours: the quasi-steady-state derivation, the reduction’s error on t4’s constants, the step’s numbers and its integrated law, the low-substrate limit of the step, the feedback loop with its threshold, burst, and washout shift, the low-level argument for the threshold and the scaling of the loop, the reading of $a/k_{\mathrm{out}}$ as a Damköhler number, and the toy thrombin curve with its ETP (checked by script).

## S4. Platelets and von Willebrand factor under flow

**In short.** Platelets stick to an injured wall through receptor–ligand pairs suited to different shear rates and, once activated, bind one another and host S2’s coagulation reactions. Most bonds break faster under force (Bell’s law), but the catch bond between platelets and von Willebrand factor lasts longer under moderate force.

### Receptors, ligands and agonists

Platelets are discs without a nucleus, about 2 µm across and 0.5 µm thick (Fogelson and Neeves), modelled as oblate spheroids (Tuna et al.). GPIbα binds the A1 domain of von Willebrand factor (VWF) without activation, and the integrin αIIbβ3 binds fibrinogen only after it (Tuna et al.). Glycoprotein VI (GPVI) binds exposed collagen and triggers activation (Fogelson and Neeves). Platelet agonists include collagen and thrombin, and ADP and thromboxane A₂ from activated platelets (Fogelson and Neeves, Palta et al.).

### Activation and the procoagulant surface

Platelet activation is graded, not all or none. The platelet spreads, its integrins switch to a binding state, it secretes agonists that reach distant platelets, and it exposes the lipid phosphatidylserine, on which S2’s enzyme complexes make thrombin, itself an agonist (Fogelson and Neeves). Calcium signalling inside the platelet links receptors to these responses (standard background, not read).

### Shear regimes and von Willebrand factor

Which bond holds depends on the wall shear rate $\dot\gamma$ (M5), in three regimes (Tuna et al.). Below about 1,000 s⁻¹ aggregation needs activation and integrin–fibrinogen bonds. From 1,000 to 10,000 s⁻¹ activation stabilises clusters held by GPIbα–VWF bonds. Above 10,000 s⁻¹ VWF alone aggregates unactivated platelets: shear-induced platelet aggregation (SIPA). VWF, a long multimer, circulates coiled with its A1 domains hidden and unrolls above a critical shear stress $\tau = \mu\dot\gamma$ (Fogelson and Neeves). t1 §3 gives the measured values, t7 the activation by sustained shear. Red cells push platelets towards the wall (margination, Tuna et al.; t1).

### Forces on an adherent platelet

Hold a platelet of radius $a = 1$ µm at the wall of t1 §2’s 75% stenosis, where the wall shear stress $\tau_w$ is 3.5 Pa upstream and 28 Pa at the throat. The force scale $\tau_w\pi a^2$ is 11 pN and 88 pN (ours). Fogelson and Neeves cite an estimate of 97 pN at 1,000 s⁻¹ (upstream), about nine times ours, near t1’s factor of ten for a protruding cell.

A free platelet tumbles instead, in a Jeffery orbit (t2, with the capillary number).

### Bond lifetimes, Bell’s law and catch bonds

A bond’s off rate $k_\mathrm{off}$ is the inverse of its mean lifetime at fixed force: 1–100 s⁻¹ for GPIbα–VWF and αIIbβ3–fibrinogen (lifetimes of 10 ms to 1 s), rising with force (Tuna et al.). Bell’s law writes this as

$$
k_\mathrm{off}(F) = k_0 \exp\!\left(\frac{F x_\beta}{k_B T}\right),
$$

with $k_0$ the off rate of an unloaded bond, $F$ the pulling force, $x_\beta$ a length, and $k_BT$ the thermal energy (Belyaev and Fedotova). Each $k_BT/x_\beta$ of added force multiplies $k_\mathrm{off}$ by e. At 310 K, $k_BT = 4.28$ pN·nm. If one bond held a platelet alone, at 11 and 88 pN the exponent would be 2.6 and 21 times $x_\beta$ in nanometres (ours; the held texts give no $x_\beta$). Bonds share the load (Fogelson and Neeves).

Bonds that obey Bell’s law are slip bonds. A catch bond instead lasts longer as the tension rises, over a range of forces (Belyaev and Fedotova). GPIbα–VWF is a catch bond up to about 20 pN per bond and a slip bond above. Below that force more shear makes its bonds last longer, which can explain why adhesion through VWF needs a minimum shear stress (Fogelson and Neeves).

**References for this section.**

- Fogelson and Neeves, *Fluid mechanics of blood clot formation*, Annu. Rev. Fluid Mech. 47 (2015) 377–403, doi:10.1146/annurev-fluid-010814-014513, PMC4519838 (NIH author manuscript, no open licence, text read). Text read for the size and shape of platelets, the receptors by shear range (GPVI, α2β1, αIIbβ3, GPIb), the four parts of activation, the agonists, the coiled and extended forms of VWF, the force on an adherent platelet at 1,000 s⁻¹, slip and catch bonds with the catch–slip behaviour of GPIb–VWF, load sharing among the bonds holding a platelet, and the shear threshold for VWF-mediated adhesion.
- Tuna, Yi, Crespo Cruz, Romero, Ren, Guan, Li, et al., *Platelet biorheology and mechanobiology in thrombosis and hemostasis: perspectives from multiscale computation*, Int. J. Mol. Sci. 25 (2024) 4800, doi:10.3390/ijms25094800, PMC11083691 (CC BY 4.0). Text read for the oblate-spheroid model of a resting platelet, the GPIbα–VWF and αIIbβ3–fibrinogen bonds and their dependence on activation, off rates, the three shear regimes, SIPA, shear-induced activation, and margination.
- Belyaev and Fedotova, *Molecular mechanisms of catch bonds and their implications for platelet hemostasis*, Biophys. Rev. 15 (2023) 1233–1256, doi:10.1007/s12551-023-01144-8, PMC10643804 (PMC copyright notice, no open licence, text read). Text read for Bell’s law of the force-dependent off rate (text read for the formula, written with σ for $x_\beta$), slip, catch, and catch–slip bonds, and the catch–slip kinetics of VWF A1 with GPIbα.
- Palta, Saroa, and Palta, *Overview of the coagulation system*, Indian J. Anaesth. 58 (2014) 515–523, doi:10.4103/0019-5049.144643, PMC4260295 (CC BY-NC-SA 3.0). Text read for thromboxane A₂ and ADP as agonists released by activated platelets.
- Standard background, not read for this lecture: calcium as the link between receptor signals and the activation responses, the mean lifetime at fixed force, and Jeffery’s orbit, named with a pointer to t2 (Jeffery, *The motion of ellipsoidal particles immersed in a viscous fluid*, Proc. R. Soc. Lond. A 102 (1922) 161–179, doi:10.1098/rspa.1922.0078, catalogue-confirmed, not read).
- Ours: the force scale $\tau_w\pi a^2$ and its ratio to the cited estimate, the bond lifetimes from the off rates, and $k_BT$ at 310 K and the exponents of Bell’s law at the two forces; all checked by script.

## S5. Fibrin, clot growth, structure and contraction

**In short.** Thrombin turns plasma fibrinogen into a branched network of fibrin fibres, which factor XIIIa cross-links into a stiff, lysis-resistant solid. Platelets then contract the clot, and simulations grow clots by threshold and deposition rules.

### From fibrinogen to cross-linked fibrin

Fibrinogen, a liver protein of about 340 kDa (Palta et al.), circulates at 1.5–3.0 g/L (Memtsas et al.), and the 7,000 nM of fibrinogen in S3’s step is $7\times10^{-6}\ \mathrm{mol/L} \times 340{,}000\ \mathrm{g/mol} \approx 2.4\ \mathrm{g/L}$ (ours). Thrombin cuts fibrinopeptides off it, and fibrin monomers polymerise into protofibrils, then fibres, then a branched network (Memtsas et al., Fogelson and Neeves).

Thrombin also activates factor XIII to XIIIa, which bonds the fibrin covalently, coupling the protofibrils within each fibre. The polymer becomes irreversible, the fibres compact and stiff, and the clot resistant to lysis (Memtsas et al., S6). Much thrombin during clotting gives a dense network of thin fibres that resists lysis, little thrombin a coarse, easily dissolved one (Memtsas et al.).

With thrombin held at S3’s 10 nM in a still parcel, S3’s threshold of 1,000 nM fibrin is reached in about 2.5 s, when one-seventh of the fibrinogen has reacted (ours).

### Clot composition and structure

Arterial clots are platelet-rich and venous ones red-cell-rich (S1). Plasma still seeps through the fibrin mesh, so models treat a clot as a porous medium (M5 S6) whose permeability falls as the fibrin packs more tightly (Memtsas et al.).

### Clot contraction

A clot shrinks and expels serum (plasma without its clotting factors), which is clot contraction, traditionally called retraction (Litvinov and Weisel, OpenStax). Platelets bound to fibrin through the integrin αIIbβ3 pull the fibres in hand over hand with actin, myosin, and filopodia. The clot becomes smaller, denser, stiffer, and less permeable. Its packed red cells are pressed into polyhedra (polyhedrocytes), and fibrinolytic enzymes from outside penetrate it poorly (Litvinov and Weisel, S6). t1 §5 gives the time course, M6 the mechanics.

### Clot-growth rules and model families

The simplest rules are thresholds. In the venous model behind S3’s step (Jimoh-Taiwo et al.; its patient case is in t6 §6), a mesh cell at the injury site or next to a clotted cell may become clot. In the two-dimensional runs this happens when thrombin exceeds 10 nM and the strain rate (the solver’s scalar, the shear rate in simple shear, M5 S2) is below 132 s⁻¹. Once fibrin passes a threshold, the cell’s porosity is lowered gradually from 1 to 0.5 (the paper’s values). Resistance to flow needs a permeability (M5 S6). Platelet models deposit platelets at activation- and shear-dependent rates (t1 §5, t3 §5). Yesudasan and Averett add three spatial families to S3’s well-mixed ODE models:

| Family     | Clot represented by                                        | Lectures      |
|------------|------------------------------------------------------------|---------------|
| Continuum  | concentrations, a porous region resisting flow (M5 S6)     | t1 §5         |
| Discrete   | particles, fibrin as bead–spring chains                    | t1 §5, t2 |
| Multiscale | continuum flow and chemistry coupled to discrete platelets | t1 §5         |

**References for this section.**

- Palta, Saroa, and Palta, *Overview of the coagulation system*, Indian J. Anaesth. 58 (2014) 515–523, doi:10.4103/0019-5049.144643, PMC4260295 (CC BY-NC-SA 3.0). Text read for the molecular mass of fibrinogen.
- Memtsas, Arachchillage, and Gorog, *Role, laboratory assessment and clinical relevance of fibrin, factor XIII and endogenous fibrinolysis in arterial and venous thrombosis*, Int. J. Mol. Sci. 22 (2021) 1472, doi:10.3390/ijms22031472, PMC7867291 (CC BY 4.0). Text read for the plasma level of fibrinogen, fibrin formation, cross-linking by factor XIIIa and its effects, the coupling of protofibrils within fibres, the effect of thrombin on fibre structure, and clot permeability.
- Fogelson and Neeves, *Fluid mechanics of blood clot formation*, Annu. Rev. Fluid Mech. 47 (2015) 377–403, doi:10.1146/annurev-fluid-010814-014513, PMC4519838 (NIH author manuscript, no open licence, text read). Text read for protofibrils and fibres.
- Litvinov and Weisel, *Blood clot contraction: mechanisms, pathophysiology, and disease*, Res. Pract. Thromb. Haemost. 7 (2023) 100023, doi:10.1016/j.rpth.2022.100023, PMC9903854 (CC BY-NC-ND 4.0). Text read for the terms contraction and retraction, the mechanism, the structural changes and polyhedrocytes, and contraction and external lysis.
- OpenStax, *Anatomy and Physiology 2e*, section 18.5 “Hemostasis”, openstax.org (CC BY-NC-SA 4.0, text read). Text read for factor XIII, the platelets’ pull on fibrin, and serum.
- Yesudasan and Averett, *Recent advances in computational modeling of thrombosis*, arXiv:1801.02048 (version 1), 2018 (arXiv non-exclusive licence, local only). Text read for the four model families (system level, continuum, discrete particles, multiscale) and the flow resistance of a growing thrombus.
- Jimoh-Taiwo, Haffejee, and Ngoepe, *A mechano-chemical computational model of deep vein thrombosis*, Front. Phys. 10 (2022) 886193, doi:10.3389/fphy.2022.886193 (CC BY 4.0). Text read for the fibrinogen concentration, the rules by which a cell becomes clot, the thresholds of thrombin, strain rate, and fibrin, and the change of porosity.
- Standard background, not read for this lecture: porosity as a volume fraction and its distinction from permeability, and the scalar strain rate of a flow solver, equal to the shear rate in simple shear.
- Ours: the fibrinogen mass, the time to the fibrin threshold and the converted fraction, and the range of the time to the threshold over the plasma fibrinogen range, checked by script.

## S6. Fibrinolysis, D-dimer and where antithrombotic drugs act

**In short.** Plasmin, an enzyme formed on fibrin, cuts the clot’s fibrin. D-dimer, a fragment of cross-linked fibrin, marks clot formation and lysis, and drugs act on the cascade, platelets, or plasmin formation.

### Plasmin and its inhibitors

The endothelium (S1) releases tissue plasminogen activator (tPA), which starts fibrinolysis by making plasmin from the zymogen plasminogen. Fibrin binds both, so plasmin is made mainly on the clot (Memtsas et al.; S2). PAI-1 inhibits the activators, α2-antiplasmin inhibits plasmin, and TAFI, activated by thrombin, lowers plasminogen binding (Memtsas et al., Palta et al.). Clots of thick fibres and wide pores lyse faster (Memtsas et al.; S5’s dense network resists), and t1 §5’s models transport tPA through the mesh (M5 S5).

### D-dimer

Plasmin digestion of fibrin cross-linked by factor XIIIa (S5) releases D-dimer. Below the cut-off at low or intermediate clinical probability, under 2% of cleared patients have a pulmonary embolism, while many other conditions raise D-dimer (Wauthier et al.; t6 §6, M8), so it excludes rather than confirms. FEU numbers are about twice DDU ones (Wauthier et al.).

### Drug targets

| Drug                                        | Acts on                                             |
|---------------------------------------------|-----------------------------------------------------|
| Anticoagulants: heparins                    | boost antithrombin (S2)                             |
| warfarin                                    | vitamin-K-dependent factors II, VII, IX, and X (S2) |
| direct inhibitors: dabigatran               | thrombin                                            |
| rivaroxaban                                 | factor Xa                                           |
| Antiplatelet drugs: aspirin, P2Y12 blockers | thromboxane A₂ synthesis, ADP receptor (S4)         |
| Thrombolytics: tPA                          | plasminogen activation                              |

Sources: Palta et al., OpenStax.

**References for this section.**

- Memtsas, Arachchillage, and Gorog, *Role, laboratory assessment and clinical relevance of fibrin, factor XIII and endogenous fibrinolysis in arterial and venous thrombosis*, Int. J. Mol. Sci. 22 (2021) 1472, doi:10.3390/ijms22031472, PMC7867291 (CC BY 4.0). Text read for plasminogen activation into plasmin by tPA and urokinase, fibrin as the cofactor of tPA that keeps lysis at the clot, the inhibitors PAI-1, α2-antiplasmin, and TAFI with their sites of action, the effect of fibre diameter and pore size on lysis, and that clots of thicker fibres lyse faster.
- Wauthier, Favresse, Hardy, Douxfils, Le Gal, Roy, et al., *D-dimer testing in pulmonary embolism with a focus on potential pitfalls: a narrative review*, Diagnostics 12 (2022) 2770, doi:10.3390/diagnostics12112770, PMC9689068 (CC BY 4.0). Text read for D-dimer as plasmin digestion products of factor-XIIIa-cross-linked fibrin, its use with a clinical probability score to rule out pulmonary embolism, the failure rate under 2% among patients cleared without imaging, further testing above the cut-off, the many conditions other than thrombosis that raise it, and the FEU and DDU calibrations with their conversion factor.
- Palta, Saroa, and Palta, *Overview of the coagulation system*, Indian J. Anaesth. 58 (2014) 515–523, doi:10.4103/0019-5049.144643, PMC4260295 (CC BY-NC-SA 3.0). Text read for antithrombin and its enhancement by heparin, the direct oral anticoagulants and their targets, the inhibitors of fibrinolysis, plasmin made from fibrin-bound plasminogen, and the release of tPA from the vascular endothelium.
- OpenStax, *Anatomy and Physiology 2e*, section 18.5 “Hemostasis”, openstax.org (CC BY-NC-SA 4.0, text read). Text read for plasminogen and plasmin, heparin as an anticoagulant, vitamin K in the liver’s synthesis of clotting factors, aspirin as an antiplatelet drug, and tPA as a thrombolytic agent, released by endothelial cells.
- Standard background, not read for this lecture: warfarin’s action on the vitamin-K-dependent factors (t7 reads it in its own source), aspirin’s target thromboxane A₂, P2Y12 as the ADP receptor that clopidogrel-type drugs block, and that tPA itself binds fibrin (the held texts give its activation on the fibrin surface). Other thrombolytic classes, the antifibrinolytic drugs, doses, and monitoring are left to t7.
- Ours: the mass ratio 340/195 = 1.74 behind the source’s rounded factor of 2, and its agreement with that rounding, checked by script.
