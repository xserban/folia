# Coupled frameworks: where AI joins the layers

Source: https://xserban.github.io/folia/thrombosis-ai/posts/t9-coupled-frameworks/ · Version 0.5 (2026-12-08) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Qian et al. 2024 (Coagulo-Net), Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 40 minutes at the default depth. This lecture builds on lectures 1 to 7, mainly lecture 1 (§4), lecture 2 (§9), lecture 3 (§5), and lecture 5 (§6).*

## Introduction

Lecture 1 (§4) divided thrombosis models into five layers: 1 biochemistry (the coagulation cascade), 2 cells (platelets and red cells), 3 clot material (fibrin, permeability, stiffness), 4 vessel flow, and 5 patient and device. Most of the learned models in lectures 2 to 7 act on one of these layers: a neural operator replaces a flow solver, a physics-informed network infers coagulation rates, a constitutive network learns a clot’s stress–strain law. Thrombosis itself is not confined to one layer. Flow carries agonists to platelets, activated platelets accelerate the cascade, fibrin changes the clot’s permeability, and the clot changes the flow. A model that is meant to predict where and when a clot forms therefore has to join layers, and the question of this lecture is where learned models sit at those joins.

The question has four parts. What does it mean for a framework to couple layers, as opposed to accelerating one layer? Which of the frameworks read in this series couple two or more layers, and how? What does the learned component do at each joint: does it replace a solver, run inside one, steer one, or read its output? And which joints have no learned component, or no coupling at all, in the papers read?

Two terms are easily confused here. A *multiscale* model spans scales of length or time, which may lie within one layer (a fibre network and the continuum it averages into are both layer 3). A *fast* model is cheaper than the model it approximates, whether or not it joins anything. The frameworks below are sorted by which layers they join and in what way, not by speed.

**Overview.** The background section introduces solvers, surrogates, offline and online cost, and the statistics used to read a classifier. §1 defines coupling and three kinds of it. §2 lists nine roles a learned component can play and places the works read on a map of layers and roles. §3 covers frameworks in which a learned component runs inside a coupled simulation, §4 offline surrogates of coupled solvers and the break-even arithmetic that governs them, and §5 pipelines that end in a classifier. §6 lists the joints missing in the papers read. §7 collects the evidence, §8 summarises it, §9 lists open questions, and §10 has questions to check yourself.

**Related lectures.**

- Lecture 1 (§4) defined the five layers and three kinds of link between them.
- Lecture 2 (§2, §6, §8, §9) introduced AI-aided multiple time stepping (AI-MTS), the platelet DeepONet, M3PI-DeepONet, and the break-even formula reused in §4.
- Lecture 3 (§5) described the embedded neural sub-models of Shankar and colleagues in detail.
- Lecture 4 (§1 to §3) covered learned constitutive laws, the material side of layer 3.
- Lecture 5 (§2, §6) covered MuFi, the five coupling patterns, and the pump thrombosis model. §1 here relates its patterns to the three kinds used in this lecture.
- Lecture 6 (§5) covered flow diverters and the FD-PASS in silico trial, and lecture 7 (§3) the rotary-pump classifier.

## Background: solvers, surrogates, costs, and classifiers

### Solvers and learned components

A *solver* is the numerical model of a layer: a lattice Boltzmann method or finite volume method code for flow, a system of ODEs for the cascade, a finite element analysis for the clot’s deformation. A *learned component* is any model whose parameters are fitted to data rather than derived from physical laws. Neural networks are the commonest, but this lecture counts others too: a Gaussian process regression, a polynomial chaos expansion, a logistic regression, a support vector machine. The distinction that matters below is not neural against classical, but whether the fitted model sits inside the simulation, beside it, or after it.

A surrogate model is a learned component trained to reproduce a solver’s outputs over a range of inputs. Building it has an *offline* cost: the solver runs that make the training data and the fitting. Using it has an *online* cost per prediction. A surrogate pays off when the number of predictions is large enough that the saved online time exceeds the offline cost. Lecture 2 (§9) gave this number, the break-even point, and §4 applies it to coupled models.

### Coupling between layers

Two models are coupled when the output of one is an input of the other. In one-way coupling information flows in one direction only: the flow is solved first and the chemistry is transported on it. In two-way coupling each model changes the other’s input during the run: the clot grows, the flow around it changes, and the changed flow alters how the clot grows. Lecture 5 (§6) showed on a toy channel how far the two can disagree once the clot is large enough to divert the flow.

The five layers, with the quantities that typically cross between them:

| Layer | Typical solver | Typical quantity passed to a neighbour |
|:---|:---|:---|
| 1 Biochemistry | reaction ODEs or reaction–diffusion PDEs | thrombin, adenosine diphosphate (ADP), fibrin concentrations |
| 2 Cells | particle or lattice models of platelets | activation state, adhesion, deposited platelet fraction |
| 3 Clot material | porous-medium or constitutive models | permeability, stiffness |
| 4 Vessel flow | computational fluid dynamics (CFD) | velocity, shear rate, residence time |
| 5 Patient and device | images, device geometry, clinical records | geometry, inflow, outcome |

### Reading a classifier

Several frameworks below end in a classifier: a model that assigns each case to a class, such as “clot forms” or “aneurysm occludes”. Its accuracy is the fraction of test cases it classifies correctly. That number needs a reference: the majority-class baseline, the accuracy of always predicting the commonest class. On a test set of 20 aneurysms of which 15 occluded, a rule that always answers “occluded” is right 75% of the time. The AUC measures how well a model ranks positive cases above negative ones. It can be reported on the training data or on held-out test data, and only the second says how the model performs on new cases.

Two terms from uncertainty analysis appear in §4. A Sobol index is the fraction of an output’s variance that one uncertain input explains. A polynomial chaos expansion gives these indices directly from its coefficients, which is one reason it is used to propagate parameter uncertainty through a slow model.

## 1. What coupling means

**In short.** A framework couples layers when quantities computed in one layer are inputs to another. A fast model of one layer, however good, does not couple anything. Three kinds of coupling recur in the papers read: models of different layers exchanging information during the run, a learned surrogate trained offline on a solver that is itself coupled, and a pipeline in which each stage feeds the next once, often ending in a classifier.

### Coupling and acceleration

A neural operator that predicts the velocity field in an aneurysm from its shape replaces a flow solver. It is a model of layer 4, and the time it saves is a property of that layer. Lectures 2 and 4 described many such surrogates. Calling them “multiscale” because blood flow is ultimately made of cells conflates the physics with the model: the operator neither represents cells nor passes anything to a model that does.

This lecture uses a narrower definition. A framework *couples* layers $A$ and $B$ if a quantity computed for layer $A$ is an input to the model of layer $B$, inside the same framework. The learned component may be the model of a layer, the link between two models, or a model fitted to the output of a coupled solver. Its *role* is what it does there (§2). The *kind* of coupling is how and when information crosses.

### Three kinds of coupling

**Runtime coupling.** The models of two or more layers run together and exchange information while the simulation advances. The exchange can be two-way at every step, or the slower layer can be updated at intervals; Shankar and colleagues update the flow quasi-statically as the aggregate grows (§3). A learned component inside such a loop is called many times with inputs set by the other models, so its errors feed back into the next step.

**Offline coupling.** A coupled solver is run many times, and a learned model is fitted to its inputs and outputs. The coupling lives inside the solver. The learned model joins the layers only in the sense that its inputs belong to one layer and its output to another, and it never runs alongside the solver. §4 covers two such cases and the arithmetic that decides whether they pay off.

**Sequential pipeline.** Each stage runs once and passes its output to the next: an image is segmented, a device is placed in the geometry, the flow is simulated, features are computed from the flow, and a classifier predicts the outcome. Nothing flows back. §5 covers three pipelines, one of them without a learned stage.

Two cases sit at the edges of these definitions. A learned model can bridge two scales of the *same* layer: Leng and colleagues replace a fibre-network simulation of fibrin by a network called inside a finite-element model of the gel (§3). Both sides are layer 3. And a single physics-informed network can carry the equations of two layers at once: Yin and colleagues fit one network to the flow equations and the phase-field equations of a deforming clot (§3). There is no exchange between separate models, but the network’s loss joins layers 3 and 4. Figure 1 draws both, with their own line styles.

### Relation to the coupling patterns of lecture 5

Lecture 5 (§6) classified the coupling papers by the mechanism of the interface into five patterns. The three kinds here classify by when information crosses, and the two schemes fit together as follows.

| Pattern of lecture 5 | Kind in this lecture | Note |
|:---|:---|:---|
| 1\. Concurrent two-way | runtime | Shankar et al. |
| 2\. Adaptive multiple time stepping | runtime | the network controls the step, not the physics |
| 3\. Offline closure, online solve | offline construction, runtime use | a law or reduced model fitted offline and used inside a solver, such as the fibrin network in a finite-element routine |
| 4\. One-way projection | runtime, one-way | MuFi, the pump thrombosis model |
| 5\. Inverse data assimilation | not counted as coupling here | data to hidden inputs of one model, unless the model is itself coupled |

The offline kind of this lecture, a surrogate of a coupled solver, has no row in lecture 5 because the frameworks of §4 are first read here. Pattern 3 of lecture 5 is offline in how the law is built and runtime in how it is used. Lecture 5 found that no learned clot law had been used inside a flow solver in the texts it read. That still holds after this lecture’s reading: the fibrin network of §3 runs inside a solid-mechanics solver, with no flow.

## 2. Roles of a learned component and the map of layers

**In short.** A learned component can do nine different jobs in a thrombosis model, from replacing a solver to reading an outcome off its results. Placing the works read in this series by layer and by job shows that most learned models act on vessel flow or on the patient, few on cells or clot material, and that only a handful join layers at all.

### Nine roles

The roles below describe what the learned component does, independently of its architecture. Each has an example from the works read in the series.

1.  **Surrogate of a solver.** Predicts the solver’s output from its inputs. M3PI-DeepONet predicts flow in an aneurysm from its inflow waveform (lecture 2, §8).
2.  **Physics-constrained inference.** Fits a network to data with the governing equations in the loss, to infer hidden fields or parameters. Coagulo-Net synergizes the strengths of deep neural networks with the mechanistic understanding of the blood coagulation processes [Qian et al. 2024 (Coagulo-Net), Abstract] to infer rate constants of the cascade (Qian et al. 2024 (Coagulo-Net)).
3.  **Sub-model inside a solver.** Replaces one component of a mechanistic model and is called during the run. The donor-specific platelet networks of Shankar and colleagues (§3).
4.  **Controller of a solver.** Chooses a numerical setting, such as the time step, without computing any physical quantity itself. AI-aided multiple time stepping (AI-MTS) (§3).
5.  **Law discovery.** Learns a constitutive or kinetic law from data, under constraints that keep it physically admissible. The neural-ODE viscoelastic law fitted to relaxation data from blood clots (lecture 4, §3).
6.  **Model reduction.** Replaces a 3D model by a lower-dimensional one. A graph network that predicts pressure and flow on vessel centrelines (lecture 4, §7).
7.  **Imaging and geometry.** Produces the input of a simulation from images: segmentation, super-resolution of flow images. 4DFlowNet (lecture 5, §1).
8.  **Outcome prediction.** Maps features, simulated or measured, to a clinical or device outcome. The flow-diverter classifiers of Paliwal and colleagues (§5).
9.  **Uncertainty wrapper.** Propagates uncertainty in inputs or parameters through a model, or puts intervals on its predictions. The polynomial chaos expansion of Méndez Rojano and colleagues (§4).

Roles 1, 5, 6, and 9 often use the same architecture. A DeepONet can be a surrogate, a reduced model, or the basis of an uncertainty analysis. The role is set by where the model’s inputs come from and where its output goes.

### The map

Figure 1 places the works on a grid with the five layers as columns and the nine roles as rows, plus a tenth row for coupled frameworks with no learned component. A single-layer work is a dot in one cell. A coupled framework is a numbered line across the columns of the layers it joins, in the row of its learned component’s role.

**Figure 1.** Learned components in the thrombosis models read in this series, by layer (columns) and role (rows). Grey dots are single-layer works. Numbered lines are coupled frameworks, drawn across the layers they join. The colour and pattern give the kind of coupling, and a hollow marker means the layer is represented only partly, for example platelets as concentrations rather than cells. The second view shows the ten pairs of layers and, for each, the strongest coupling with a learned part found in the papers read. *Try:* select framework 1 and read what crosses between its layers, then compare it with framework 8, which joins biochemistry, platelets, clot, and flow offline. Switch to the joints view and find the one pair joined only without a learned part. Simplified and ours: the placements are this lecture’s judgement, the map covers only works read in the series that apply a learned model to a thrombosis or vascular setting, and the dots are a census of that reading, not of the field.

Counting the dots of Figure 1 by column gives 2 single-layer works at layer 1, none at layer 2, 1 at layer 3, 15 at layer 4, and 5 at layer 5, out of 23 placed. Learned models in the series act mostly on vessel flow, where data from computational fluid dynamics (CFD) are plentiful and the architectures transfer from engineering, and on the patient, where clinical records and images are the data. Cells and clot material are thin: their learned models are either parts of coupled frameworks (the platelet networks, the fibrin network) or the constitutive laws of lecture 4, most of which were fitted to tissues other than clot and are therefore not placed.

The coupled frameworks change this picture less than they seem to. Thirteen are drawn, ten of them with a learned component. Only two run with their learned component inside a loop that crosses layers during the run (frameworks 1 and 2), and one of those, AI-MTS, joins cells to plasma flow in a channel 21 µm high, not to vessel-scale flow. Most of the others with a learned component are offline surrogates of coupled solvers, pipelines, or proposals, plus one embedded network within a single layer (framework 4) and one joint physics-informed network (framework 5). The joints view makes the same point by pair: of the ten pairs of layers, three are joined at runtime by a framework with a learned part (1–2, 1–4, and 2–4), all three by framework 1, in which biochemistry enters only as agonist transport and a reduced thrombin model. The pair 3–4 is joined inside one physics-informed network (framework 5), and the joint between clot material and the patient (3–5) appears only in a framework without one. §6 returns to these gaps.

**Research note: how the map was built.** Single-layer works were taken from the citation keys used in lectures 1 to 8 and kept if their text applies a learned model to a thrombosis, coagulation, or vascular setting. Generic method benchmarks (Burgers’ equation, Allen–Cahn, pendulum), constitutive networks fitted to rubber or arterial tissue, and works whose full texts were not available to us were left out. A work with two roles is placed once, by the role it plays in the lecture that treats it. The layer of a work is the layer of its output. Framework placements and the partial-layer markers are explained in §3 to §5. The counts are produced by `countByLayer()` in `js/math/t9.js`.

## 3. Learned components inside a running simulation

**In short.** In the papers read, one framework places a learned model inside a simulation that couples layers in both directions: Shankar and colleagues’ platelet model, where a network trained on each donor’s platelets decides how strongly they activate. A second, AI-MTS, uses a network only to choose the time step. A third, the platelet DeepONet, was built to be coupled to flow but has not yet been. A fourth uses a network to stand in for a fibrin-network simulation inside a solid-mechanics code, which joins two scales of the clot rather than two layers.

### Donor-specific platelet networks in a coupled flow model

Shankar, Sinno, and Diamond’s framework (lecture 3, §5) is the clearest case of runtime coupling with a learned component in the series. The multiscale framework is composed of four coupled modules: a Neural Network (NN) that accounts for platelet signaling [Shankar et al. 2022, Abstract], a lattice kinetic Monte Carlo (LKMC) model of platelet positions, a finite-volume solver for agonist transport, and a lattice Boltzmann flow solver (Shankar et al. 2022). The network is the calcium signalling model of layer 2: given the concentrations of agonists around a platelet, it predicts the platelet’s activation. The coupling runs through the adhesion rates: the rates of attachment and detachment of platelets to the reactive patch and/or to each other are a function of the activation state of the platelets (NN module) and the local shear rate around the platelets (LB module). [Shankar et al. 2022, Materials and methods] The growing aggregate in turn changes the flow, which requires simultaneous solutions of the instantaneous velocity field over a complex and evolving platelet boundary by LB [Shankar et al. 2022, Materials and methods].

The 2025 study makes the learned component personal. 10 donor-specific Neural Networks (NN) were trained on Pairwise Agonist Scanning (PAS) data [Shankar, Sinno and Diamond 2025, Methods], and only the networks differ between donors: in the present study, the preceding model components are assumed to be universal, i.e., they do not explicitly include individual-specific characteristics. [Shankar, Sinno and Diamond 2025, Methods]. The modules communicate through a coupling library: to facilitate efficient information exchange between the modules, the Multiscale Universal Interface (MUI) was employed. [Shankar, Sinno and Diamond 2025, Methods] The flow is not solved at every platelet step: the blood velocity field in the domain is updated quasi-statically as the platelet aggregate grows using the Lattice Boltzmann (LB) method [Shankar, Sinno and Diamond 2025, Methods]. The text does not state how often.

The scale is small and the time span short. In the arterial case the authors examined a 1 mm-long stenotic vessel with an inlet diameter of 0.12 mm [Shankar, Sinno and Diamond 2025, Results], and the multiscale framework was employed to simulate platelet aggregation under flow conditions over a period of 6 minutes [Shankar, Sinno and Diamond 2025, Results]. In the venous case with tissue factor, thrombin does not come from a transported cascade: we utilized a reduced ODE model for thrombin generation under venous flow developed by Chen and Diamond [Shankar, Sinno and Diamond 2025, Donor-specific simulations of thrombus growth in response to the inclusion of coagulation…]. The donor networks produce different clots: the time for the first layer of platelets to release dense granules through collagen-mediated activation varied, ranging from approximately one minute to four minutes [Shankar, Sinno and Diamond 2025, Discussion] across donors. Feedback beyond the vessel segment is future work: the authors propose extending the model to include dynamic feedback mechanisms between thrombus formation and systemic hemodynamics [Shankar, Sinno and Diamond 2025, Discussion].

On the map, the framework joins layers 1, 2, and 4, with biochemistry represented only partly (agonist transport and a reduced thrombin model, no full cascade), and the clot as platelets rather than as a material with fibrin. Neither paper gives a run time.

### A network that sets the time step

AI-MTS (lecture 2, §2) simulates platelets and plasma as one particle system. The system is split into 3 subsystems by biological components and timestep sizes are adapted to varying dynamics by a deep learning-based AI inference system on-the-fly [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 5. Discussion and Conclusions]. The network computes no physical quantity: it chooses how finely to integrate each subsystem, so it is a controller of the solver (role 4). The coupling between cells and plasma is the particle interaction itself, present in every step. Information passes between the simulator and the network by file: the inference outputs are transferred back to the MSM simulator through the file system. [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 4.1. Implementation]

The price of adaptive stepping is a small deviation from the reference run with a fixed step: AI-MTS preserves system thermodynamics with 0.7% and 1.2% deviation in temperature and pressure from STS. [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 4.2. Performance Analysis] The gain is speed, and the reported figures differ between the two papers. The preprint reports a speedup ratio up to 194 on 32 nodes, and 282 on 64 nodes [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 4.2. Performance Analysis], and the companion paper achieved a rate of 423 µs/day which is 500 times faster than the conventional algorithm using static time step [Han et al. 2022 (100 million particles, J Supercomputing), Abstract] on up to 192 nodes (Han et al. 2022 (100 million particles, J Supercomputing)). At that rate one second of physical time would take $10^6 / 423 \approx 2{,}364$ days of computing (our arithmetic). The entire system contains 102,300,840 particles [Zhu et al. 2022 (AI-aided multiscale clot model, preprint), 3.1. The blood clotting problem] in a channel about 21 µm high. AI-MTS joins cells and the plasma around them at the scale of a capillary; it does not reach vessel flow in the sense of layer 4.

### A platelet operator built for coupling

The platelet DeepONet of Laudato and colleagues (lecture 2, §6) replaces a particle model of one deforming platelet. The network takes in input the wall shear stress, bond stiffness, time, and initial particle coordinates [Laudato 2025 (capillary numbers), Abstract], which is the interface a flow solver would supply. Within its training range it yields a median displacement error below 1%, a 90th percentile below 3%, and a worst case below 4% over the entire calibrated range [Laudato 2025 (capillary numbers), Abstract]. The coupling is a stated aim: the results position it for seamless coupling with continuum CFD [Laudato 2025 (capillary numbers), Abstract], and forthcoming work will resolve clot initiation and growth in patient-specific geometries under physiologic shear [Laudato 2025 (capillary numbers), Section 5 Conclusions]. It is drawn on Figure 1 as a proposal between layers 2 and 4.

### A fibre network inside a finite-element material

Fibrin gels are networks of fibres, and their stiffness under large deformation comes from how the fibres align and stretch. A simulation of a representative volume element of the network captures this, but these RVE models, however, cannot be efficiently used to model the macroscale due to the challenges and computational demands of multiscale coupling. [Leng et al. 2021 (neural network for fibrin gel mechanics), Abstract] Running one representative volume element (RVE) at every integration point of a finite-element model, a nested scheme, would multiply the cost by the number of points and iterations.

Leng and colleagues replace the nested RVE by a network. The FCNN was trained on 1100 fiber networks subjected to 121 biaxial deformations. [Leng et al. 2021 (neural network for fibrin gel mechanics), Abstract] That is $1{,}100 \times 121 = 133{,}100$ network simulations (our arithmetic). The network was then coded into a user material subroutine (UMAT) in the software Abaqus [Leng et al. 2021 (neural network for fibrin gel mechanics), Abstract], which the solver calls with the local deformation: the deformation gradient $\mathbf{F}$ at an integration point is passed as one of the arguments of the UMAT. [Leng et al. 2021 (neural network for fibrin gel mechanics), Fully connected neural network, ‘Finite element implementation’] Each call is cheap: while the microscale model takes approximately 1 min to solve for equilibrium of a DFN, the prediction from the FCNN is obtained in less than 1 msec [Leng et al. 2021 (neural network for fibrin gel mechanics), Discussion]. The finite element implementation showed that the FCNN led to stably convergent simulations. [Leng et al. 2021 (neural network for fibrin gel mechanics), Discussion]

The accuracy is uneven. Relative errors for $\Psi_{1}$ were 13% on average, while for $\Psi_{2}$ they were approximately 170%. [Leng et al. 2021 (neural network for fibrin gel mechanics), Discussion] $\Psi_1$ and $\Psi_2$ are the derivatives of the strain energy function with respect to its first two invariants. The authors attribute the larger relative error in $\Psi_2$ to its low absolute values, which in many cases were close to zero, so the 170% means less than it seems. The 13% is the error of the main term, and part of it the authors trace to the randomness of the fibre networks themselves. The scope is also narrow: the proposed methodology is currently restricted to fully incompressible isotropic hyperelasticity, and the data for training is restricted to plane stress tests [Leng et al. 2021 (neural network for fibrin gel mechanics), Discussion]. The authors’ heterogeneous example, a softer inclusion in a stiffer surrounding material, could represent a wound or a heterogeneous thrombus depending on the relative material properties. [Leng et al. 2021 (neural network for fibrin gel mechanics), Finite element simulation]

This is a learned component inside a running solver (role 3), but both sides of the joint belong to layer 3. It bridges scales, not layers. No flow acts on the gel, so it does not join clot material to vessel flow.

### One network for flow and clot

Yin and colleagues (lecture 3, §2) fit a single physics-informed network to the equations of a clot deforming in flow. They infer the thrombus permeability and visco-elastic modulus from thrombus deformation data, which can be described by the fourth-order Cahn-Hilliard and Navier-Stokes Equations [Yin et al. 2020 (thrombus material properties with PINNs), Abstract]. The Cahn–Hilliard equation tracks the clot as a phase field, and the clot’s permeability enters the flow equations. Layers 3 and 4 are joined in the loss of one network, not by exchange between two models. The study is a demonstration: we only consider two-dimensional (2D) physical domain in this paper [Yin et al. 2020 (thrombus material properties with PINNs), Section 2.1 Cahn-Hilliard and Navier-Stokes Equations], and the data are synthetic.

### In practice

- A learned component inside a coupled loop is called with inputs set by the other models. Its training range has to cover what the coupled run will produce, which is known only after the run. Shankar and colleagues’ networks are trained on measured agonist combinations, which bounds the inputs. The platelet DeepONet was trained at one shear stress (lecture 2, §6).
- A learned component that controls the solver (AI-MTS) is checked against a run with a fixed step, and the deviation is a single number for the whole run. One that computes physics (the platelet networks, the fibrin network) needs its own error measured at the joint.
- None of the runtime frameworks reports how the learned component’s error propagates through the coupled run.

## 4. Offline surrogates of coupled solvers

**In short.** A second way to bring learning to a coupled model is to run the coupled solver many times and fit a fast model to its results. The fast model then answers new questions in seconds, but it never runs with the solver and only knows what the runs showed it. Two research groups read here do this: one trains classifiers on thousands of flow–coagulation simulations, the other fits a polynomial surrogate to about a hundred runs of a platelet deposition model and uses it on 300,000 virtual patients. Whether the effort pays off depends on how many questions are asked afterwards.

### Thrombin thresholds from 7,675 coupled runs

Bouchnita and colleagues ask when coagulation starts under flow, as a function of a patient’s thrombin generation assay and the local conditions (Bouchnita et al. 2023 (thrombin generation thresholds under flow)). The solver is a 2D model of a vessel with an injury, in which flow and the coagulation cascade are coupled both ways. Flow carries the clotting factors, and the clot slows the flow through its permeability: the influence of the clot is captured through the third term on the right-hand side of the equation, where Kf is the hydraulic permeability of the clot [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 2.1.2. Blood Plasma and Its Interplay with the Clot]. In the simulations, when coagulation is initiated, the clot first expands horizontally, leading to a decrease in flow velocity because of the constant pressure difference condition [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 2.2. The Artificial Neural Network for the Fast Prediction of the Coagulation Response]. The solver therefore joins layers 1, 3, and 4, with the clot represented only by its permeability.

The learned model sits outside. The authors used a workstation to run 7675 CFD simulations and generate the necessary data to train neural network models [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 2.2. The Artificial Neural Network for the Fast Prediction of the Coagulation Response], each costing 8 min 34 s on a workstation with 16 cores and 64 GB of RAM [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 2.1.2. Blood Plasma and Its Interplay with the Clot] for 1,200 s of physical time, at most about 1,100 hours of computing in all (our arithmetic, assuming that every run reached 1,200 s, although runs that occluded the vessel were stopped early). The inputs are the four summary values of the assay curve, to which we added the injury size and the flow intensity as inputs for the NN. [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 2.2. The Artificial Neural Network for the Fast Prediction of the Coagulation Response] The output is binary: we labeled each simulation with a 1 if coagulation was initiated and with a 0 otherwise. [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 2.2. The Artificial Neural Network for the Fast Prediction of the Coagulation Response] The network approximates the results of the 2D simulations, reaching an accuracy of 94% on the test dataset. [Bouchnita et al. 2023 (thrombin generation thresholds under flow), Thrombin Generation Thresholds for Coagulation Initiation under Flow] Simpler classifiers do as well. A decision tree exceeded 90% when the depth of the division tree was set to three levels [Bouchnita et al. 2023 (thrombin generation thresholds under flow), References], and two boosted-tree methods yielded accuracies that were above 95%. [Bouchnita et al. 2023 (thrombin generation thresholds under flow), References] A boundary that a three-level tree can approximate this well is close to a few thresholds on the inputs, which is what the title of the paper promises.

The surrogate’s use is speed: it can predict the outcome of coagulation initiation under a large number of conditions in a few seconds [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 4. Discussion]. Its limits are those of the solver: the simulations that were used to calibrate the model were performed in in vitro settings [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 4. Discussion], our study does not consider the effect of platelets on coagulation [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 4. Discussion], and it is impossible to achieve a partial occlusion with the current model due to the absence of activated protein C. [Bouchnita et al. 2023 (thrombin generation thresholds under flow), 2.2. The Artificial Neural Network for the Fast Prediction of the Coagulation Response] The 94% is agreement with the 2D model, not with patients.

A companion study by the same group uses a simpler solver. It takes a simplified 1D version of the clot growth model to generate a dataset containing the hemostatic responses of virtual COVID-19 patients and healthy subjects [Bouchnita et al. 2023 (COVID-19 thromboembolism risk), Abstract], generates a cohort of 3000 virtual patients [Bouchnita et al. 2023 (COVID-19 thromboembolism risk), 2.4. Machine Learning for Fast Identification of Patients with a Hypercoagulable State Du…], and notes that numerical simulations using this model take only 53 s. [Bouchnita et al. 2023 (COVID-19 thromboembolism risk), 2.4. Machine Learning for Fast Identification of Patients with a Hypercoagulable State Du…] A support vector machine yields an accuracy equal to 94% [Bouchnita et al. 2023 (COVID-19 thromboembolism risk), 3.3. Machine Learning Algorithm Predicts the Risk of Thrombosis in COVID-19 Patient] and a network predicts the risk of thrombo-embolism with an accuracy of 95% [Bouchnita et al. 2023 (COVID-19 thromboembolism risk), 3.3. Machine Learning Algorithm Predicts the Risk of Thrombosis in COVID-19 Patient], again against the model’s own risk classes. In the 1D model the flow enters only as a removal rate fitted to the 2D model, so on Figure 1 this study joins biochemistry to the patient, with the patient represented by model parameters. The authors have used experimental data obtained using a thrombosis mouse model to validate the model [Bouchnita et al. 2023 (COVID-19 thromboembolism risk), 4. Discussion] and state: we do not promote in any way its immediate use in clinical settings. [Bouchnita et al. 2023 (COVID-19 thromboembolism risk), 4. Discussion]

### Polynomial chaos over a platelet deposition model

Méndez Rojano and colleagues model the PFA-100 assay, in which blood flows through a small aperture until a platelet plug closes it (Méndez Rojano et al. 2021). An axisymmetric thrombosis simulation of the PFA-100® assay is the baseline case for the uncertainty quantification analysis. [Méndez Rojano et al. 2021, Section 2.3 Baseline Thrombosis Simulation] The solver couples flow, the transport and binding of von Willebrand factor, and platelets as concentrations. Deposited platelets form the clot: a variable is introduced to represent the volume fraction of deposited platelets (thrombus) [Méndez Rojano et al. 2021, Section 2.1 Baseline Thrombosis Model, ‘2.1.2 Flow dynamics’], and this fraction slows the flow as a porous medium. On Figure 1 the framework joins layers 1 to 4, with cells and clot material represented only partly.

The learned component is not a network. The analysis is performed using a polynomial chaos expansion as a parametric surrogate for the thrombosis model. [Méndez Rojano et al. 2021, Abstract] It is constructed from a finite set of the thrombosis model predictions for selected parameter values [Méndez Rojano et al. 2021, Section 2.4 Uncertainty Quantification, ‘2.4.2 Polynomial chaos surrogate modeling framew…]. The model involves a total of 68 parameters [Méndez Rojano et al. 2021, Section 2.4 Uncertainty Quantification, ‘2.4.1 Identification and modeling of random sour…], of which fifteen were varied, and the authors focus only on parametric uncertainty [Méndez Rojano et al. 2021, Section 2.4 Uncertainty Quantification, ‘2.4.1 Identification and modeling of random sour…]. A pilot study showed that 120 simulations were sufficient when combined with an adaptive polynomial approach [Méndez Rojano et al. 2021, Section 3.2 PCE surrogate model training and validation]. The leave-one-out error, computed by refitting without each run in turn, remained for the occlusion percentage output under 20% for most cases with only one time step at 30% error [Méndez Rojano et al. 2021, Section 3.2 PCE surrogate model training and validation], and in the case of the thrombus volume output the LOO error remained under 10% [Méndez Rojano et al. 2021, Section 3.2 PCE surrogate model training and validation].

From the expansion the authors compute Sobol indices: six out of fifteen parameters were found to be influential in the simulation variability considering only individual effects. [Méndez Rojano et al. 2021, Abstract] Then they use it as a fast model of a population: the full set of thrombosis simulations (125) were used to compute the PCE coefficients [Méndez Rojano et al. 2021, Section 3.4 Clinical Application: PFA-100® Closure Time], and the surrogate model was used to compute the PFA-100® closure times of 300,000 virtual cases that align well with clinical data [Méndez Rojano et al. 2021, Abstract], superimposed with clinical data derived from 77 patients [Méndez Rojano et al. 2021, Section 3.4 Clinical Application: PFA-100® Closure Time]. The authors are clear about why: it would have been very prohibitive to simulate all 300,000 sets of parameters with the full thrombosis model [Méndez Rojano et al. 2021, Section 4 Discussion]. They are equally clear about what the model leaves out: the roles of red blood cells and fibrin formation are not explicitly considered [Méndez Rojano et al. 2021, Section 4 Discussion].

This is the only study read in which uncertainty is propagated through a model that couples layers. The coupling is inside the solver, and the expansion carries the parameter uncertainty to the closure time.

### When an offline surrogate pays off

Lecture 2 (§9) gave the speed-up of a surrogate after $N$ predictions,

$$
S(N) = \frac{N\, t_{\text{ref}}}{C_{\text{offline}} + N\, t_{\text{sur}}}, \qquad N^{*} = \frac{C_{\text{offline}}}{t_{\text{ref}} - t_{\text{sur}}},
$$

where $t_{\text{ref}}$ is the time of one solver run, $t_{\text{sur}}$ the time of one surrogate prediction, $C_{\text{offline}}$ the cost of the training data and the fitting, and $N^*$ the break-even number of predictions. One consequence is easy to overlook (ours). If the surrogate is trained on $n$ runs of the solver it replaces, then $C_{\text{offline}} \ge n\, t_{\text{ref}}$, and so

$$
N^{*} \ge \frac{n\, t_{\text{ref}}}{t_{\text{ref}} - t_{\text{sur}}} \ge n,
$$

with the strict inequality whenever the prediction time $t_{\text{sur}}$ is positive.

An offline surrogate never pays off before it has been used more often than the solver was run to train it. For the PFA-100 expansion, $n = 125$, so at least 125 virtual patients are needed. At the 300,000 used, the speed-up is at most $300{,}000/125 = 2{,}400$, ignoring the fitting time, which the paper does not give. For the thrombin-threshold network, at least 7,675 predictions are needed. A threshold map over two inputs at 100 values each (our example) is 10,000 predictions and just passes. For a single patient, the solver is cheaper.

The same bound applies to single-layer surrogates and to surrogates inside a solver. The aneurysm flow network In-PI-MGN (lecture 4, §7) can simulate 80 timesteps in under a minute, whereas traditional CFD methods require approximately 1 h for the same task [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Discussion]. The authors’ break-even counts training only: even accounting for the 20-h training time, the proposed approach becomes more efficient after just 20 simulations. [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Discussion] With the data, the total model development time amounts to approximately 70 h [Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics), Discussion], and the same formula, taking one minute per prediction, gives $N^* \approx 71$ (our arithmetic). The fibrin network of §3 was trained on 133,100 network simulations of about a minute each, so it is repaid after about 133,100 calls. A finite-element model with thousands of integration points, each called at every load step and iteration, reaches that within a few simulations, which is why surrogates inside a solver repay their cost faster than surrogates of a whole solver.

**Figure 2.** Speed-up against the number of predictions for five surrogates, on logarithmic axes. Each curve rises in proportion to $N$ while the offline cost dominates, crosses the dashed line $S = 1$ at the break-even point (dot), and levels off at $t_{\text{ref}}/t_{\text{sur}}$ where that ratio is known. Teal: single-layer flow surrogates (M3PI-DeepONet of lecture 2 and In-PI-MGN). Slate: offline surrogates of coupled solvers (the polynomial chaos expansion of the PFA-100 model and the thrombin-threshold network). Ochre: the fibrin network inside a finite-element material routine, with costs in seconds. The grey band is a toy surrogate trained on $n$ runs whose predictions cost a thousandth of a run. *Try:* switch the In-PI-MGN cost between training only and training with data generation, and move $n$ to see that the break-even point never falls below it. Simplified and ours: where a paper gives no fitting or prediction time, the curve ignores it, so the break-even points of the slate curves are lower bounds, and M3PI’s offline cost assumes one 12-hour solver cycle per training case (lecture 2, §9).

### In practice

- Before building an offline surrogate of a coupled model, count the predictions it will serve. The number of training runs is a floor for that count, not a detail of the method.
- State whose accuracy is reported. In both studies of Bouchnita and colleagues the reference is the solver, and the solver is calibrated in vitro or in mice.
- Ask whether a simpler model would do. A three-level decision tree reached over 90% on the thrombin-threshold data, and the uncertainty study used a polynomial expansion, not a network.

## 5. Pipelines from images and simulations to outcomes

**In short.** The most common way to join the patient to the physics is a chain: image, simulated device, simulated flow, a few numbers computed from the flow, and a prediction of the outcome. The learned part, when there is one, is usually the last step. Some chains have no learned part at all, and the ones that do are only as good as their small test sets and their simulated labels allow.

### Flow-diverter outcome classifiers

A flow diverter is a fine-mesh stent placed across the neck of an intracranial aneurysm. It slows the flow into the sac, and in most patients the sac clots and closes over months. Lecture 6 (§5) covered the device and its simulation. Paliwal and colleagues ask whether simulation and machine learning can predict which aneurysms will not close (Paliwal et al. 2018). Eighty-four FD-treated sidewall aneurysms in 80 patients were retrospectively collected. [Paliwal et al. 2018, Methods] For each, we modeled FD deployment using a fast virtual stenting algorithm and hemodynamics using image-based CFD [Paliwal et al. 2018, Methods], and sixteen morphological, hemodynamic and FD-based parameters were calculated for each aneurysm. [Paliwal et al. 2018, Methods] The pipeline runs from the patient’s images (layer 5) through virtual stenting and computational fluid dynamics (CFD) (layer 4) to features and a classifier back at layer 5. Nothing returns from the classifier to the simulation, and no clot is modelled: the outcome is learned from the flow features directly.

Several classifiers were trained, and the reported numbers need care. The best-known figure is an AUC from training: among all-parameter models, NN (AUC=0.967) performed the best during training [Paliwal et al. 2018, Results]. The test set was small: testing cohort (n=20) consisted of 15 occluded and 5 residual aneurysms [Paliwal et al. 2018, Results]. On it the classifiers reached test accuracies with LR, L-SVM, and K-NN having 85% and G-SVM and NN having 90% prediction accuracies [Paliwal et al. 2018, Model Accuracy on the Testing Cohort]. The majority-class baseline is $15/20 = 75\%$. The network’s 90% is two errors: the most accurate NN model had 2 incorrect predictions, where 1 residual IA was predicted as occluded and 1 occluded IA predicted as residual. [Paliwal et al. 2018, Model Accuracy on the Testing Cohort, ‘Table 3’] So the best classifier found four of the five residual aneurysms. With five such cases, one more or one fewer changes that rate by 20 percentage points. The authors name the limits: they used an assumed inlet flow waveform because patient-specific waveforms were not available [Paliwal et al. 2018, Limitations], and our sample-size is small and limited to a single center [Paliwal et al. 2018, Limitations].

### FD-PASS: a coupled pipeline without a learned classifier

The FD-PASS in silico trial (lecture 6, §5) is also a chain from patient images through a virtual device to flow, but its last step is a rule, not a classifier. It models the treatment of intracranial aneurysms in 164 virtual patients with 82 distinct anatomies with a flow-diverting [Sarrami-Foroushani et al. 2021 (FD-PASS), In-silico trial of intracranial flow diverters replicates and expands insights from conve…] stent (Sarrami-Foroushani et al. 2021 (FD-PASS)), and counts a virtual patient as treated when the aneurysm’s mean velocity falls by more than a fixed fraction. The learned element is upstream, in the boundary conditions: normotensive ICA flow waveforms were taken as the mean of a virtual population of waveforms generated by a Gaussian process model (GPM) [Sarrami-Foroushani et al. 2021 (FD-PASS), Methods]. In a few virtual patients the trial also ran a clot model: we simulated post-flow diversion clot formation in our virtual patients with ICA aneurysms [Sarrami-Foroushani et al. 2021 (FD-PASS), PED failure in large/giant and high aspect ratio aneurysms], which adds layer 3 to the chain. The authors are explicit that FD-PASS did not aim to devise or validate a predictive surrogate endpoint [Sarrami-Foroushani et al. 2021 (FD-PASS), Discussion]. On Figure 1 FD-PASS sits in the row of frameworks without a learned component, because the Gaussian process supplies an input and plays no part in the coupling.

### A pump classifier trained on simulated risk

Lecture 7 (§3) described Blum and Neidlin’s classifier for rotary blood pumps (Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps)). Its parent is a coupled model: the model couples steady-state CFD with several scalar transport equations that describe the mechanical and biochemical activation of platelets. [Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps), Section 2.1 Reference thrombosis model] That coupling is one-way. The parent paper uses an uncoupled approach by first determining the velocity field [Blum et al. 2022, Accelerated Thrombosis Model], and the formation of a clot and its influence on the velocity field is excluded [Blum et al. 2022, Discussion]. The classifier is a logistic regression (LR) model combined with a structured feature-selection pipeline [Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps), Abstract], and its labels come from the parent model: the thrombosis-model outputs were used as ground-truth labels for the machine-learning framework [Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps), Section 2.1 Reference thrombosis model]. So the classifier learns which flow features predict a simulated platelet-activation threshold. It is an offline surrogate of part of a one-way pipeline, joining flow features (layer 4) to platelet activation (layer 2, as concentrations) for a device (layer 5).

The authors report that despite training on a single axial pump operating point, the model predicts plausible thrombosis-prone regions [Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps), Abstract] in a second pump, and describe this as preliminary transferability when applied to a centrifugal pump [Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps), 4. Discussion]. “Plausible” is the right word: the second pump has no labels, and in the first an important limitation of the present analysis is the reliance on threshold-based training labels, which do not represent experimentally verified thrombus locations [Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps), 4. Discussion].

### Coupling without learning

Not every framework that joins layers uses a learned model, and several of the best-documented do not. MuFi (lecture 5, §2) joins vessel flow to the coagulation cascade by a reduction: it replaces a high-fidelity system of N PDEs representing the coagulation cascade of N chemical species by N ODEs and p PDEs governing the residence time statistical moments. [Guerrero-Hurtado et al. 2023, Abstract] The pump model above joins flow and platelet activation with transport equations. FD-PASS joins imaging, device, flow, and clot with a velocity threshold. The thrombin-threshold study of §4 found that a three-level decision tree nearly matched its network. In each case the link between layers is a physical model or a simple rule, and a learned model would need to beat it, not just reproduce it.

### In practice

- Report test results, with the size and class balance of the test set, and the majority-class baseline. A training AUC says how well the model fits, not how well it predicts.
- When the labels come from a simulation, the classifier is a surrogate of that simulation. Its accuracy is bounded by the simulation’s, which needs its own validation against outcomes.
- A classifier at the end of a pipeline sees only the features it is given. Paliwal and colleagues’ features come from a flow simulated with an assumed inflow, so errors in the inflow pass into the features unseen.

## 6. Missing joints in the set of papers

**In short.** Among the frameworks read in this series, none joins all five layers, only one puts a learned model inside a loop that runs across layers in both directions, and none passes a learned law for clot stiffness or breakup to a flow solver. These are statements about the papers read here. Other work may fill some of the gaps, and a gap is a research question only if filling it would change a prediction someone needs.

The joints view of Figure 1 shows, for each pair of layers, the strongest kind of coupling with a learned part found in the papers read. Five gaps stand out. Each is stated for this reading only.

**No framework joins all five layers.** The widest is the PFA-100 model of §4, which spans biochemistry, platelets, clot, and flow inside one solver, with a polynomial surrogate outside it. The patient enters only through parameter distributions compared with a clinical cohort. Pipelines that start from patient images (§5) reach flow and, in the FD-PASS in silico trial, a clot model, but not biochemistry or individual cells.

**One learned component in a two-way runtime loop.** Shankar and colleagues’ donor networks (§3) are the only learned models read that compute physics inside a simulation where the layers change each other during the run. AI-aided multiple time stepping (AI-MTS) has a learned controller in a coupled run but computes no physical quantity with it. The platelet DeepONet is designed for this place but has not been put in it. The donor networks are also the only link read from individual measured data to layer 2. That link runs through in vitro platelet assays, not clinical outcomes.

**No learned clot material law exchanged with flow.** Clot material enters every coupled flow model read as a permeability or a deposited volume fraction that slows the flow (§4), and in one 2D physics-informed network as a phase field with an inferred permeability and modulus (§3). The learned constitutive laws of lecture 4 and the fibrin network of §3 describe stiffness, but none of them is called by a flow solver, and none describes contraction or embolisation. A clot that deforms, stiffens, or breaks under the flow it obstructs is therefore not modelled with a learned law in any framework read.

**Clot material to patient only without a learned part.** The pair 3–5 is joined only by FD-PASS, through a rule-based clot model in a few virtual patients. No learned model read predicts a clinical outcome from simulated clot properties.

**Uncertainty across layers in one study.** The PFA-100 study propagates parameter uncertainty through a coupled solver with a polynomial expansion (§4). No study read reports how the error of a learned component propagates through a coupled run, at runtime or offline. Lecture 5 (§6) noted the same absence in the coupling papers it read.

### Where no learned model is needed

A gap in Figure 1 is not by itself a reason to fill it with a learned model. Several joins in the series work well with physics or simple statistics: the residence-time reduction of MuFi (lecture 5, §2), the transport equations of the pump model, the velocity-reduction rule of FD-PASS, and, inside one study, a three-level decision tree that came within a few points of a neural network (§4). Two conditions make a learned model worth its offline cost at a joint. The solver at the joint must be the bottleneck of the coupled run, and the joint must be queried more often than the training runs needed to build it (§4). Where both hold, the embedded sub-model of §3 is the form with the most evidence behind it. Where neither holds, the solver is cheaper and better understood.

**Research note: scope of the gap statements.** The statements cover the frameworks read in this series (lectures 1 to 9) and the full texts available to us. Some works described in the literature as coupled frameworks were not available as texts and are not counted (see the trail). A few joints are absent because the series did not set out to read them: pharmacokinetic models joined to the cascade, and models of venous valves joined to deep-vein flow, are examples. The gap list is therefore a list of research questions to check against a wider search, not a finding about the field.

## 7. Evidence for the claims of this lecture

**In short.** Every framework in this lecture was checked against its own paper. The table lists what each one joins, what the learned part does, what it was tested against, and its main limit. The map of layers and roles, the three kinds of coupling, and the bound on the break-even point are this lecture’s constructions.

“Reference” is what the reported accuracy is measured against. “Ours” marks arithmetic or classification done in this lecture.

| Framework | Layers joined | Learned part and role | Kind | Reference and result | Main limits |
|:---|:---|:---|:---|:---|:---|
| Shankar et al. 2022, 2025 | 1 (partly), 2, 4 | donor-specific networks for platelet signalling, embedded | runtime, flow updated quasi-statically | 10 donors, two geometries, 6 minutes simulated | vessel 0.12 mm wide; reduced thrombin model; no run time stated; no systemic feedback |
| AI-MTS (Zhu et al. 2022; Han et al. 2022) | 2, plasma flow at cell scale | network choosing the time step, controller | runtime | 0.7% and 1.2% deviation from fixed stepping; 194× and 282× (preprint), 500× (companion paper) | channel about 21 µm high; one second of physical time would take years (ours) |
| Platelet DeepONet (Laudato et al. 2025) | 2, proposed to 4 | operator of one platelet, surrogate | proposed | displacement errors below 4% in range | coupling to CFD not built |
| Leng et al. 2021 | 3 (two scales) | network replacing a fibre-network simulation, embedded | runtime, within one layer | relative error 13% ($\Psi_1$), about 170% ($\Psi_2$, near zero); stable FE runs | isotropic, incompressible, plane-stress training; no flow |
| Yin et al. 2020 | 3, 4 | one physics-informed network for both | joint fit | synthetic data | 2D |
| Bouchnita et al. 2023, thrombin thresholds | 1, 3 (permeability), 4 | network on 7,675 solver runs, surrogate | offline | 94% test accuracy against the 2D model; tree depth 3 above 90%, boosted trees above 95% | in vitro calibration; no platelets; no partial occlusion |
| Bouchnita et al. 2023, COVID-19 risk | 1, 5 (model parameters) | SVM and network on 3,000 runs of a 1D model, outcome prediction | offline | 94% and 95% against the model’s own risk classes | mouse data; flow as a fitted removal rate; not for clinical use |
| Méndez Rojano et al. 2021 | 1, 2 (partly), 3 (partly), 4 | polynomial chaos on 120 to 125 runs, uncertainty wrapper | offline | leave-one-out error under 20% (occlusion, one step 30%) and under 10% (volume); 300,000 virtual closure times against 77 patients | parametric uncertainty only; no red cells or fibrin |
| Paliwal et al. 2018 | 5, 4 | classifiers on 16 simulated and measured features, outcome prediction | pipeline | test accuracy 85% to 90% on 20 aneurysms (baseline 75%); AUC 0.967 is training | single centre; assumed inflow |
| Blum and Neidlin 2025 | 4, 2 (partly), 5 | logistic regression on flow features, outcome prediction | pipeline, offline | labels from a one-way platelet activation model | one pump, one operating point; transfer “plausible”, “preliminary” |
| FD-PASS (Sarrami-Foroushani et al. 2021) | 5, 4, 3 | none in the coupling; Gaussian-process inflow | pipeline | trial rates (lecture 6, §5) | endpoint not validated |
| MuFi (Guerrero-Hurtado et al. 2023) | 1, 4 | none | runtime, one-way | high-fidelity model (lecture 5, §2) | no clot feedback on flow |
| Break-even bound $N^* > n$ | — | — | — | ours, from lecture 2’s formula | lower bounds where fitting time is not stated |
| In-PI-MGN break-even 20 or about 71 | — | — | — | 20 stated by the authors (training only); 71 ours with 70 h | single-layer flow surrogate |

## 8. Summary and defaults

**In short.** Coupling means that one layer’s output is another layer’s input. Most learned models in thrombosis do not couple anything: they speed up flow or read outcomes from patient data. Where they do join layers, they usually do it from outside a solver, either as a surrogate trained on its runs or as a classifier at the end of a pipeline. One framework read runs a learned model inside a two-way loop across layers.

The lecture’s findings, in the order of its sections:

1.  **Coupling and acceleration.** A surrogate of one layer is fast, not coupled. Three kinds of coupling recur: runtime (models exchange during the run), offline (a learned model fitted to a coupled solver), and sequential pipeline (each stage runs once). Two edge cases are a network that bridges two scales of one layer and a single network carrying the equations of two layers.
2.  **Roles and the map.** Nine roles describe what a learned component does. In the series’ reading, single-layer learned models cluster at vessel flow (15 of 23 placed) and the patient (5), with none at cells.
3.  **Runtime.** Shankar and colleagues’ donor networks are the one learned component read that computes physics inside a two-way coupled run across layers, in vessels 0.12 mm wide over 6 minutes. AI-aided multiple time stepping (AI-MTS) uses a network as a time-step controller. The platelet DeepONet is designed for coupling but not yet coupled. Leng and colleagues’ fibrin network runs inside a finite-element solver, within layer 3.
4.  **Offline.** Bouchnita and colleagues train classifiers on 7,675 runs of a 2D flow–coagulation model (94% against the model) and on 3,000 runs of a 1D model. Méndez Rojano and colleagues fit a polynomial expansion to 125 runs and use it for 300,000 virtual patients. An offline surrogate trained on $n$ solver runs breaks even only after more than $n$ predictions (ours).
5.  **Pipelines.** Paliwal and colleagues’ classifiers reach 85% to 90% on 20 test aneurysms against a 75% baseline. The FD-PASS in silico trial joins imaging, device, flow, and clot without a learned classifier. The pump classifier learns a simulated label.
6.  **Gaps.** In the papers read, no framework joins all five layers, no learned clot material law is exchanged with flow, the pair clot material–patient is joined only without a learned part, and error propagation through a coupled run with a learned component is not reported.

Defaults for reading or building a coupled framework:

- Name the layers joined, the kind of coupling, and the role of the learned part before reading any accuracy.
- For an offline surrogate, compare the number of predictions it will serve with the number of solver runs used to train it.
- For a classifier, ask for test results, the test set’s size and class balance, and the source of the labels.
- For a learned component inside a coupled run, ask whether its training range covers the inputs the run produces, and how its error is checked at the joint.
- Consider whether a physical reduction or a simple rule would do the same job.

## 9. Open questions

- **Error at the joint.** When a learned sub-model runs inside a coupled simulation, how does its error grow or shrink through the feedback loop? None of the runtime frameworks read measures this.
- **Training range in a coupled run.** The inputs a sub-model sees are produced by the other models during the run. Can the range be bounded before the run, or must the sub-model detect inputs outside it and fall back to the solver?
- **Learned clot laws in flow.** Would a learned law for clot stiffness, contraction, or embolisation change the predictions of a coupled flow model enough to justify the offline cost, and which data would train it?
- **Cells at patient scale.** Donor-specific platelet networks bring individual data into layer 2 in vessels 0.12 mm wide. What would it take to carry that information to a vessel-scale or device-scale simulation?
- **Uncertainty across learned couplings.** The one study read that propagates uncertainty through a coupled model uses a polynomial expansion. How should uncertainty be carried through a coupled framework whose joints are themselves learned?
- **When is a gap worth filling?** For which clinical or device questions would joining two layers that are now joined only by a rule, or not at all, change the decision?

## 10. Check yourself

1.  A neural operator predicts the velocity field in an aneurysm 1,000 times faster than computational fluid dynamics (CFD). Does it couple layers? What would it need to do to couple them?
2.  Name the three kinds of coupling used in this lecture, with one framework read for each.
3.  In Shankar and colleagues’ framework, what crosses from the flow solver to the platelet network, and what crosses back?
4.  Why is AI-aided multiple time stepping (AI-MTS) placed in the controller row of Figure 1 and not in the surrogate row?
5.  Leng and colleagues’ network runs inside a finite-element solver. Why does the lecture not count it as coupling two layers?
6.  A surrogate is trained on 125 runs of a solver. What is the smallest number of predictions after which it can have saved time? What is the largest possible speed-up after 300,000 predictions if its own fitting and prediction cost nothing?
7.  A classifier reaches 90% test accuracy on 20 aneurysms, of which 15 occluded. What is the majority-class baseline, and how many residual aneurysms could the classifier have missed?
8.  Which pair of layers is joined in the papers read only by a framework without a learned component, and by which framework?

**Answers.**

1.  No. It is a surrogate of layer 4 alone. It would couple layers if its output were passed to a model of another layer (for example shear to a platelet model) or if it took another layer’s output as input (for example a clot geometry that changes during the run).
2.  Runtime: Shankar et al. Offline: Bouchnita et al. or Méndez Rojano et al. Sequential pipeline: Paliwal et al.
3.  Flow to platelets: the local shear rate (to the adhesion rates) and, through the finite-volume module, the agonist concentrations that the network reads. Back: the growing aggregate changes the boundary of the flow, updated quasi-statically.
4.  Its network chooses the time step of each subsystem and computes no physical quantity. The physics is computed by the particle simulator.
5.  Both sides of the joint are layer 3: the fibre network and the continuum gel are two scales of the clot material. No flow acts on the gel.
6.  More than 125, since $N^* \ge n\, t_{\text{ref}}/(t_{\text{ref}} - t_{\text{sur}})$. At most $300{,}000/125 = 2{,}400$.
7.  75%. With 90% accuracy the classifier made 2 errors, so it missed at most 2 of the 5 residual aneurysms. Paliwal and colleagues’ network missed 1.
8.  Clot material and patient (3–5), by the FD-PASS in silico trial through its clot model in a few virtual patients.

## References

- Blum and Neidlin 2025 (thrombosis risk in rotary blood pumps). Machine Learning Framework for Thrombosis Risk Prediction in Rotary Blood Pumps. https://arxiv.org/abs/2512.15761
- Blum et al. 2022. An Accelerated Thrombosis Model for Computational Fluid Dynamics Simulations in Rotary Blood Pumps. https://doi.org/10.1007/s13239-021-00606-y
- Bouchnita et al. 2023 (COVID-19 thromboembolism risk). Combining Computational Modelling and Machine Learning to Identify COVID-19 Patients with a High Thromboembolism Risk. https://www.mdpi.com/2227-7390/11/2/289
- Bouchnita et al. 2023 (thrombin generation thresholds under flow). Thrombin Generation Thresholds for Coagulation Initiation under Flow. https://www.mdpi.com/2075-1680/12/9/873/pdf?version=1694507550
- Guerrero-Hurtado et al. 2023. Efficient multi-fidelity computation of blood coagulation under flow. https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1011583&type=printable
- Han et al. 2022 (100 million particles, J Supercomputing). Scalable multiscale modeling of platelets with 100 million particles. https://www.osti.gov/servlets/purl/1876268
- Lannelongue et al. 2026 (physics-constrained GNN for aneurysm hemodynamics). Physics constrained graph neural network for real time prediction of intracranial aneurysm hemodynamics. https://pmc.ncbi.nlm.nih.gov/articles/PMC12987941/
- Laudato 2025 (capillary numbers). A Neural-Operator Surrogate for Platelet Deformation Across Capillary Numbers. https://arxiv.org/abs/2506.20341
- Leng et al. 2021 (neural network for fibrin gel mechanics). Predicting the Mechanical Properties of Biopolymer Gels Using Neural Networks Trained on Discrete Fiber Network Data. https://arxiv.org/abs/2101.11712
- Méndez Rojano et al. 2021. Uncertainty quantification of a thrombosis model considering the clotting assay PFA-100. https://arxiv.org/abs/2107.00578
- Paliwal et al. 2018. Outcome prediction of intracranial aneurysm treatment by flow diverters using machine learning. https://pmc.ncbi.nlm.nih.gov/articles/PMC6421840/
- Qian et al. 2024 (Coagulo-Net). Coagulo-Net: Enhancing the Mathematical Modeling of Blood Coagulation using Physics-Informed Neural Networks. https://pmc.ncbi.nlm.nih.gov/articles/PMC11578045/
- Sarrami-Foroushani et al. 2021 (FD-PASS). In-silico trial of intracranial flow diverters replicates and expands insights from conventional clinical trials. https://www.nature.com/articles/s41467-021-23998-w.pdf
- Shankar et al. 2022. A three-dimensional multiscale model for the prediction of thrombus growth under flow with single-platelet resolution. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1009850
- Shankar, Sinno and Diamond 2025. Multiscale simulations that incorporate patient-specific neural network models of platelet calcium signaling predict diverse thrombotic outcomes under flow. https://pmc.ncbi.nlm.nih.gov/articles/PMC12080932/
- Yin et al. 2020 (thrombus material properties with PINNs). Non-invasive Inference of Thrombus Material Properties with Physics-informed Neural Networks. https://arxiv.org/abs/2005.11380
- Zhu et al. 2022 (AI-aided multiscale clot model, preprint). AI-aided multiscale modeling of physiologically-significant blood clots. https://arxiv.org/abs/2205.14121
