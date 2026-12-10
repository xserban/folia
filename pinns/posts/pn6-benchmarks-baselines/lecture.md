# Benchmarks, baselines, and the evidence for speedups

Source: https://xserban.github.io/folia/pinns/posts/pn6-benchmarks-baselines/ · Version 0.16 (2026-12-10) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Koohy et al. 2026, Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 55 minutes at the default depth. Hover to see the passage they rest on. This lecture builds on pn2 and pn3.*

## Introduction

Papers on physics-informed networks, neural operators, and PDE foundation models often report that a learned model is orders of magnitude faster than a numerical solver, or that it beats the published baselines of a benchmark. Such a sentence is a claim about a comparison, and a comparison has two sides: the learned model and what it is compared with. This lecture asks what a reported speedup or benchmark win shows, and which protocol would make it convincing.

**Overview.** The lecture answers in five steps.

1.  *Benchmarks and metrics.* What the common benchmark suites fix, and how the choice of error metric changes what “better” means (§1).
2.  *Classical baselines.* Two rules for a fair comparison with a numerical solver, how often published work breaks them, and the evidence that the literature reports positive results far more often than negative ones (§2, §3).
3.  *Learned baselines.* How stable published neural baselines are when they are tuned lightly under the same compute budget (§4).
4.  *Full cost.* What a surrogate costs once data generation, training, and the search over settings are counted, and after how many queries it pays for itself (§5). How to choose and verify the classical solver it should be compared with (§6).
5.  *Protocol.* A checklist that turns a speedup into evidence, applied to the use case of this lecture (§7).

The lecture ends with the evidence behind each claim (§8), defaults (§9), and open questions (§10). The cost accounting is for point estimates. The cost of uncertainty is discussed in pn5 with the methods themselves, and it enters here only as a cost item in the break-even of §5: an ensemble multiplies the training cost, and a calibration set adds solves. Uncertainty methods are not compared with each other here.

Every section returns to the same two objects: a published neural operator for heart-valve mechanics that reports both its one-time and its per-query costs, and a minimal version of its cost accounting, small enough to compute every number by hand.

### Use case: a neural operator for heart-valve mechanics

The running case is the physics-conditioned neural operator (PCNO) of Koohy et al. (Koohy et al. 2026). It is a transformer-based neural operator that predicts leaflet displacement, strain, and stress fields, conditioned on systolic blood pressure and tissue properties [Koohy et al. 2026, Abstract].

- **Clinical question.** Mitral and tricuspid regurgitation are common, and finite element (FE) analysis is slow to repeat across the many loading and tissue-property values of interest, which for a given valve are not known in advance [Koohy et al. 2026, Abstract]. Leaflet stress and strain cannot be measured in vivo by current clinical imaging [Koohy et al. 2026, Introduction], so they come from simulation. For a patient, leaflet material parameters could be estimated through inverse calibration [Koohy et al. 2026, Toward Clinical Translation], and the operator is offered as the fast forward model inside it, where its low per-query cost allows many candidate parameter sets to be evaluated without repeating full FE simulations [Koohy et al. 2026, Toward Clinical Translation].
- **Data.** Synthetic only. The base dataset comprises 331,777 simulations spanning 11 mitral and 11 tricuspid valve geometries [Koohy et al. 2026, Problem Setup and Evaluation Framework]: one geometry per valve type on fine meshes of 11,917 and 12,436 nodes [Koohy et al. 2026, Problem Setup and Evaluation Framework], and the other ten per type on coarse meshes of 1,029 nodes [Koohy et al. 2026, Problem Setup and Evaluation Framework]. A diseased dataset adds 41,052 simulations of three mitral pathologies [Koohy et al. 2026, Problem Setup and Evaluation Framework].
- **Model.** Valve closure was simulated as a dynamic problem in the open-source FE software FEBio [Koohy et al. 2026, Atrioventricular Valve Datasets], with the leaflets as an isotropic hyperelastic material whose Lee–Sacks parameters set the stiffness. In a patient the Lee–Sacks parameters are obtained by inverse estimation [Koohy et al. 2026, Problem Setup and Evaluation Framework].
- **Method.** The operator maps the reference geometry and four conditioning numbers (pressure and three material parameters) to the fields in one forward pass. The governing equations enter only through the FE solutions on which it is trained [Koohy et al. 2026, Introduction], and training runs for 200,000 optimisation steps [Koohy et al. 2026, Training Details].
- **Results.** Throughout, FE solutions serve as the ground truth, and all reported accuracy is relative to them [Koohy et al. 2026, Introduction]. When pressure and all material parameters lie outside the training range, the displacement, strain, and stress errors are 4.48%, 10.11%, and 11.56% [Koohy et al. 2026, Table 1]. Per query, FE required a mean of 13.59 s on the coarse mesh against 6.01 ms for the operator, and 847.98 s on the fine mesh against 53.38–55.57 ms [Koohy et al. 2026, Computational Cost].
- **What the accounting includes.** The paper reports the one-time cost beside the per-query cost: the full base and diseased datasets required 18,619 and 2,691 hours of FE run time, and training required 12.29 hours on a single GPU [Koohy et al. 2026, Computational Cost], and for the joint generalisation setting the training splits required 5,028 hours on the base dataset and 817 hours on the diseased dataset [Koohy et al. 2026, Computational Cost]. It states that the per-query figures describe the cost of each pipeline as deployed rather than an algorithmic comparison [Koohy et al. 2026, Computational Cost], and it concludes that the one-time cost is fully amortised after roughly as many queries as the model has training examples [Koohy et al. 2026, Computational Cost].
- **What it does not include.** Six items, each returned to below. (1) An FE run coarsened to the operator’s accuracy: FE is the ground truth, so no such baseline exists (§2, §6). (2) An argument that this FE configuration is the most efficient classical option, and a comparison on matched hardware (§2, §6). (3) The model-size runs, timed in a supplementary table but not added to the cost table, and the untimed ablations (§5). (4) That each model is trained only on its own training split [Koohy et al. 2026, Computational Cost], so every setting pays its own training (§5). (5) Geometry generation and meshing. (6) An explicit break-even number (§5).
- **Limits.** Synthetic valves with noise-free input and output fields [Koohy et al. 2026, Limitations], geometries produced by perturbing a single reference anatomy per valve type [Koohy et al. 2026, Limitations], and no geometry held out [Koohy et al. 2026, Problem Setup and Evaluation Framework]. Accuracy is agreement with the FE solver, not with in vivo measurement [Koohy et al. 2026, Discussion].

The case touches every question of the lecture: a metric with a trimming rule (§1), an FE baseline that is the ground truth and runs on different hardware (§2, §6), careful reporting (§3), graph baselines matched in training time and in size (§4), and a full cost table from which the break-even can be recomputed (§5).

### Toy problem: the break-even of a valve-tissue calibration

The toy is the anchor’s cost section in round numbers. A clinic wants to calibrate the leaflet stiffness of each patient’s valve by fitting the FE model to images, which takes $m = 500$ forward solves per patient. One FE solve takes 800 s. A surrogate would be trained on $N = 10{,}000$ such solves, trained once for 12 h, after a search over settings that costs four further training runs, and then answers a query in 0.05 s. Its error against FE is 1% in displacement, and a coarser FE mesh reaches the same 1% in 80 s. All numbers are illustrative and ours, chosen in the anchor’s orders of magnitude, and every number below is computed in `js/math/pn6.js`.

The per-query speedup is $800/0.05 = 16{,}000$. The question of §5 is how many patients the clinic must calibrate before the surrogate, with every cost counted, has used less computer time than running FE for every query. The answer is about 21 patients against the fine mesh and about 206 against the coarse mesh that reaches the same accuracy, while dividing the training time alone by the FE time gives 54 queries, not even one patient.

**Place in the series.** The series follows one patient-specific question: estimate vessel wall stiffness and the unmeasured pressure from non-invasive data, for many patients, with a stated uncertainty. pn1 set up the inverse problem for one patient and showed what a small residual does not certify, pn2 amortised it over many patients with one trained operator, pn3 explained why training stalls, pn4 added constraints such as mass conservation, and pn5 asked how uncertain the answer is. This lecture adds the last layer: what the speedup of pn2’s operator costs, and whether the whole pipeline (data, training, tuning, inference) beats a classical solver over the number of patients and calibration queries a clinic needs. The anchor is the same question for heart valves in place of arteries: tissue stiffness parameters are the inputs, and the operator is the forward model of a calibration per patient.

**Cardiac calibration workloads.** Cardiac digital twins are calibrated per patient by running a forward model many times. A cardiac electrophysiology surrogate motivates its speedup by noting that parameter calibration may require tens of thousands of simulations [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency]. A whole-heart surrogate built from 405 electromechanical simulations ran sensitivity analysis and parameter estimation in a pipeline that would take 508.5 years with the full model [Salvador et al. 2023, Table 4] against 108 days with the surrogate, data generation included [Salvador et al. 2023, Table 4]. Whether a surrogate is worth building is therefore a question about the number of queries the clinical workflow needs, the cost of the data, and the cheapest classical solver that reaches the required accuracy.

**Related lectures.** The PINN as one kind of surrogate, and its head-to-head comparisons with the finite element method, are in pn1 (§7). Neural operators and what a forward pass costs are in pn2, the cost of training in pn3, and uncertainty in pn5. The scaling and sample-efficiency claims of PDE foundation models are in fm1, which links back here for the accounting rule. The thrombosis lectures read speedup claims the same way: t2 (§9) tabulates thrombosis speedups by what is timed and what is excluded, and t5 (§2) predicts and measures the speedup of a reduced model inside a classical pipeline.

## Background: benchmarks, baselines, surrogates, and verification

**In short.** A benchmark is a fixed set of tasks, data, and error measures on which methods are compared. A baseline is the method a new one is compared with: a classical solver or another learned model. A surrogate is a learned model that stands in for a solver, and a query is one evaluation of it for one set of inputs. Classical solvers can be made faster by using a coarser mesh, at the price of a larger error, so “how fast” only means something together with “how accurate”. Before any comparison, the classical answer used as the reference has to be checked: is the equation solved accurately enough on this mesh?

This section collects the terms the rest of the lecture uses. Readers who work with numerical solvers and learned surrogates can go to §1.

### Benchmark, baseline, surrogate, and query

A *benchmark* fixes a set of tasks, the data for each task with its split into training, validation, and test sets, and the metrics by which predictions are scored. A *baseline* is the method a new one is compared with. In this lecture it is either a classical solver (a *classical baseline*) or another learned model (a *learned baseline*). A *surrogate* is a learned map from the inputs of a simulation (parameters, boundary conditions, a geometry) to its output, trained on solutions computed by a solver, on the residual of the governing equation (a physics-informed surrogate), or on both. A *query* is one evaluation for one set of inputs. A *many-query workload* needs many evaluations of the same model: calibration of parameters to a patient, sensitivity analysis, design optimisation, or propagation of uncertainty.

### Discretisation error, refinement, and the trade-off

A classical solver replaces the PDE by a discrete problem on a mesh of size $h$. The difference between the discrete and the exact solution is the *discretisation error*. Refining the mesh reduces it, and for a scheme of order of convergence $p$ the error behaves like $C h^p$ for small $h$ (in the asymptotic range) when the exact solution is smooth enough: halving $h$ divides the error by $2^p$, while kinks, contact, or shocks can lower the observed order. The cost grows as $h$ shrinks, roughly as $h^{-d}$ when $d$ counts the dimensions that are refined, including the time steps. For an explicit time-stepping scheme the step must be shorter than about the mesh size divided by the fastest wave or transport speed (the Courant condition), or about the mesh size squared divided by the diffusivity for diffusion terms, so refining the mesh in space also refines it in time. The exponent $d$ also assumes a constant cost per unknown, as for explicit schemes and multigrid. Implicit solvers with direct sparse factorisation, nonlinear iterations whose count grows with the mesh, or contact cost more per unknown as the problem grows, and the exponent is then larger. McGreivy and Hakim put the consequence plainly: standard numerical methods have a basic trade-off between accuracy and efficiency; computing a more accurate approximation takes more time [McGreivy and Hakim 2024, Section 1 Introduction]. A statement that a surrogate is $s$ times faster than a solver is therefore incomplete until it says at which accuracy both were run.

They add a second point about cost. To be useful, a surrogate must reduce the total cost of the downstream work, which includes the cost of generating data and training models, both of which are unaccounted for when comparing speed to standard solvers [McGreivy and Hakim 2024, Section 1 Introduction], so that speed is necessary, but not sufficient [McGreivy and Hakim 2024, Section 1 Introduction].

### Verification and validation

*Verification* asks whether the equations are solved correctly: is the code free of mistakes, and is the discretisation error on the chosen mesh small enough? *Validation* asks whether the equations are the right ones for the physical system, which needs measurements. This lecture needs only verification, because every comparison it discusses uses a classical solution as the reference. If that reference carries a large discretisation error, a surrogate’s “error” against it is partly the solver’s error. Roache’s review of the subject concerns the estimation or banding of the numerical error of a final calculation [Roache 1997, Introduction], and §6 uses his grid convergence index.

### In-distribution and out-of-distribution queries

A query is *in distribution* if its inputs lie in the range covered by the training data, and *out of distribution* otherwise. Lying within the range of each input separately is necessary but not sufficient: in several dimensions, combinations of values never seen together can behave like extrapolation. A classical solver has no training range. Its discretisation error depends on the mesh and on the solution, so it can change with the parameters (a higher pressure may give larger deformations and steeper gradients), but it can be checked again at any parameter value by refining the mesh. It does have operating limits of its own, since nonlinear iterations can fail to converge at extreme loads, and a failed run still costs time. A surrogate’s error usually grows outside the training range, and it can be checked only by running the solver. In the anchor, the displacement error rises from 0.93% in distribution [Koohy et al. 2026, Table 1] to 4.48% [Koohy et al. 2026, Table 1] when pressure and all material parameters lie outside the training range. A speedup measured at one accuracy holds only where that accuracy holds.

### The classical solvers in this lecture

FEBio is an open-source finite element method code for biomechanics, used by the anchor for valve closure. openCARP is an open-source simulator of cardiac electrophysiology, used here with the monodomain model. One-dimensional and lumped (zero-dimensional) blood-flow models are reduced-dimensional models, which keep the physics but drop the three-dimensional flow field. The one-dimensional model keeps pressure and flow along the vessel tree as functions of distance and time. The lumped model keeps one pressure and flow per compartment, as functions of time only. These solvers are defined here only as far as the comparisons need. Their methods belong to a separate series on classical cardiovascular modelling.

## 1. Benchmark suites and their metrics

**In short.** A benchmark suite fixes the tasks, the data, and the score, so that methods can be compared on equal terms. The choice of score can change the verdict. On an arterial pressure trace that varies between 73 and 113 mmHg, a model that predicts a flat line at the mean pressure scores a “normalised error” of 15%, which sounds acceptable, although it has not predicted the waveform at all. A score that measures the error against the variation of the signal instead gives the flat line a score of 1, the value of a trivial guess. The heart-valve operator makes its own metric choices: it averages the error over field components, leaves out the worst 1% of cases in the main tables, and reports separately the clinical measures that a small field error does not guarantee.

### What a suite fixes

The suites used for PDE surrogates differ in which part of the comparison they fix.

- **PDEBench** is a benchmark suite of time-dependent simulation tasks based on PDEs [Takamoto et al. 2022, Abstract] with code and data to benchmark new models against both classical numerical simulations and machine learning baselines [Takamoto et al. 2022, Abstract], the latter being FNO, U-Net, PINN, and a gradient-based inverse method [Takamoto et al. 2022, Abstract]. It argues that computing the RMSE on test data falls short of capturing important optimisation criteria in scientific ML [Takamoto et al. 2022, Section 3.3 Overview of Metrics] and adds RMSE of the conserved value, RMSE at boundaries, and RMSE in Fourier space in low, middle, and high frequency bands [Takamoto et al. 2022, Appendix B Detailed metrics description].
- **PDEArena** is a unified PyTorch framework for side-by-side comparisons of PDE operator learning methods [Gupta and Brandstetter 2022, 1. Introduction], built for fluid and Maxwell problems. It reports a one-step loss, the mean-squared error at the next time step [Gupta and Brandstetter 2022, 4. Experiments], and a rollout loss after applying the surrogate 5 times [Gupta and Brandstetter 2022, 4. Experiments].
- **APEBench** provides a differentiable simulation framework employing efficient pseudo-spectral methods, enabling 46 distinct PDEs across 1D, 2D, and 3D [Koehler et al. 2024, Abstract], with an identifier for PDE dynamics that relates to the stability criteria of classical numerical methods [Koehler et al. 2024, Abstract], and it emphasises rollout metrics [Koehler et al. 2024, Abstract]. Its solver is part of the suite, so a classical reference is always at hand.
- **The Well** offers 15TB of data across 16 datasets [Ohana et al. 2024, Abstract]. Its baselines were time-boxed to 12 hours on a single NVIDIA H100 [Ohana et al. 2024, Section 4 Benchmark] and predict the next snapshot from a short history of 4 time-steps [Ohana et al. 2024, Section 4 Benchmark]. §4 returns to them.
- **CFDBench** has four classic CFD problems: lid-driven cavity flow, laminar boundary layer flow in circular tubes, dam flows through steps, and the periodic Kármán vortex street [Luo et al. 2023, Abstract], with 302K frames from 739 cases [Luo et al. 2023, Abstract], and tests generalisation to boundary conditions, fluid properties, and domain shapes that are not seen during training [Luo et al. 2023, Abstract].
- **PINNacle** covers PINN methods specifically: over 20 distinct PDEs [Hao et al. 2023, Abstract] and about 10 PINN methods [Hao et al. 2023, Abstract]. pn1 and pn3 discuss PINN accuracy, so it appears here only as a pointer.

Only two of these suites put a classical solver into the comparison itself: PDEBench, which names classical simulations among its baselines, and APEBench, whose solver is built in. The others compare learned models with each other on data that a solver produced. A suite that scores learned models only against each other cannot by itself show that any of them is faster than a solver at equal accuracy. CFDBench, whose data come from industry-level proprietary software, treats the solver as the accuracy ceiling: numerical methods are likely an upper bound for the performance of the deep learning methods [Luo et al. 2023, Section 1 Introduction]. That is a statement about accuracy, and it leaves the question of speed open.

### The metrics

Write $u$ for the true field on a grid of points, $v$ for the prediction, $\langle\cdot\rangle$ for the mean over the grid, and $\bar u = \langle u\rangle$. Three normalised errors recur.

PDEBench’s normalised RMSE divides the error norm by the norm of the truth: $$
\mathrm{nRMSE} = \frac{\lVert v - u\rVert_2}{\lVert u\rVert_2},
$$ as in its definition [Takamoto et al. 2022, Appendix B Detailed metrics description]. CFDBench’s NMSE is the square of the same ratio, and it is used as the training loss as well [Luo et al. 2023, Section 4.4 Loss Functions]. The anchor’s relative $L^2$ error is the same quantity, computed over all spatial nodes and averaged across output channels [Koohy et al. 2026, Problem Setup and Evaluation Framework].

The Well’s variance-scaled RMSE divides by the variation of the truth around its mean instead: $$
\mathrm{VRMSE}(u, v) = \left(\frac{\langle |u - v|^2\rangle}{\langle |u - \bar u|^2\rangle + \epsilon}\right)^{1/2},
$$ with a small $\epsilon$ in the denominator [Ohana et al. 2024, E.3 Metrics]. Since $\mathrm{VRMSE}(u, \bar u) \approx 1$, a VRMSE above 1 is worse than an accurate estimate of the spatial mean [Ohana et al. 2024, E.3 Metrics]. The authors prefer it because the centred normalisation is more appropriate for non-negative fields such as pressure or density whose mean is often bounded away from zero [Ohana et al. 2024, Section 4 Benchmark], whereas NRMSE, whose denominator is the 2-norm, down-weights errors for these fields even if they have very little variation [Ohana et al. 2024, Section 4 Benchmark]. They add that predicting the spatial mean is not the same as predicting the population mean, but it is a significantly easier task than predicting the spatially varying target [Ohana et al. 2024, E.4 Results].

The third family measures time. A one-step error scores a single prediction from the true previous state. A rollout error feeds the model its own predictions and scores the result after several steps, where errors accumulate.

### A worked example: the flat pressure trace

Take an arterial pressure over one beat, $P(t) = 93 + 20\sin\omega t$ mmHg, sampled uniformly. The mean is 93 mmHg and the root-mean-square variation around it is $20/\sqrt 2 = 14.1$ mmHg. Consider two predictions.

- *Flat at the mean*, $v = 93$. The error has root-mean-square 14.1 mmHg and the truth has root-mean-square $\sqrt{93^2 + 200} = 94.1$ mmHg, so nRMSE $= 14.1/94.1 = 0.150$. VRMSE $= 14.1/14.1 = 1$.
- *Right mean, amplitude 18 instead of 20 mmHg.* The error is $2\sin\omega t$, with root-mean-square 1.41 mmHg. nRMSE $= 0.015$ and VRMSE $= 1.41/14.1 = 0.10$.

An nRMSE of 15% can thus mean that the waveform was not predicted at all. The higher the mean pressure relative to the pulse amplitude, the smaller the nRMSE of the flat line, while its VRMSE stays at 1. The numbers are ours, and Figure 1 lets the mean and the amplitude vary.

**Figure 1.** The same two predictions scored by nRMSE and VRMSE. The arterial pressure (slate) is predicted by a flat line at the mean (magenta) and by a waveform with the right mean and 10% too small an amplitude (teal). The flat line has nRMSE 0.150 and VRMSE 1.00, the second prediction 0.015 and 0.10. *Try:* raise the mean pressure and watch the flat line’s nRMSE fall while its VRMSE stays at 1, then change the predicted amplitude. The waveform is a single sinusoid and all numbers are ours.

### Metric choices in the valve paper

The valve operator scores each of three fields (displacement, strain, stress) by a relative $L^2$ error averaged over tensor components. Two further choices shape the numbers in its tables.

First, all reported errors are computed after excluding the samples whose error lies at or above the 99th percentile of their split [Koohy et al. 2026, Problem Setup and Evaluation Framework], and untrimmed mean errors are reported in Supplementary Table 6 [Koohy et al. 2026, Problem Setup and Evaluation Framework]. The difference is small: in distribution the test displacement error is 0.93% trimmed and 1.02% untrimmed [Koohy et al. 2026, Table S6], and under joint shift 4.48% and 4.68% [Koohy et al. 2026, Table S6]. Reporting both lets a reader check that the trimming does not carry the result.

Second, a small field error does not guarantee small errors in the quantities a clinician reads. The geometric measures of valve function depend on single extreme nodes and on the fitted annular plane, so agreement on the geometric measures is not implied by a low relative $L^2$ error, and the two are reported separately [Koohy et al. 2026, Problem Setup and Evaluation Framework].

## 2. Weak baselines against classical solvers

**In short.** A classical solver can always be made faster by making it less accurate. Comparing a fast but less accurate surrogate with the slow, highly accurate solver that produced its training data therefore says little: by the same logic, the solver is “orders of magnitude faster than itself”. McGreivy and Hakim state two rules for a fair comparison: compare at equal accuracy (or equal runtime), and compare with an efficient classical method. In a systematic review of machine-learning solvers for fluid equations, 60 of the 76 articles that claimed to beat a classical solver broke at least one rule. When the authors reran ten well-known comparisons against a stronger classical method, the classical method won in seven. The heart-valve paper is careful, but its comparison is also against the data-generating solver, on different hardware, and it says so.

### Two rules

McGreivy and Hakim call a baseline weak when its performance is underestimated: underestimating the performance of a baseline is called using a weak baseline [McGreivy and Hakim 2024, Section 2 Weak baselines]. They name two pitfalls.

The first is to compare the efficiency of the (highly accurate) standard solver used to generate the training data to that of the (less accurate) ML-based solver [McGreivy and Hakim 2024, Section 2 Weak baselines]. Because the solver can trade accuracy for runtime, comparing the runtime between two methods with different accuracies could lead to the nonsensical conclusion that a method is orders of magnitude faster than itself [McGreivy and Hakim 2024, Section 2 Weak baselines]. Hence rule 1: make comparisons at either equal accuracy or equal runtime [McGreivy and Hakim 2024, Section 2 Weak baselines]. It is satisfied in one of two ways: reduce the resolution or the number of iterations of the standard solver until the two methods have equal accuracy or equal runtime, or demonstrate that reducing the resolution any further would give worse accuracy than the ML-based solver [McGreivy and Hakim 2024, Section 2 Weak baselines]. This must be done even when the two solutions look qualitatively similar, because a lower resolution baseline will often look qualitatively similar as well [McGreivy and Hakim 2024, Section 2 Weak baselines].

The second pitfall is a slow method. State-of-the-art numerical methods can be orders of magnitude faster than less efficient numerical methods [McGreivy and Hakim 2024, Section 2 Weak baselines], hence rule 2: compare to an efficient numerical method [McGreivy and Hakim 2024, Section 2 Weak baselines]. Which method is efficient depends on the equation. For elliptic equations such as Poisson’s, multigrid solvers are typically state-of-the-art for large problems [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’] (see multigrid). For advection-dominated problems with smooth solutions, pseudo-spectral methods are usually state-of-the-art when applicable, though discontinuous Galerkin methods are also extremely efficient [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’] (see pseudo-spectral method and discontinuous Galerkin method). And first-order methods should not be used as baselines for fluid-related PDEs [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’].

The rules are necessary but not sufficient conditions [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’]. Three further recommendations complete them: be cautious of comparisons between a specialised ML-based solver and a general-purpose library, which are likely to be unfairly biased in favour of the specialised solver [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’], justify why the choice of hardware is fair [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’], and report the number of surrogate evaluations needed to reduce the total computational cost [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’], the break-even of §5. Beyond these they recommend two types of baselines, standard numerical methods and other ML-based solvers [McGreivy and Hakim 2024, Section 5 Discussion], and plots of cost against accuracy, with figure 1a of Kochkov et al. (2021) as a good example [McGreivy and Hakim 2024, Section 5 Discussion].

### How often the rules are broken

The authors searched systematically for articles that use machine learning to solve a fluid-related PDE and compare speed with a standard method. PINNs were excluded because it is already well known that standard numerical methods outperform them on forward problems [McGreivy and Hakim 2024, Section 2 Weak baselines], which pn1 (§7) discusses. They found 82 articles, of which 76 claim to outperform and 4 to underperform a standard numerical method [McGreivy and Hakim 2024, Section 2 Weak baselines]. Of the 76, 60 (79%) break rule 1 or rule 2 and thus compare with a weak baseline [McGreivy and Hakim 2024, Section 2 Weak baselines], 2 may do so, and 14 (18.4%) compare with a strong baseline [McGreivy and Hakim 2024, Section 2 Weak baselines]. They also find that articles with a strong baseline tend to report smaller relative improvements, suggesting that the more impressive the result, the more likely the article used a weak baseline [McGreivy and Hakim 2024, Section 2 Weak baselines].

The verdicts come with reasons. For DeepONet (Lu et al. 2021) on 1D linear advection, the second-order finite-difference reference with 100 points in space and 100 in time was replaced by a discontinuous Galerkin code on 13 cells, and the authors achieved similar accuracy with an order of magnitude lower runtime [McGreivy and Hakim 2024, Supplementary Information].

### Ten comparisons rerun

The strongest evidence is a set of reproductions. The authors reproduce results from ten articles using a stronger baseline [McGreivy and Hakim 2024, Section 2 Weak baselines]. In 9 of 10 cases the stronger baseline is at least two orders of magnitude faster than the weaker one [McGreivy and Hakim 2024, Section 2 Weak baselines], and in 7 of 10 the stronger baseline outperforms the ML-based solver [McGreivy and Hakim 2024, Section 2 Weak baselines]. Four examples from their Table 2 (all ten are drawn in Figure 2):

- The Fourier neural operator on 2D Navier–Stokes: $10^3\times$ faster against a pseudo-spectral $64\times64$ solver becomes $7\times$ faster against a discontinuous Galerkin solver with quadratic basis functions on $7\times7$ elements [McGreivy and Hakim 2024, Table 2].
- DeepONet on 1D advection: $24\times$ faster becomes $10\times$ slower [McGreivy and Hakim 2024, Table 2].
- Learned interpolation for 2D turbulence: $80\times$ faster against a finite volume solver becomes slightly slower against a pseudo-spectral one [McGreivy and Hakim 2024, Table 2].
- Brandstetter et al. (2022) on 1D Burgers’ and wave equations: “much faster” becomes $10^3\times$ slower [McGreivy and Hakim 2024, Table 2].

The third example concerns a paper that followed rule 1 carefully. In Kochkov et al., figure 1a plots accuracy against computational cost for the baseline and the learned solver [Kochkov et al. 2021, Figure 1], and their method is as accurate as baseline solvers with 8–10× finer resolution, resulting in 40–80× speedups [Kochkov et al. 2021, Abstract]. McGreivy and Hakim cite the figure as the model for rule 1. The reproduction changes the outcome through rule 2 alone, by replacing the finite volume baseline with a pseudo-spectral one.

**Figure 2.** Ten published speedups reproduced with a stronger classical baseline (McGreivy and Hakim, Table 2). For each article the claimed speed ratio (magenta) and the reproduced one (teal) are drawn on a log axis; right of the line at 1 the learned solver is faster, left of it slower. Entries without a number in the table (for example “much faster”) are listed with their wording. Kochkov et al.’s reproduced “slightly slower” has no number and is drawn as an open teal marker just left of 1, placed by us. *Try:* hover an article for its PDE and the two classical baselines. Ranges are drawn as bars; the qualitative wording is the paper’s.

### The anchor read through the rules

The valve paper reports per-query times without claiming more than they show. On rule 1: the FE solver is the ground truth, every reported error measures agreement with that solver [Koohy et al. 2026, Discussion], and no FE run at the operator’s error is reported. The 847.98 s of the fine mesh is the cost of the most accurate answer, not of an answer as accurate as the operator’s. On rule 2 and the hardware recommendation: FE solves were run on a CPU cluster with 4 cores per simulation [Koohy et al. 2026, Computational Cost] and the operator was timed on a single RTX A6000 GPU at batch size one [Koohy et al. 2026, Computational Cost] (see GPU). Closure is computed as a dynamic problem. Whether a quasi-static solve, a coarser mesh, or a GPU solver would be faster at the same accuracy is not assessed. The authors say so and describe the figures as the per-query cost of each pipeline as deployed rather than an algorithmic comparison [Koohy et al. 2026, Computational Cost], and they decline to read a scaling law into the difference between meshes (§3).

The toy shows the size of the correction. At the surrogate’s 1% displacement error, it costs 0.05 s against 800 s for the fine FE mesh, a speedup of 16,000. A coarse mesh that reaches the same 1% displacement error takes 80 s (matching on displacement; matching on stress could need a finer mesh), so the speedup at equal accuracy is 1,600, ten times less. Both numbers are ours and illustrative. §6 shows how the 80 s is read off a cost-against-accuracy curve.

## 3. Reporting bias

**In short.** Weak baselines make positive results look larger. Reporting bias makes negative results disappear. In a random sample of articles on machine-learning PDE solvers, 95% of abstracts that mention results mention only positive ones. A natural experiment makes the effect visible: articles that beat a classical solver put that fact in the abstract 80% of the time, while articles on a method known to be slower than classical solvers mention the comparison in the abstract 8% of the time, and anywhere in the article only 12% of the time. The authors call this evidence, not proof. The heart-valve paper is an example of the opposite habit: it reports its untrimmed errors, its hardware mismatch, and the limits of its geometry tests.

### Definitions

Reporting biases is an umbrella term for biases that can arise when the analysis, reporting, or interpretation of research findings are influenced by the nature and direction of results [McGreivy and Hakim 2024, Section 3 Reporting biases]. *Publication bias* means that negative results are not published. *Outcome reporting bias* means that what is published is chosen by its outcome: *selective reporting* shows the experiments that worked, and *outcome switching* replaces the planned measure of success by one that came out better.

### Evidence

Three observations support the claim that reporting bias affects the field.

1.  *Positive abstracts.* In a random sample, of articles whose abstracts mention experimental results, 94.8% (220/232) mention only positive results, 5.2% (12/232) mention both, and 0% (0/232) mention only negative results [McGreivy and Hakim 2024, Section 3 Reporting biases].
2.  *Claims to outperform.* In the systematic review of §2, 76 of 82 articles (93%) claimed to outperform a standard numerical method, while only 4 (5%) claimed to underperform [McGreivy and Hakim 2024, Section 3 Reporting biases]. A close reading finds selective reporting such as reporting the runtime of some PDEs but not others [McGreivy and Hakim 2024, Section 3 Reporting biases].
3.  *A natural experiment.* Sample A includes all 76 articles of the review that claim to outperform a standard solver. Sample B is a random sample of 60 articles that use the PINN method to solve a fluid-related PDE [McGreivy and Hakim 2024, Section 3 Reporting biases], whose authors, as the paper argues in its methods, believe their method is slower than standard solvers. Both samples report accuracy against standard solvers, so without reporting bias both should report efficiency at similar rates. Instead, the share that reports it in the abstract is 80% (61/76) in sample A and 8% (5/60) in sample B [McGreivy and Hakim 2024, Section 3 Reporting biases], and only 12% (7/60) of sample B report it anywhere in the article [McGreivy and Hakim 2024, Section 3 Reporting biases]. In the authors’ words, when articles have a positive result they almost always highlight it, but when they have a negative result they rarely report it [McGreivy and Hakim 2024, Section 3 Reporting biases].

Figure 3 shows where the comparison appears in each sample. Together, weak baselines lead to overly positive results, while reporting biases lead to underreporting of negative results; the result is overoptimism about ML [McGreivy and Hakim 2024, Section 3 Reporting biases].

**Figure 3.** Where the efficiency comparison with a standard solver appears, for 76 articles that claim to beat a solver (sample A) and 60 PINN articles whose authors expect to be slower (sample B). Teal: in the abstract. Ochre: only in the body of the article. Grey: not at all. Sample A has 61 of 76 in the abstract, and the source gives no split of the remainder, which is drawn hatched. Sample B has 5 of 60 in the abstract and 7 of 60 anywhere. *Try:* switch between counts and shares. Data from McGreivy and Hakim, section 3.

### Limits stated by the authors

The paper is explicit about what it does not show. The review considered only forward problems and PDEs related to fluid mechanics [McGreivy and Hakim 2024, Section 4 Limitations], so whether the same holds for inverse problems or solid mechanics, the valve’s field, is open. The authors have evidence, not proof, that reporting biases cause the under-reporting of negative results [McGreivy and Hakim 2024, Section 4 Limitations]. And one panel of their summary figure is an estimate [McGreivy and Hakim 2024, Section 4 Limitations].

#### Causes and remedies (research level)

They trace weak baselines partly to a lack of domain expertise in the ML community, insufficient benchmarking by the numerical analysis community, and little awareness of the difficulty and importance of choosing a strong baseline [McGreivy and Hakim 2024, Section 5 Discussion], and both weak baselines and reporting bias to researcher degrees of freedom, combined with a bias towards positive results [McGreivy and Hakim 2024, Section 5 Discussion]. Researcher degrees of freedom are the many choices (equations, boundary conditions, metrics, which experiments to report) made after results are seen. The proposed remedies are cultural and structural: individuals should commit to eliminating biased reporting, using strong baselines, discussing limitations honestly, and publishing negative results [McGreivy and Hakim 2024, Section 5 Discussion], journals and conferences could allow registered reports [McGreivy and Hakim 2024, Section 5 Discussion], reviewed before the experiments are run, and funding agencies could fund domain scientists to set up challenge problems [McGreivy and Hakim 2024, Section 5 Discussion].

### Reporting practice in the valve paper

The valve paper shows what careful reporting looks like in practice. It gives untrimmed errors beside the trimmed ones (§1). It states that accuracy is agreement with the FE solver rather than with in vivo measurement [Koohy et al. 2026, Discussion]. It says that its graph-baseline comparison does not test geometry generalisation and should not be read as evidence that the operator would keep its advantage on unseen geometries [Koohy et al. 2026, Relation to Other Surrogate Architectures]. And when FE run time rises 62-fold for a roughly 12-fold increase in nodes [Koohy et al. 2026, Computational Cost], it declines to fit a curve: the two mesh groups also differ in geometry and boundary conditions, so the authors do not attribute the FE increase to mesh size alone or fit a scaling law to it [Koohy et al. 2026, Computational Cost].

The paper also states no break-even number. §5 computes one from its tables and shows that dividing the training time alone by one FE solve gives a much smaller number.

## 4. Under-tuned learned baselines

**In short.** A new method is often compared with learned baselines taken from a benchmark’s tables. Those numbers depend on how much effort went into training each baseline. The Well’s authors trained theirs quickly, with a shared configuration and a 12-hour limit, and said so. Pincha et al. tuned one of them, a Fourier neural operator, a little for each task, under the same 12-hour limit and with less input information, and it improved on both published neural-operator baselines on 15 of 17 tasks, sometimes by more than a factor of ten. Seven of their runs were still improving when the clock stopped them, and on one task a 36-hour budget lowered the error by a further factor of 4.7. A published baseline is the result of a protocol, not a property of the architecture. The heart-valve paper compares with two graph networks trained with the same settings as its own, which is fair in one sense but does not show how much tuning each side received.

### The Well’s baselines

The Well’s baselines were set up as a starting point. Baseline models were scaled to approximately 15–20 million parameters [Ohana et al. 2024, E.1 Standard Methodology], trained with AdamW at default weight decay, and the authors performed a coarse learning rate search [Ohana et al. 2024, E.1 Standard Methodology] over five values. All runs were time-limited to 12 hours on a single H100 GPU, which intentionally gave an advantage to faster models [Ohana et al. 2024, E.1 Standard Methodology]. They also stated that these settings were not selected to explore peak performance [Ohana et al. 2024, Section 4 Benchmark].

Pincha et al. observe that these results have subsequently been treated as fully tuned benchmarks, and in some cases interpreted as unconstrained performance baselines [Pincha et al. 2026, Abstract].

### A short search under the same limit

Pincha et al. ran a short non-exhaustive hyperparameter search for the Tucker-factorised Fourier neural operator (TFNO) under the same 12-hour limit, while using only a single input time step instead of the history of up to four used by the published baselines [Pincha et al. 2026, Abstract] (see Fourier neural operator and hyperparameter). They varied seven hyperparameters over a coarse, manually guided grid, evaluating tens of configurations per dataset [Pincha et al. 2026, Section 2.5 Extent of the Hyperparameter Search], and each selected configuration was trained only once, so no variance estimates are available [Pincha et al. 2026, Section 2.5 Extent of the Hyperparameter Search]. Because the published baselines see four frames, the comparison is deliberately unfavourable to the tuned TFNO [Pincha et al. 2026, Section 2.3 Temporal Conditioning Protocol].

Tuning alone reduces the error below both published FNO and TFNO baselines on 15 of 17 tasks [Pincha et al. 2026, Abstract]. The improvement is highly dataset-dependent, more than an order of magnitude on several tasks, and exceeding 100× on one [Pincha et al. 2026, Section 1 Introduction, ‘In this paper’]. Within the 12-hour budget the ratio of published to tuned error ranges from 0.9× to more than 75× [Pincha et al. 2026, Section 3.1 Updated Performance, ‘Variation across tasks reveals protocol sensitivity’] across tasks. The last figure is a lower bound: for rayleigh_taylor_instability all four published baselines have an error above 10, so the tuned value of 0.1333 implies an improvement of at least 75× [Pincha et al. 2026, Section 3.1 Updated Performance, ‘Variation across tasks reveals protocol sensitivity’]. The paper does not name the dataset on which the improvement exceeds 100×. The roughly 104× below is a separate result, at 36 hours on acoustic_scattering_maze. In the 12-hour table only rayleigh_taylor_instability, with its lower bound of 75×, could exceed 100×. The two tasks without improvement are convective_envelope_rsg and turbulence_gravity_cooling [Pincha et al. 2026, Section 3.1 Updated Performance, ‘Tasks without improvement’]. The authors read the spread as direct evidence that the published point estimates are strongly protocol-dependent [Pincha et al. 2026, Section 3.1 Updated Performance, ‘Variation across tasks reveals protocol sensitivity’].

Two qualifications keep the result in scope. Against the best of all four published baselines, including the U-nets (see U-net), the tuned TFNO is behind on several tasks: on acoustic_scattering_maze it is 22.1× better than the published TFNO and FNO but at 0.7× of the best published baseline [Pincha et al. 2026, Table 1], and on MHD_64 1.7× and 0.8× [Pincha et al. 2026, Table 1]. The authors make no claim about model families: comparisons with the tuned TFNO should not be interpreted as evidence of architectural superiority [Pincha et al. 2026, Section 1.1 Scope and Interpretation of the Results], and a comparable tuning study for the convolutional baselines remains to be carried out [Pincha et al. 2026, Section 3.1 Updated Performance, ‘Comparison with convolutional baselines’].

### Fixed wall-clock budgets

A fixed time limit looks fair, since every model gets the same 12 hours. Pincha et al. show why it is not neutral.

- Seven of the seventeen runs exhausted the 12-hour budget while validation error was still decreasing [Pincha et al. 2026, Section 3.2 Termination Status and Compute Saturation]. The other ten stopped by early stopping, with a schedule and patience that were themselves chosen inside the limit.
- The completed epoch count ranges from 4 to 596, so equal wall-clock time does not provide equal amounts of optimisation across datasets [Pincha et al. 2026, Section 3.2 Termination Status and Compute Saturation, ‘Equal compute does not imply equa…]. The resulting error mixes the quality of the configuration, its per-step computational cost, and how rapidly the optimiser and schedule reduce error [Pincha et al. 2026, Section 3.2 Termination Status and Compute Saturation, ‘Equal compute does not imply equa…].
- The same applies to the published baselines, but because their termination states and training trajectories are not reported, one cannot tell which values were still improving when the budget ended [Pincha et al. 2026, Section 3.2 Termination Status and Compute Saturation, ‘Equal compute does not imply equa…].

To test the cap they raised it to 36 hours on acoustic_scattering_maze. The 36-hour search chose a substantially more expensive configuration and a gentler optimisation schedule [Pincha et al. 2026, Section 3.3 Beyond the Fixed Budget, ‘The budget changes the selected configuration’], and the error fell from 0.022886 to 0.004875, a further factor of 4.7, with 38 rather than 17 epochs [Pincha et al. 2026, Section 3.3 Beyond the Fixed Budget, ‘The reachable error continues to fall’]. Figure 4 shows the ratios for all 17 tasks, with the halted runs marked. Against the published operator values the ratio grew from roughly 22× at 12 hours to roughly 104× at 36 hours [Pincha et al. 2026, Section 3.3 Beyond the Fixed Budget, ‘The reachable error continues to fall’]. A larger budget changes which configuration wins, so a fixed wall-clock cap cannot be treated as neutral with respect to model configuration [Pincha et al. 2026, Section 3.3 Beyond the Fixed Budget, ‘The budget changes the selected configuration’]: it measures performance under a joint constraint on model size, optimisation speed, and training duration [Pincha et al. 2026, Section 3.3 Beyond the Fixed Budget, ‘What the 12-hour protocol measures’].

**Figure 4.** How far light tuning moves The Well’s published neural-operator baselines (Pincha et al., Table 1). For each of 17 tasks, the ratio of the published to the tuned error on a log axis: against the published TFNO (teal), the published FNO (slate), and the best of all four published baselines including U-nets (ochre). Right of the line at 1 the tuned model is better. Tasks whose tuned run was stopped by the 12-hour clock are marked (magenta), and the 36-hour run on acoustic_scattering_maze is added. *Try:* switch the reference baseline and sort the tasks. One seed per configuration; the ratio for rayleigh_taylor_instability is a lower bound.

#### What to report (research level)

Pincha et al. turn this into four reporting rules. (i) Say which hyperparameters were varied, the search procedure, the selection metric, the number of configurations evaluated, and the compute spent on search as well as on the selected run [Pincha et al. 2026, Section 3.5 Implications for Benchmark Design on The Well, ‘Treat tuning as part of the e…]. (ii) Give the number of epochs or steps, the termination condition, and preferably the validation trajectory [Pincha et al. 2026, Section 3.5 Implications for Benchmark Design on The Well, ‘Report optimization state alo…]. (iii) Use multiple random seeds and an uncertainty estimate, especially when differences are small [Pincha et al. 2026, Section 3.5 Implications for Benchmark Design on The Well, ‘Quantify stochastic variabili…]. (iv) State the budget as part of the claim, since “VRMSE after at most 12 hours under search protocol P” is a reproducible quantity, while “FNO performance on The Well” is a much broader claim [Pincha et al. 2026, Section 3.5 Implications for Benchmark Design on The Well, ‘Name the compute-constrained…]. Their own conclusion applies to every table of learned baselines: beating either table establishes only that one protocol produced a lower number than another, not that one architecture is superior [Pincha et al. 2026, Section 3.5 Implications for Benchmark Design on The Well, ‘Interpreting protocol-specifi…].

CFDBench took a related precaution, selecting the learning rate individually for each method on validation loss and always training until convergence [Luo et al. 2023, Section 4.5 Hyperparameter Search], and it adds a trivial learned baseline: the *identity transformation*, which predicts that the next frame equals the current one. Several autoregressive models were at best slightly better than the identity transformation, which means they often learn to output the input [Luo et al. 2023, Section 5.1 Single Step Prediction, ‘5.1.2 Autoregressive Modeling’].

### Graph baselines in the valve paper

The valve paper compares its operator with a graph neural network (GNN) and a graph neural operator (GNO). All models are trained on the same splits and receive the same nodal features and conditioning variables [Koohy et al. 2026, Relation to Other Surrogate Architectures], and all training settings are identical to those used for the operator [Koohy et al. 2026, Supplementary Section 2: Details of the GNN and GNO baselines]. It reports two sizes of its own model: PCNO (Large), comparable to the baselines in training time, and PCNO (Small), comparable in parameter count [Koohy et al. 2026, Relation to Other Surrogate Architectures]. Their sizes and training times are Large, 93 M parameters, 12.29 h [Koohy et al. 2026, Table 6], GNN, 14.5 M, 12.63 h [Koohy et al. 2026, Table 6], GNO, 11.2 M, 11.87 h [Koohy et al. 2026, Table 6], and Small, 12 M, 2.06 h [Koohy et al. 2026, Table 6].

The outcome depends on what is matched. In distribution, PCNO (Small) improves on the GNO by 7.41% to 9.74% but has 6.11% to 8.71% higher error than the GNN [Koohy et al. 2026, Relation to Other Surrogate Architectures]. Under joint shift of pressure and material parameters, both PCNO sizes have lower error than both baselines on every field, by 2.77% to 32.09% [Koohy et al. 2026, Relation to Other Surrogate Architectures]. These are relative reductions, so 2.77% of a 4.7% displacement error is about 0.13 percentage points.

Two points remain open. Using the operator’s settings for every model is a clean control of the training protocol, but those settings were tuned for the operator, and the paper does not report how much tuning effort each side received. And the operator’s own size ablation shows that the reported model is not the best one under joint shift: the 38 M “Big” model reaches 3.96% displacement error [Koohy et al. 2026, Table S3] against 4.48% for the 93 M “Large” model in the main tables. The choice of a model size is itself a search whose cost §5 counts.

## 5. Full cost accounting and the break-even number of queries

**In short.** A surrogate is cheap to query but expensive to obtain: someone has to train the model and search for good settings, and for a surrogate trained on solver data someone also has to run the classical solver many times to create the training data. It saves computation only after enough queries to pay back that one-time cost. When the training data are runs of the same solver the surrogate replaces, the break-even is roughly the number of training runs, because each training run is a query the clinic could have run instead. In the valve-calibration toy, the surrogate pays for itself after about 10,000 queries, or 21 patients at 500 queries each. Counting the training time alone gives 54 queries, an error of a factor of almost 200. Recomputed from the heart-valve paper’s own tables, its operator pays for itself after about 95,000 queries of the training mix (our number, matching the paper’s “roughly as many queries as training examples”), and after more against an FE run at the operator’s accuracy. Dividing its training time alone by one fine-mesh FE solve would give 52 queries.

### Cost items

A classical workflow pays $t_B$ for each query, where $t_B$ is the cost of one classical solve at the accuracy the workflow needs. A surrogate workflow pays four kinds of cost.

1.  *Data.* $C_{\text{data}} = N\, t_{\text{gen}}$ for $N$ training solves, each costing $t_{\text{gen}}$. Often $t_{\text{gen}} = t_B$. When the data come from a finer solver than the fair baseline, $t_{\text{gen}} > t_B$.
2.  *Training.* $C_{\text{train}}$, the training of the reported model.
3.  *Search.* $C_{\text{hpo}}$, the hyperparameter search, the ablations, and the models trained and discarded on the way.
4.  *Inference.* $t_{\text{inf}}$ per query.

McGreivy and Hakim’s recommendation 3 is to report the number of surrogate evaluations needed to reduce the total computational cost in downstream applications [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’], from the balance $C_{\text{data}} + C_{\text{train}} + N\,t_B/s = N\,t_B$ [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’], where $t_B$ is the time for the standard method to compute one evaluation at equivalent accuracy to the ML model [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’] and $s$ is the speedup. They write $N$ for the number of evaluations. We write $Q$ for queries and keep $N$ for training solves. Adding the search cost and writing $s = t_B/t_{\text{inf}}$, the break-even number of queries is

$$
Q^* = \frac{C_{\text{data}} + C_{\text{train}} + C_{\text{hpo}}}{t_B - t_{\text{inf}}},
$$

which, as they note, is only defined if the ML-based solver is faster than the numerical baseline [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’]. Below $Q^*$ the surrogate has cost more than running the solver for every query, above it less. The *effective speedup* at $Q$ queries compares the two totals:

$$
S_{\text{eff}}(Q) = \frac{Q\, t_B}{C_{\text{data}} + C_{\text{train}} + C_{\text{hpo}} + Q\, t_{\text{inf}}} ,
$$

which equals 1 at $Q^*$, grows roughly as $Q/Q^*$ beyond it, and approaches the per-query speedup $s$ only when the inference cost $Q\,t_{\text{inf}}$ outweighs the one-time cost, that is, for $Q \gg s\,Q^*$.

**A special case.** If the training data are the baseline’s own solves, $t_{\text{gen}} = t_B$, and if $t_{\text{inf}} \ll t_B$, then

$$
Q^* \approx \frac{N t_B + C_{\text{train}} + C_{\text{hpo}}}{t_B} = N + \frac{C_{\text{train}} + C_{\text{hpo}}}{t_B} .
$$

The break-even is about the number of training examples, plus the training and search expressed in solver runs. Each training solve is a query the workflow could have answered directly, so a surrogate cannot pay back before it has been queried about as often as it was trained. The derivation is ours, and it is the reasoning behind the anchor’s own statement below. The special case does not apply to a surrogate trained on the equation’s residual without solver data: there $C_{\text{data}}$ is small and the training and search dominate, so $Q^* \approx (C_{\text{train}} + C_{\text{hpo}})/t_B$ (ours).

### The toy, worked through

With the toy’s numbers ($t_B = t_{\text{gen}} = 800$ s, $N = 10{,}000$, $C_{\text{train}} = 12$ h $= 43{,}200$ s, $C_{\text{hpo}} = 4 \times 43{,}200 = 172{,}800$ s, $t_{\text{inf}} = 0.05$ s, $m = 500$ queries per patient), all ours:

- Per-query speedup: $s = 800/0.05 = 16{,}000$.
- Training only: $43{,}200/800 = 54$ queries, about a tenth of one patient.
- Full cost: $C_{\text{data}} = 8.0\times10^6$ s, or 2,222 h of FE, so $Q^* = 8{,}216{,}000/799.95 \approx 10{,}271$ queries, about 21 patients. Without the search, $Q^* \approx 10{,}055$.
- Effective speedup: for one patient $S_{\text{eff}}(500) = 0.049$, so the surrogate route is about 20 times slower than running FE for that patient. $S_{\text{eff}}(Q^*) = 1$, and for 1,000 patients $S_{\text{eff}} = 48.5$, far below 16,000.

Counting training and not data understates the break-even by a factor of about 190. The search adds 2% here, because the data dominate. If the surrogate were compared at equal accuracy with the coarse mesh of §2 ($t_B' = 80$ s) while its data still came from the fine mesh, $Q^* = 8{,}216{,}000/79.95 \approx 102{,}764$ queries, about 206 patients: ten times more, because the fair baseline became ten times cheaper while the data did not. Figure 5 draws both cumulative costs and their crossing.

**Figure 5.** Cumulative cost of a calibration workflow against the number of queries, on log–log axes. The classical line (slate) is $Q\,t_B$; the surrogate line (teal) starts at the one-time cost and grows with $t_{\text{inf}}$. They cross at the break-even $Q^*$, read in queries and, on the second axis, in patients. At the toy’s values $Q^* \approx 10{,}271$ queries, about 21 patients. *Try:* (i) switch on “training only” (magenta), which crosses at 54 queries, (ii) lower $t_B$ to 80 s to compare at equal accuracy, and (iii) load the anchor’s three query mixes. All toy numbers are ours; the anchor presets use the paper’s tables.

### The anchor recomputed from its tables

The valve paper reports every ingredient except the result. Per query, FE took 13.59 s on the coarse mesh against 6.01 ms for the operator, and 847.98 s on the fine mesh against 53.38–55.57 ms [Koohy et al. 2026, Computational Cost]. These per-query figures exclude the one-time cost of obtaining the surrogate [Koohy et al. 2026, Computational Cost], which the paper reports separately: the training split of the joint generalisation setting has 95,102 examples that cost 5,028 h of FE run time [Koohy et al. 2026, Table 5], and training took 12.29 hours on a single GPU [Koohy et al. 2026, Computational Cost]. Its conclusion is that because the training data are themselves FE solves, the one-time cost of a model is fully amortised after roughly as many queries as it has training examples [Koohy et al. 2026, Computational Cost], the special case above.

Our recomputation makes that statement a number in three query mixes.

- *Queries like the training mix.* The mean FE time per training example is $5{,}028\text{ h}/95{,}102 = 190$ s. With 12.29 h of training, $Q^* \approx (5{,}028 + 12.29)\text{ h}/190\text{ s} \approx 95{,}300$ queries, about the number of training examples, as the paper states.
- *Fine-mesh queries only* (847.98 s against 55.57 ms): $Q^* \approx 21{,}400$.
- *Coarse-mesh queries only* (13.59 s against 6.01 ms): $Q^* \approx 1.34$ million.

All three take $t_B$ as FE at its own, most accurate setting, which is the only FE cost the paper reports. Under rule 1 the fair $t_B$ is an FE run at the operator’s error, which is cheaper, so these break-evens are lower bounds. In the toy the accuracy-matched baseline raised $Q^*$ tenfold.

If the full base dataset of 18,619 h is charged to one model instead of the joint training split, $Q^* \approx 79{,}100$ for fine and $\approx 4.9$ million for coarse queries. That overstates the cost, since the full dataset includes test examples and serves several models, but it shows the range.

Dividing the 12.29 h of training alone by one fine-mesh FE solve gives $44{,}244\text{ s}/847.98\text{ s} \approx 52$ queries. The matching coarse figure is $44{,}244/13.59 \approx 3{,}256$. Both count training and leave out the 5,028 h of data that the paper itself counts. All break-even numbers here are ours.

**Units.** FE hours are run times of single simulations on a CPU cluster with 4 cores per simulation [Koohy et al. 2026, Computational Cost]. Training hours are GPU hours. Converting both to core-hours or to money would change only the training term, which is 0.24% of the data term (12.29 h against 5,028 h), so the conclusion does not depend on the conversion.

**What is still not counted.** The paper trained four sizes of its operator, with training times of 1.20, 2.06, 6.06, and 12.29 h [Koohy et al. 2026, Table S4], a total of 21.61 GPU hours (ours), and it ran loss and attention ablations whose times are not given. The three sizes besides the reported one add 9.32 h, about 0.2% of the one-time cost: here the search hardly matters, because the data dominate. Geometry generation and meshing are not timed. And because each model is trained only on its own training split [Koohy et al. 2026, Computational Cost], a workflow that needs both the base and the diseased setting pays two data bills and two trainings.

**Figure 6.** The valve operator’s costs on one log axis in hours. Upper bars: FE run time for the full base dataset and for the joint training split (ochre), the training of the reported model and of all four sizes (teal), and 1,000 queries by FE and by the operator (slate and teal). Lower panel: the break-even in three query mixes (training mix, fine, coarse) against the 52 queries obtained from training time alone (magenta). *Try:* change the number of queries. Hours are FE run times on 4 CPU cores and GPU hours; break-evens are ours, computed from the paper’s Tables 5, S1, and S4.

Figure 6 puts these costs on one axis: the data term dwarfs the training term, and the break-even from training alone falls far below the three recomputed ones.

### A full pipeline: the whole-heart latent neural ODE

Salvador et al. built a surrogate of a whole-heart electromechanical model and report the pipeline from data to estimation (Salvador et al. 2023). One 3D–0D simulation of 5 heartbeats takes 6 hours and 20 minutes on 512 cores [Salvador et al. 2023, Table 4], generating the 405 training simulations took 106 days and 21 hours [Salvador et al. 2023, Table 4], and training took 10 hours on one core, global sensitivity analysis 2 hours, and parameter estimation 1 hour, a total of 108 days [Salvador et al. 2023, Table 4]. The same analyses with the full model would take 508.5 years [Salvador et al. 2023, Table 4], and the overall speed-up is 1718x [Salvador et al. 2023, Section 4 Discussion]. That speedup includes the data. It is large because the workload is far larger than the 405 training runs: the sensitivity analysis alone needs 704 thousand runs of the full model [Salvador et al. 2023, Table 4]. In the terms of this section, $Q^* \approx 405 + 10\text{ h}/6.33\text{ h} \approx 407$ simulations (ours), again about $N$. The 10 h of training are on one core and the 6.33 h per simulation on 512 cores, and the paper counts the full model’s sensitivity analysis in simulations and the surrogate’s in heartbeats, so the 407 is a rough count whose conclusion, about $N$, does not depend on these units. The hyperparameter search is not in Table 4. The hyperparameters were found automatically with a Bayesian optimiser, the Tree-structured Parzen Estimator [Salvador et al. 2023, Appendix D Training of the Latent Neural Ordinary Differential Equations], and candidate networks were trained simultaneously on 40 cores [Salvador et al. 2023, Appendix D Training of the Latent Neural Ordinary Differential Equations], with no time given. $C_{\text{hpo}}$ is therefore missing, and the 407 is a lower bound. Each 6.33 h of search would add one simulation, so moving $Q^*$ by 10% would take about 260 h of search (ours). This counts wall-clock hours, as Table 4 does. Counted in core-hours, the same 10% would take about 3,300 h of search on 40 cores (ours).

Two details matter for reading it. The full model runs on 512 cores and the surrogate on one, so the 1,718 is a ratio of wall-clock times on very different hardware. And the paper gives the size of the training set as 405 simulations [Salvador et al. 2023, Section 2 Methods] in its methods, of which 400 were used for training and validation [Salvador et al. 2023, Section 2 Methods] and 5 for testing, while its discussion says starting from 400 numerical simulations [Salvador et al. 2023, Section 4 Discussion].

### The cost of uncertainty

pn5 attached an interval to each estimate. Its methods change the cost items here. A deep ensemble trains the network independently $M$ times from different initialisations [Psaros et al. 2022, B.3 Ensembles, ‘B.3.1 Deep ensembles (DEns)’], so $C_{\text{train}}$ becomes up to $M\,C_{\text{train}}$: in Psaros et al.’s timing table, the ensemble time is the total of $M = 10$ trainings performed serially [Psaros et al. 2022, Table 14], 359.8 s on CPU against 60.3 s for the Laplace approximation and 31.9 s for a snapshot ensemble [Psaros et al. 2022, Table 14]. pn5’s anchor needed about 6 seconds per Monte Carlo realisation and about 10 minutes for 100 repetitions [De Florio et al. 2024, Section 5.1 Ablation study under combined aleatoric and epistemic uncertainty, ‘5.1.1 Sta…], per estimation run and with no offline training, so it adds to the per-query cost, not to the one-time cost. A conformal calibration set of $n$ cases adds $n$ solves to $C_{\text{data}}$. An inverse problem with an interval may therefore move $Q^*$ by a factor of up to $M$ in the training term, but where the data dominate, as in the anchor, the training term is small and the effect is small too. This lecture goes no further: comparing uncertainty methods by cost and coverage on the same problem is one of the missing experiments of §8.

### Break-even in patients

For the series’ question the unit is the patient. With $m$ queries per patient, the break-even in patients is $Q^*/m$. A calibration that needs $m = 500$ forward solves per patient reaches the toy’s break-even after 21 patients; one that needs $m = 50$ after 206. A clinic that sees a few patients a year would not recover the cost. A registry study of thousands would. The same surrogate can be a good or a bad investment depending only on $m$ and the number of patients, which is why a speedup without a workload says little.

## 6. Choosing the classical baseline: verification, accuracy matching, hardware, and reduced physics

**In short.** Four questions decide whether the classical side of a comparison is fair. Is the classical reference itself accurate? A grid convergence study on three or more meshes answers this and gives an error band. How fast is the classical solver at the surrogate’s accuracy, not at its own best accuracy? A curve of cost against accuracy answers this, with the surrogate as one point next to it. Do both run on comparable hardware, or is the choice justified? One cardiac electrophysiology surrogate was timed against the classical solver on the same graphics card, which makes its 106- to 168-fold speedups easy to read. And is there a cheaper classical model of reduced physics, such as a one-dimensional blood-flow model, that already answers the clinical question? Such models reach pressure errors of about 2% in minutes.

### Verification of the reference

Every error in the previous sections is measured against a classical solution. If that solution carries a discretisation error of 1%, a surrogate cannot be shown to be accurate to 0.1% with respect to the exact solution. Roache’s grid convergence index (GCI) turns a grid refinement study into an error band for the reference (Roache 1997).

Take a quantity of interest computed on three grids with spacing $h_1 < h_2 < h_3$ and constant refinement ratio $r = h_2/h_1 = h_3/h_2$, giving $f_1$ (fine), $f_2$, and $f_3$. The observed order of convergence is

$$
p = \frac{\ln\big((f_3 - f_2)/(f_2 - f_1)\big)}{\ln r} ,
$$

and with $\varepsilon = (f_2 - f_1)/f_1$ the GCI of the fine grid is

$$
\mathrm{GCI}_{\text{fine}} = \frac{F_s\, |\varepsilon|}{r^p - 1} .
$$

The equations are the standard form of Roache’s index, written out by us. They follow from one assumption (ours): if $f_k = f_{\text{exact}} + C h_k^p$ (Richardson’s model of the error), then $f_2 - f_1 = C h_1^p (r^p - 1)$, so the magnitude of the fine-grid error $|C h_1^p|$ is about $|f_2 - f_1|/(r^p - 1)$, and $(f_3 - f_2)/(f_2 - f_1) = r^p$, which gives $p$. Dividing the error estimate by $|f_1|$ gives $|\varepsilon|/(r^p - 1)$, and the GCI multiplies it by the safety factor $F_s$. The model holds only if the grids are in the asymptotic range and the sequence converges monotonically (the two differences have the same sign, otherwise the logarithm is undefined). It is applied to a scalar quantity of interest, such as a peak displacement, and for a non-constant ratio $r$ the order has to be found iteratively. Roache incorporates a safety factor into the Richardson-based error estimators, and the GCI is defined for fine and coarse grids [Roache 1997, Richardson Extrapolation], and he stresses that the GCIs are not error estimators but three (or $F_s$) times the error estimators, representing error bands in a loose statistical sense [Roache 1997, Richardson Extrapolation]. The estimate requires that the observed convergence rate equals the formal convergence rate [Roache 1997, Richardson Extrapolation], which is why three grids are better than two: they measure $p$ instead of assuming it.

The safety factor depends on the study. $F_s = 1$ is analogous to a 50% error band on experimental data, which is not adequate [Roache 1997, Richardson Extrapolation]. For careful studies with three or more grids that determine the observed order of convergence [Roache 1997, Richardson Extrapolation], a modest and more palatable value appears to be adequately conservative [Roache 1997, Richardson Extrapolation], $F_s = 1.25$, while for the more common two-grid study Roache still recommends $F_s = 3$ [Roache 1997, Richardson Extrapolation].

A worked example on the toy’s FE solver (ours). Let the peak leaflet displacement be 10 mm exactly, and let three meshes refined by $r = 2$ give 10.0215, 10.0862, and 10.3447 mm, the relative errors of the cost-against-accuracy curve below. Then $p = \ln(0.2585/0.0647)/\ln 2 = 2.00$, $\varepsilon = 0.645\%$, and $\mathrm{GCI}_{\text{fine}} = 1.25 \times 0.645\%/3 = 0.27\%$, which brackets the true fine-grid error of 0.215%. A two-grid study with $F_s = 3$ and an assumed $p = 2$ would give 0.645%.

Grid convergence checks the solution, not the code. If a code has a mistake, grid-convergence studies will not faithfully quantify the uncertainty [Roache 1997, Code Verification], so the code is verified separately by monitoring grid convergence toward a nontrivial exact solution [Roache 1997, Code Verification], which can always be obtained by specifying the exact solution and adding the appropriate forcing function to the governing PDEs [Roache 1997, Code Verification].

### Comparison at equal accuracy

Rule 1 of §2 asks for the classical cost at the surrogate’s accuracy. The tool is the solver’s cost-against-accuracy (Pareto) curve: run it on several meshes or time steps, plot error against cost, and read the cost at the surrogate’s error. Kochkov et al. drew this curve for 2D turbulence, measuring the computational time needed for one simulation time unit on a single TPU core [Kochkov et al. 2021, Figure 1], and described their result as one that expands the Pareto frontier [Kochkov et al. 2021, IV Discussion]. Their own account shows how the accounting works: despite using 150 times more arithmetic operations, the ML solver is only about 12 times slower than the traditional solver at the same resolution [Kochkov et al. 2021, III.1 Accelerating DNS, ‘III.1.2 Computational efficiency’], and a 10× gain in effective resolution in two space dimensions and time corresponds to a speedup of $10^3/12 \approx 80$ [Kochkov et al. 2021, III.1 Accelerating DNS, ‘III.1.2 Computational efficiency’].

In the toy (ours), the FE error falls as $e \propto h^2$ and the cost grows as $c \propto h^{-3}$, so $e \propto c^{-2/3}$. With the curve through 1% at 80 s, the fine mesh at 800 s has an error of 0.215%. The surrogate sits at 1% and 0.05 s. The naive comparison reads the fine mesh (16,000×). Rule 1 reads the curve at 1% (80 s, 1,600×). How much rule 1 removes depends on the solver. With the finest mesh fixed, a higher order of convergence means that the error grows faster as the mesh is coarsened, so less coarsening reaches 1%: at $p = 3$ the fair classical cost is 172 s, at $p = 1$ only 8 s (ours). The exponent $d = 3$ assumes a constant cost per unknown and a step tied to the mesh (ours). The valve solve involves contact, so its true exponent may differ. Figure 7 draws the curve and both readings.

**Figure 7.** Error against cost for a classical solver refined on a ladder of meshes (slate, with grid points), and a surrogate as one point (teal). The naive comparison (magenta) sets the surrogate against the finest mesh; the fair comparison under rule 1 (ochre) reads the classical cost at the surrogate’s error. At the caption state the surrogate is 16,000 times faster than the finest mesh and 1,600 times faster at equal accuracy. *Try:* change the order of convergence and the surrogate’s error; switch on the GPU version of the classical curve. Exponents, costs, and the GPU factor are illustrative and ours.

#### Hardware (research level)

McGreivy and Hakim ask authors to justify why the choice of hardware (CPU, GPU, or TPU) is fair [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’]: GPU–GPU or TPU–TPU comparisons will usually be most fair, but in some contexts CPU–CPU or CPU–GPU comparisons can be considered fair [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’]. Networks gain far more from a GPU than some classical solvers (unchecked: explicit stencil and FFT-based solvers port well, implicit solvers with direct sparse factorisation or contact much less), so a CPU-against-GPU speedup partly measures the hardware.

PhysCARD, a surrogate for cardiac electrophysiology, shows the matched alternative (Tran et al. 2026). Its reference is openCARP with the monodomain equation and the Aliev–Panfilov model [Tran et al. 2026, Section 4.1 Dataset Construction and Simulation], and the comparison times the wall-clock time to advance one frame of 1 ms, with openCARP using its GPU linear solver and PhysCARD on the same GPU [Tran et al. 2026, Table 6]. Per frame, PhysCARD took 7.20, 14.7, and 46.7 ms at 1000, 800, and 500 µm against 1.21, 1.71, and 4.96 s for openCARP [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency], speed-ups of 168×, 116×, and 106× [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency]. Two qualifications remain. The 500 µm mesh is unseen in training [Tran et al. 2026, Table 6], and the accuracy there is a rollout transmembrane-potential error rising from 6.47 to 7.20 mV [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency], so the comparison is at the solver’s accuracy, not at equal accuracy. And the table times one frame: the training and the openCARP runs that produced the training data are not part of it, so it is a per-query speedup in the sense of §5.

The valve paper, by contrast, sets FE on 4 CPU cores against the operator on one GPU and says so. Its figures are per-query costs as deployed.

#### Reduced-physics baselines (research level)

A surrogate of a 3D model competes not only with the 3D model but also with cheaper classical models of reduced physics. In blood flow, Pfaller et al. built one-dimensional and lumped reduced-dimensional models automatically for 72 models from a public repository (Pfaller et al. 2021). Where a single 3D model requires about two days of computation [Pfaller et al. 2021, Section 3.2 Computational performance], 0D models took 0.84 minutes on average and 1D models about six times as long [Pfaller et al. 2021, Section 3.2 Computational performance], on a single CPU of a workstation [Pfaller et al. 2021, Section 3.2 Computational performance]. The average pressure errors against 3D were 1.8% for 1D [Pfaller et al. 2021, Table 1] and 2.1% for 0D [Pfaller et al. 2021, Table 1], with flow errors of 3.4% and 3.9%.

Pegolotti et al. then trained a graph network as a reduced-order model on 3D simulations and compared it with 1D models (Pegolotti et al. 2024). The physics-based models may lose accuracy in anatomies with numerous junctions or pathological conditions [Pegolotti et al. 2024, Abstract]. On accuracy, both performed well on the aortofemoral model, but the graph networks outperformed the 1D model on the pulmonary and aortic coarctation models [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models]. On run time the picture is mixed: similar efficiency on the aortofemoral model and lower efficiency on the coarctation model [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models], and faster only on the pulmonary model, where the one-dimensional model took 60.6 seconds per cardiac cycle against about 4.0 seconds [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models]. That is about 15-fold (ours), which the paper describes as orders of magnitude more efficient [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models]. A learned model beat a reduced-physics baseline on accuracy in two of three geometries and on speed in one, a smaller margin than a comparison with 3D would suggest.

For cardiac activation, an eikonal solver plays the same role (see eikonal equation). A geometric-deep-learning model for the left ventricle predicts activation maps in a few milliseconds, against about 10 min for FE simulations [Naghavi et al. 2026, Discussion]. Whether an eikonal baseline would close much of that gap is the rule-2 question for such work. The thrombosis lecture t5 (§2) gives a positive example of a reduced model inside a classical pipeline whose speedup was predicted and then measured.

### The missing accuracy-matched FE baseline

For the valve operator the fair classical baseline would be an FE solve, possibly coarser or quasi-static, that reaches the operator’s error: about 1% displacement in distribution or 4.48% under joint shift. The match depends on the field. The operator’s strain and stress errors (10.11% and 11.56% under joint shift) are larger than its displacement error, and for standard finite elements strain and stress, being derivatives of displacement, converge more slowly than displacement (unchecked). A mesh that matches the operator on displacement may therefore be too coarse to match it on stress if FE’s stress-to-displacement error ratio there exceeds the operator’s (about 4 in distribution). The relevant baseline matches on the quantity the workflow needs, and both errors are measured against the same reference, whose own GCI must be well below the error matched. The paper’s two mesh groups cannot serve as this ladder, because they also differ in geometry and boundary conditions [Koohy et al. 2026, Computational Cost]. A refinement study on one geometry would give both the GCI of the reference and the cost of FE at the operator’s accuracy. Under joint shift the operator’s error grows to 4.48%. If the FE discretisation error stays near its in-distribution level there, which a refinement study at the shifted parameters would have to confirm (higher pressure and stiffer tissue can steepen the gradients), the fair classical baseline becomes cheaper where the operator is least accurate. In the toy, rule 1 cuts the speedup from 16,000 to 1,600 and raises the break-even from about 21 to about 206 patients.

## 7. A protocol for a fair comparison

**In short.** The previous sections combine into a checklist of eight items: (i) verify the classical reference, (ii) compare at equal accuracy with a cost-against-accuracy curve, (iii) use an efficient classical method on justified hardware, including cheaper reduced-physics models, (iv) tune learned baselines as carefully as the new method and report how, (v) count every cost and state the break-even in queries and in patients, (vi) report errors with and without trimming and on the quantities a clinician reads, (vii) test outside the training range where the workflow will go, and (viii) report the tasks where the new method did not win. The heart-valve paper meets several of these fully and misses mainly the accuracy-matched classical baseline and the break-even number.

### The checklist

The list is our synthesis of the sources of §2 to §6, with the source of each item.

1.  **Verify the reference.** A grid convergence study with three or more grids and the observed order, and a separate code verification (Roache, §6).
2.  **Compare at equal accuracy or equal runtime**, ideally on a cost-against-accuracy curve of the classical solver (rule 1, §2 and §6).
3.  **Use an efficient classical method and justify the hardware**, including GPU solvers and reduced-physics models where they exist (rule 2 and recommendations 1 and 2, §2 and §6).
4.  **Tune learned baselines with comparable effort** and report the search, the budget, the termination state, and the seeds (Pincha et al., §4).
5.  **Count every cost and report the break-even**, $Q^*$ and $S_{\text{eff}}$, in queries and in patients for the intended workflow (recommendation 3, §5).
6.  **Report trimmed and untrimmed errors and the quantities of interest**, not only field errors (the anchor’s practice, §1).
7.  **Test outside the training range and on unseen geometries** where the workflow will need them, and state where the comparison holds (Background, the anchor’s limits).
8.  **Report negative results**: the tasks without improvement and the settings where the baseline won (McGreivy and Hakim, §3; Pincha et al., §4).

McGreivy and Hakim’s call for a separate paragraph on how the baselines were chosen and why the comparisons are unbiased [McGreivy and Hakim 2024, Section 5 Discussion] is a short way to make items 1 to 4 visible to a reader.

### The anchor checked against the list

| Item | What the valve paper did | What is missing | Effect on the claim |
|:---|:---|:---|:---|
| 1 Verify the reference | FE (FEBio) as ground truth, with accuracy stated as agreement with it | no grid convergence study of the FE reference | the FE discretisation error is unknown, so very small operator errors cannot be interpreted |
| 2 Equal accuracy | per-query times at FE’s own accuracy | no FE run at the operator’s error (1% or 4.48%) | the 2,261× and 15,260× ratios (ours) are against the most accurate FE, not the fair one |
| 3 Efficient method, hardware | FEBio dynamic closure, with the hardware mismatch stated (“as deployed”) | no argument that this FE set-up is the fastest option, and no matched-hardware timing | the size of the per-query advantage is uncertain |
| 4 Learned baselines | GNN and GNO with the same splits, features, and settings, matched in time and in size | tuning effort per model not reported, and a smaller “Big” model beats the reported one under shift | the architecture comparison is controlled but its margins may move with tuning |
| 5 Full cost and break-even | data and training costs in a table, and an amortisation statement | no $Q^*$, the timed model-size runs are not added to the cost table, and the loss and attention ablations and geometry generation are not timed | $Q^* \approx 95{,}300$ queries of the training mix (ours) supports the statement. Against an accuracy-matched FE it would be higher |
| 6 Trimming, quantities of interest | trimmed and untrimmed errors, and geometric measures reported separately | none | strong |
| 7 Outside the training range | pressure and material parameters held out | no geometry held out, and extrapolation only towards higher pressure and stiffer tissue | the cost comparison holds for queries in the tested region |
| 8 Negative results | Small loses to the GNN in distribution, and no scaling law is fitted | none | strong |

The valve operator against the protocol. Entries are read from the paper. Ratios and break-evens marked “ours” are computed in §5.

Figure 8 applies the same list to the valve operator and two further cardiovascular surrogates.

**Figure 8.** The protocol of this section applied to three cardiovascular surrogates: the valve operator, PhysCARD, and the whole-heart latent neural ODE. Each cell is done (teal), partly done (ochre), not done (magenta), or not assessed from the passages read (grey). No study meets item 2, equal accuracy with the classical solver. *Try:* hover or click a cell for the reason. The marks are our reading of the papers and are open to dispute.

### The series question checked against the list

For the series’ own question, estimating arterial wall stiffness from non-invasive data for many patients, the protocol asks for four numbers before an operator is built. First, the cost of the classical forward model at the accuracy the stiffness estimate needs: for a one-dimensional arterial model this is about a minute per cardiac cycle to several minutes per run (§6). Second, the number of forward solves one calibration takes, $m$. Third, the number of patients. Fourth, the number and cost of training solves. If $m$ times the number of patients is not much larger than the number of training solves, the operator will not pay for itself in computation, whatever its per-query speedup. It may still be worth building for latency, if a clinician needs an answer in seconds, but that is a different argument and should be made as one.

## 8. Published evidence

**In short.** The evidence that weak baselines and selective reporting inflate results in machine learning for PDEs is strong for forward fluid problems and comes mainly from one systematic review with ten reproductions. The evidence that published learned baselines are unstable under light tuning comes from one study of one benchmark. Among the cardiovascular surrogates read for this lecture, several report their costs well, one times the classical solver on the same graphics card, and one counts data generation in its overall speedup, but none compares with a classical solver at equal accuracy, and none reports the full cost of its search and ablations.

The table lists each claim with its setting and our assessment. “Supported” means that the number is in the paper as stated, and “ours” that it is our computation from the paper’s numbers. Qualifications follow the status.

| Claim | Source | Setting | Baseline | Number | Status |
|:---|:---|:---|:---|:---|:---|
| Weak baselines in 79% of articles claiming to beat a solver | McGreivy and Hakim 2024 | systematic review, forward fluid PDEs, PINNs excluded | standard solvers as published | 60/76 | supported (§2) |
| Stronger baseline wins in 7 of 10 reproductions | McGreivy and Hakim 2024 | 1D and 2D PDEs, regular geometries | stronger classical method | 7/10, and 9/10 at least 100× faster than the weak one | supported (§2) |
| Abstracts report positive results only | McGreivy and Hakim 2024 | random sample of articles | none | 94.8% (220/232) | supported (§3) |
| Efficiency reported in the abstract: positive against negative results | McGreivy and Hakim 2024 | sample A 76, sample B 60 PINN articles | none | 80% against 8% | supported, evidence and not proof (§3) |
| Light tuning beats published operator baselines | Pincha et al. 2026 | The Well, 17 tasks, TFNO, 12 h on one H100, one seed | published FNO and TFNO | 15 of 17, with ratios from 0.9× to \>75× | supported, behind the best published baseline on 6 tasks (§4) |
| A longer budget changes the result | Pincha et al. 2026 | acoustic_scattering_maze | 12-hour tuned TFNO | 4.7× lower error at 36 h | supported, one task (§4) |
| VRMSE of the mean predictor | Ohana et al. 2024, Pincha et al. 2026 | definition | none | ≈ 1 (The Well), exactly 1.0 (Pincha et al.) | supported, ε makes it approximate (§1) |
| Valve operator per-query times | Koohy et al. 2026 | FEBio on 4 CPU cores against one RTX A6000 | FE at its own accuracy | 13.59 s and 6.01 ms (coarse), 847.98 s and 53.38–55.57 ms (fine) | supported, “as deployed” (§2, §5) |
| Valve operator one-time cost | Koohy et al. 2026 | joint training split | none | 5,028 FE hours and 12.29 GPU hours | supported (§5) |
| Valve operator amortisation | Koohy et al. 2026 | training mix | FE | “roughly as many queries as training examples” | supported, $Q^* \approx 95{,}300$ (ours) and a lower bound (§5) |
| Valve operator against graph baselines | Koohy et al. 2026 | same splits, features, settings | GNN, GNO | joint shift: 2.77% to 32.09% lower error | supported, but in distribution Small loses to GNN (§4) |
| PhysCARD speedup | Tran et al. 2026 | 37 post-infarction patients, same GPU | openCARP, GPU linear solver | 106× to 168× per frame | supported, hardware-matched, and per query only (§6) |
| Whole-heart surrogate overall speedup | Salvador et al. 2023 | one heart-failure patient, 43 parameters | 3D–0D model on 512 cores | 1,718×, data included | supported, 512 cores against 1, and the hyperparameter search not timed (§5) |
| Graph network against 1D models | Pegolotti et al. 2024 | three vascular models | physics-based 1D | more accurate on 2 of 3, faster on 1 (60.6 s against 4.0 s) | supported, but “orders of magnitude” is about 15× (§6) |
| 0D and 1D pressure errors against 3D | Pfaller et al. 2021 | 72 repository models | 3D CFD | 2.1% and 1.8% | supported (§6) |

Evidence by claim. Section numbers point to where each claim is discussed. {style="width:100%;"}

**Missing experiments.**

- An accuracy-matched classical baseline for any cardiovascular operator read here: an FE, openCARP, or 1D run coarsened to the surrogate’s error, with its cost.
- A cardiovascular surrogate study that reports the cost of its hyperparameter search and ablations.
- A break-even stated in patients for a real calibration workflow, with the number of forward solves per calibration measured.
- A comparison of uncertainty methods (ensembles, Bayesian networks, conformal calibration) on the same cardiovascular inverse problem, with cost and coverage reported together.

## 9. Summary and defaults

**In short.** Report what a surrogate saves over the whole workflow, not how fast one query is. Count the data, which usually dominate: when the training data are runs of the solver being replaced, the surrogate pays for itself only after about as many queries as it had training runs. Compare with a verified, efficient classical solver at the same accuracy, on justified hardware, and include a cheaper reduced-physics model when one exists. Tune learned baselines like the new method and say how. Choose metrics whose value for a trivial guess is known, and report the clinical quantities as well as the field errors.

| Question | What to report | Tool | Section |
|:---|:---|:---|:---|
| Does the surrogate save computation? | $Q^*$ and $S_{\text{eff}}(Q)$ for the intended workload, in queries and patients | break-even with every one-time cost | §5 |
| Is the speedup at equal accuracy? | classical cost at the surrogate’s error | cost-against-accuracy curve | §2, §6 |
| Is the classical reference accurate? | GCI with three or more grids and the observed order | grid convergence study and code verification | §6 |
| Is the classical method efficient, the hardware fair? | the choice of method and hardware, with reasons | state-of-the-art method, GPU solver, and reduced-physics model | §2, §6 |
| Are learned baselines comparable? | search space, number of configurations, budget, termination, seeds | equal tuning effort | §4 |
| What does the score mean? | the metric’s value for a trivial predictor, trimmed and untrimmed errors, and quantities of interest | VRMSE and identity baseline | §1, §4 |
| Where does the comparison hold? | in- and out-of-distribution accuracy, unseen geometries | held-out parameter ranges and geometries | Background, §7 |

Defaults by question.

**Defaults.**

- Never report a per-query speedup alone. Report $Q^*$ and $S_{\text{eff}}$ at the intended number of queries, and state the hardware of both sides.
- Count data generation. When the data are the baseline’s own solves, expect $Q^* \approx N$. A surrogate is worth building for computation only when the workflow needs many more queries than training solves.
- Compare at equal accuracy with an efficient, verified classical solver, and include a reduced-physics baseline where one exists.
- Tune learned baselines with comparable effort and report budget, termination, and seeds.
- Prefer metrics with a known trivial-predictor value (VRMSE, or an identity baseline for time stepping), and report the quantities of interest beside field errors.
- Count uncertainty as cost: an ensemble of $M$ multiplies training, and a calibration set adds solves.

## 10. Open questions

- **Shared data.** How should the cost of a training set be charged when it serves several models, several studies, or a public benchmark? Charging all of it to each model overstates the cost; charging none of it hides it.
- **A common unit.** CPU core-hours, GPU hours, and energy are not interchangeable, and the conversion depends on hardware and prices. A field standard for reporting cost would make break-evens comparable across papers.
- **Accuracy matching out of distribution.** A surrogate’s error grows outside its training range. If the classical error grows less, which has to be checked by refinement at the new parameters, the fair classical baseline becomes cheaper where the surrogate is least accurate. How should a single speedup be reported for a workflow that mixes both kinds of queries?
- **Cardiovascular benchmarks with classical baselines.** No benchmark read here includes a cardiovascular task with a verified classical solver and an accuracy-matched cost.
- **Pretraining.** How should the pretraining cost of a PDE foundation model be amortised over its downstream tasks? fm1 discusses the scaling and sample-efficiency claims that this question bears on.
- **Latency as a separate argument.** When a surrogate is justified by the time to an answer at the bedside rather than by total computation, what evidence should a paper give that the latency matters clinically?

## 11. Check yourself

1.  The valve operator evaluates a fine-mesh query in about 55 ms against 848 s for FE. Which costs do these per-query figures exclude, and how large are they?
2.  What are McGreivy and Hakim’s rule 1 and rule 2, and how many of the 76 articles that claim to outperform a standard solver compare with a weak baseline?
3.  How were The Well’s neural-operator baselines trained, and what happened when Pincha et al. tuned a TFNO under the same 12-hour limit with only one input step?
4.  Write the VRMSE of The Well and the nRMSE of PDEBench. What does a VRMSE of 1 mean, and why does The Well prefer VRMSE for fields such as pressure?
5.  A valve FE solve takes 800 s. A surrogate is trained on 10,000 such solves, training takes 12 h, the hyperparameter search four further training runs, and inference 0.05 s. What is the per-query speedup, the break-even number of queries, and the number of patients at 500 calibration queries each? What does dividing the training time alone by the FE time give?
6.  In the toy, a coarser FE mesh reaches the surrogate’s error in 80 s. What are the break-even and the number of patients now, and which rule does the correction apply?
7.  For the valve operator’s joint-generalisation model, the training split has 95,102 examples that cost 5,028 h of FE run time, and training took 12.29 h. Roughly how many queries of the same mix pay back the one-time cost, how many if every query is a fine-mesh query, and what does dividing the training time alone by one fine-mesh FE solve give?
8.  In Roache’s grid convergence index, what safety factor is recommended for a study with three or more grids and an observed order of convergence, and what for the common two-grid study?
9.  PhysCARD reports up to 168-fold acceleration over openCARP. What is timed, on which hardware, and how does this differ from the valve operator’s comparison?
10. In Pegolotti et al., how did the graph neural network compare with physics-based one-dimensional models in accuracy and in run time on the aortofemoral, pulmonary, and coarctation models?
11. Which natural experiment do McGreivy and Hakim use to show outcome reporting bias, what rates do they find, and what do they say they have not proved?
12. In Pincha et al., how many of the 17 tuned runs hit the 12-hour limit while still improving, what happened when the budget on acoustic_scattering_maze was raised to 36 hours, and why is a fixed cap not neutral?

Answers

1.  The one-time cost of obtaining the surrogate: 18,619 h of FE run time to generate the full base dataset, of which 5,028 h for the training split of the joint-generalisation setting, and 12.29 h of training on one GPU. The two pipelines also run on different hardware (FE on 4 CPU cores, the operator on one GPU), so the figures are per-query costs as deployed, not an algorithmic comparison (§5; Koohy et al., Computational Cost and Table 5).
2.  Rule 1: compare at equal accuracy or equal runtime. Rule 2: compare with an efficient numerical method. 60 of 76 (79%) break at least one rule, and articles with a strong baseline tend to report smaller improvements (§2; McGreivy and Hakim, section 2).
3.  As illustrative examples with zero to very limited tuning, a five-value learning-rate search, 15–20 million parameters, and a 12-hour limit on one H100, which favoured faster models. The lightly tuned TFNO beat both published neural-operator baselines on 15 of 17 tasks, by more than an order of magnitude on several, although it saw one input step instead of up to four (§4; Pincha et al., abstract and introduction).
4.  $\mathrm{VRMSE} = (\langle|u-v|^2\rangle/(\langle|u-\bar u|^2\rangle + \epsilon))^{1/2}$ and $\mathrm{nRMSE} = \lVert v - u\rVert_2/\lVert u\rVert_2$. Predicting the spatial mean gives VRMSE ≈ 1, so a score above 1 is worse than the mean. For non-negative fields whose mean is far from zero, the 2-norm denominator of nRMSE down-weights errors even when the field varies little (§1; Ohana et al., section 4 and appendix E).
5.  Speedup 16,000. $Q^* = (8.0\times10^6 + 43{,}200 + 172{,}800)\text{ s}/799.95\text{ s} \approx 10{,}271$ queries, about 21 patients. Training alone gives $43{,}200/800 = 54$ queries, which ignores the 2,222 h of data (§5; ours, from McGreivy and Hakim’s equation (1)).
6.  $Q^* = 8{,}216{,}000/79.95 \approx 102{,}764$ queries, about 206 patients: ten times more, because the data were generated at the fine resolution while the fair baseline is the coarse one. Rule 1, comparison at equal accuracy (§2, §5; ours).
7.  The mean FE time per training example is about 190 s, so $Q^* \approx (5{,}028 + 12.29)\text{ h}/190\text{ s} \approx 95{,}300$, about the number of training examples, as the paper states. This is a lower bound, because an FE run at the operator’s accuracy would be cheaper than the most accurate FE. For fine-mesh queries only, $5{,}040.29\text{ h}/847.98\text{ s} \approx 21{,}400$. Training time alone gives $12.29\text{ h}/847.98\text{ s} \approx 52$ queries, which leaves out the data (§5; ours, from Tables 5, S1, and S4).
8.  $F_s = 1.25$ for careful studies with three or more grids that determine the observed order, and $F_s = 3$ for two-grid studies (§6; Roache 1997).
9.  Wall-clock time per 1 ms frame: 7.20 ms against 1.21 s at 1000 µm, with openCARP using its GPU linear solver on the same GPU. The valve comparison runs FE on 4 CPU cores per simulation and the operator on one GPU, which the authors describe as per-query cost as deployed. Neither includes training or data generation (§6).
10. Accuracy: comparable on the aortofemoral model, better on the pulmonary and coarctation models. Run time: similar on the aortofemoral model, lower efficiency on the coarctation model, and faster on the pulmonary model, 4.0 s against 60.6 s per cardiac cycle, about 15-fold (§6).
11. Sample A, the 76 articles claiming to beat a standard solver, against sample B, 60 PINN articles whose authors believe they underperform: 80% (61/76) against 8% (5/60) report efficiency relative to standard solvers in the abstract, and only 12% (7/60) of sample B anywhere. They have evidence, not proof, that reporting biases cause the under-reporting of negative results (§3).
12. Seven of 17 were halted by the clock. At 36 hours the search selected a larger model with a gentler schedule and VRMSE fell from 0.022886 to 0.004875, a further factor of 4.7. A fixed cap favours configurations that are cheap per step or improve quickly, so it measures model size, optimisation speed, and duration jointly (§4).

## References

- De Florio et al. 2024. Quantification of total uncertainty in the physics-informed reconstruction of CVSim-6 physiology. https://arxiv.org/abs/2408.07201
- Gupta and Brandstetter 2022. Towards Multi-spatiotemporal-scale Generalized PDE Modeling. https://arxiv.org/abs/2209.15616
- Hao et al. 2023. PINNacle: A Comprehensive Benchmark of Physics-Informed Neural Networks for Solving PDEs. https://arxiv.org/abs/2306.08827
- Kochkov et al. 2021. Machine learning accelerated computational fluid dynamics. https://arxiv.org/abs/2102.01010
- Koehler et al. 2024. APEBench: A Benchmark for Autoregressive Neural Emulators of PDEs. https://arxiv.org/abs/2411.00180
- Koohy et al. 2026. A Physics-Conditioned Neural Operator for Generalization of Atrioventricular Valve Mechanics across Pressure and Tissue Properties. https://arxiv.org/abs/2609.23826
- Luo et al. 2023. CFDBench: A Large-Scale Benchmark for Machine Learning Methods in Fluid Dynamics. https://arxiv.org/abs/2310.05963
- McGreivy and Hakim 2024. Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations. https://arxiv.org/abs/2407.07218
- Naghavi et al. 2026. Rapid prediction of cardiac activation in the left ventricle with geometric deep learning: a step towards cardiac resynchronization therapy planning. https://pmc.ncbi.nlm.nih.gov/articles/PMC12992576/
- Ohana et al. 2024. The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning. https://arxiv.org/abs/2412.00568
- Pegolotti et al. 2024. Learning Reduced-Order Models for Cardiovascular Simulations with Graph Neural Networks. https://pmc.ncbi.nlm.nih.gov/articles/PMC10886437/
- Pfaller et al. 2021. Automated generation of 0D and 1D reduced-order models of patient-specific blood flow. https://arxiv.org/abs/2111.04878
- Pincha et al. 2026. Performance of Neural Operator Baselines on 'The Well' Dataset. https://arxiv.org/abs/2610.33967
- Psaros et al. 2022. Uncertainty Quantification in Scientific Machine Learning: Methods, Metrics, and Comparisons. https://arxiv.org/abs/2201.07766
- Roache 1997. QUANTIFICATION OF UNCERTAINTY IN COMPUTATIONAL FLUID DYNAMICS. http://ftp.demec.ufpr.br/CFD/bibliografia/erros_numericos/Roache_1997.pdf
- Salvador et al. 2023. Real-time whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://arxiv.org/abs/2306.05321
- Takamoto et al. 2022. PDEBENCH: An Extensive Benchmark for Scientific Machine Learning. https://arxiv.org/abs/2210.07182
- Tran et al. 2026. PhysCARD: Physics-Grounded Reaction-Diffusion Learning for Long-Horizon Electrophysiology Simulation in Cardiac Digital Twins. https://arxiv.org/abs/2611.39819
