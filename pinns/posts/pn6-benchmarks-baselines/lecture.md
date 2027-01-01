# Comparison of learned and classical solvers

Source: https://xserban.github.io/folia/pinns/posts/pn6-benchmarks-baselines/ · Version 0.31 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Takamoto et al. 2022, Appendix B Detailed metrics description], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains when a trained network is worth its cost: how it is compared fairly with a classical solver, what has to be counted, and after how many patients the training has paid off. It also places the evidence of all six lectures side by side. The lecture can be read on its own. It refers to Lecture 1 for physics-informed networks and to Lecture 2 for operators.*

## Introduction

Reports on neural networks for physical simulations often contain a sentence of the form: the network is a thousand times faster than the solver. The sentence can be true and still not help anyone who has to decide. It usually compares one query of a trained network with one run of a solver. It does not say how accurate the solver was, whether a cheaper solver would have been sufficient, or how much time went into the training data before the first query.

The question of the series was what a network that knows the equations can tell us about the flow in an artery, how wrong it can be, and when it is worth its cost against a classical solver. This last lecture treats the third part. It calculates the cost of a complete project, compares it with the cheapest classical method that is accurate enough, and expresses the result in patients: for how many patients does a trained operator repay its cost?

**Running example.** The artery of the series is straight, with a radius of 4 mm and a flow of 6 mL/s. For this artery neither a network nor a solver is needed, because an exact formula gives the velocity, the pressure gradient, and the wall shear stress in microseconds (see Lecture 1 §1). A comparison of costs becomes meaningful only for a vessel without such a formula. In this lecture the artery therefore has a narrowing, as in Lecture 4, and its shape differs from patient to patient. The flow has to be computed in three dimensions.

For each patient, the flow, the viscosity, and the position of the wall are uncertain. To find out how this affects the wall shear stress, the calculation is repeated 500 times with different values. A clinic can do this with a solver, or it can train an operator once and use it for all patients.

The artery is made up and describes no patient or dataset. The run times, errors, and numbers of runs in this example are our own round choices. They show how the result depends on the assumptions, and they are not measurements of a particular program. A real project adds difficulties that the example leaves out, such as branches, a moving wall, an uncertain shape, and the work of preparing each case.

**Outline.** §1 examines what an error of a given percentage means. §2 compares a network and a solver at the same accuracy and asks how strong the solver was. §3 applies the same question to comparisons between networks. §4 introduces simplified models of vessels, which are often the more serious rivals. §5 contains the main calculation, with every cost and the assumptions that decide the result. §6 turns to the estimation of unknown quantities from measurements, for which the rival is a different one. §7 collects the questions in a checklist and applies it to an operator for heart valves from the literature. §8 places the evidence of all six lectures side by side.

**To remember.** Ask of every reported speed ratio: faster than which method, at which accuracy, and after how many runs? If one of the three is missing, the number cannot support a decision.

## 1. Measures of error

**In short.** An error in percent depends on what it is divided by. A flat line in place of a pressure curve has an error of 15% by one common measure and of 100% by another. Before two methods are compared, the measure has to be fixed, together with its value for a trivial prediction and the quantity that is needed in the end.

A comparison at equal accuracy requires a number for the accuracy. For fields and curves, this is usually the root mean square of the error, divided by something that makes it independent of the unit. Two divisors are common. The first is the size of the correct values themselves, as in the normalised error of PDEBench [Takamoto et al. 2022, Appendix B Detailed metrics description]:

$$
\mathrm{nRMSE} = \frac{\lVert p_\text{pred} - p\rVert}{\lVert p\rVert} .
$$

The second is the variation of the correct values around their mean $\bar p$, as in the variance-scaled error [Ohana et al. 2024, E.3 Metrics] of the benchmark The Well, called VRMSE:

$$
\mathrm{VRMSE} = \frac{\lVert p_\text{pred} - p\rVert}{\lVert p - \bar p\rVert} .
$$

### A flat line in place of a pressure curve

In a large artery, the pressure varies around a high mean. We take a simplified curve, a sine wave with a mean of 93 mmHg that rises and falls by 20 mmHg in the course of a beat. The first prediction is a flat line at 93 mmHg. It contains nothing about the beat. Its error is 15% by the first measure and 100% by the second.

> **Calculation.** Flat line for a sine wave with a mean of 93 mmHg and a swing of 20 mmHg up and down: Root mean square of the error: 20 ÷ √2 = 14.1 mmHg; Root mean square of the pressure: √(93² + 14.1²) = 94.1 mmHg; Relative to the pressure: 14.1 ÷ 94.1 = 15%; Relative to the variation: 14.1 ÷ 14.1 = 100%

A second prediction has the correct shape, but rises and falls by 18 mmHg only. Its error is 1.5% by the first measure and 10% by the second. The pulse pressure, the difference between the highest and the lowest value, is also 10% too low. A reader who is interested in the pulse pressure is therefore misled by the 1.5%.

> **Calculation.** Curve with a swing of 18 instead of 20 mmHg: Root mean square of the error: 2 ÷ √2 = 1.4 mmHg; Relative to the pressure: 1.5%; Relative to the variation: 10%

**Figure 1.** The same prediction has a small error by one measure and a large one by the other. Left: a pressure curve, a flat line at its mean, and a prediction with too small a swing. Right: the errors of both predictions, divided by the size of the pressure and by its variation. *Try:* lower the mean pressure. The first measure rises although the curves keep their shape, and the second does not change. *Simplified:* the pressure curve is a sine wave with made-up values.

The authors of The Well prefer the second measure for quantities such as pressure, whose mean is often far from zero [Ohana et al. 2024, Section 4 Benchmark]. Its value for the trivial prediction is known: a constant at the mean has an error of 100%. The first measure is not wrong. It answers a different question, which is relevant if the level of the pressure matters more than its variation.

**To remember.** Calculate the error of a trivial prediction, such as the mean, with the same measure. A model that is only a little better than that has learned little, however small its percentage looks.

### Error of what, and against what

Two further choices affect every comparison in this lecture.

The first is the quantity. An average over the whole field can be small although the few values near the wall, on which the wall shear stress depends, are wrong. Lecture 4 §3 contains an extreme example, a velocity field with the correct flow and no wall shear stress at all. If a decision depends on the highest wall shear stress in the narrowing, the error of this one number has to be reported beside the average.

The second is the reference. In most studies the reference is the solver that produced the training data. An error of 1% then means that this solver was reproduced within 1%. Its own error, caused by the mesh or by an assumed wall, is not included. For the mesh it can be estimated by a refinement study. The calculation is repeated on several meshes, and the change of the result indicates the remaining error (see the background module M2 §11).

**To remember.** Choose the quantity on which the decision depends, and compare all methods by its error. State whether the reference is a measurement, an exact solution, or another computation.

## 2. Equal accuracy and a strong baseline

**In short.** A solver can be made faster by accepting a larger error. A comparison is therefore meaningful only at equal accuracy or at equal time, and against a method that is efficient for the problem. In our example a ratio of 16,000 shrinks to 1,600 in this way. A systematic review of flow problems found a weak baseline in 60 of the 76 papers that claimed to outperform a classical method.

An operator trained on simulations is usually compared with the solver that produced them. This solver was run on a fine mesh, because training data should be accurate. The operator does not reach this accuracy. The comparison thus sets a fast and less accurate method against a slow and more accurate one.

### The same solver on a coarser mesh

In our example, the solver takes 800 s for one run on the fine mesh and has an error of 0.215%, measured against the exact solution of the equations. The trained operator takes 0.05 s and has an error of 1%. The ratio of the times is 16,000.

A clinic that is satisfied with 1% has no reason to run the solver on the fine mesh. We assume that the solver is of second order, which means that its error falls to a quarter if the cells are half as long, and that its time is proportional to the number of cells. An error of 1% is then reached on a coarser mesh in 80 s. The ratio at equal accuracy is 1,600, a tenth of the first one.

> **Calculation.** Time of the solver for an error of 1%: Edges of the cells 2.15 times longer: error × 2.15² = 4.64, from 0.215% to 1%; Number of cells and time ÷ 2.15³ = 10, from 800 s to 80 s

> **Calculation.** Ratio of the times for one run: Fine mesh: 800 s ÷ 0.05 s = 16,000; Mesh with the same error as the operator: 80 s ÷ 0.05 s = 1,600

**Figure 2.** At equal accuracy the advantage of the operator is ten times smaller than against the fine mesh. The line shows the solver on finer and finer meshes, with time to the right and error upwards. The single point is the operator. The dashed line leads to the fine mesh, and the solid one to the mesh with the same error. *Try:* give the operator a larger error. The first ratio remains, and the second one falls. *Simplified:* times and errors are made up, and preparing the mesh is not counted.

The factor of ten depends on the solver. With a method of first order it would be a hundred and the fair ratio 160, and with one of third order the fair ratio would be about 3,450. It can therefore not be transferred to another problem. It has to be measured by running the solver on several meshes.

> **Calculation.** The same with another order of the solver, fine mesh unchanged at 800 s and 0.215%: First order: cells 4.64 times longer, 8 s for 1%, ratio 160; Third order: cells 1.67 times longer, 172 s for 1%, ratio about 3,450

**To remember.** Before a speed ratio is accepted, coarsen the solver until its error equals that of the network, in the quantity that is needed, and measure its time there.

#### Order, dimension, and the fair ratio (research level)

Let the error of the solver be proportional to $h^p$, with the cell length $h$ and the order $p$, and its time to $h^{-d}$. For a steady flow in three dimensions $d = 3$, if the time is proportional to the number of cells. For a pulsating flow whose time step has to be shortened together with the cells, as the Courant condition requires of explicit methods, $d = 4$. Eliminating $h$ gives the time for an error $e$, starting from a fine mesh with the time $t_\text{f}$ and the error $e_\text{f}$:

$$
t(e) = t_\text{f} \left(\frac{e}{e_\text{f}}\right)^{-d/p} .
$$

The ratio at equal accuracy is thus smaller than the ratio against the fine mesh by the factor $(e/e_\text{f})^{d/p}$. For $p = 2$ and an error 4.64 times larger, this is 10 with $d = 3$ and 21.5 with $d = 4$, so the ratio of our example would fall to about 740 in the second case. The same factor appears in the break-even $Q^{*}$, the number of runs after which the training is repaid (§5). If the $N$ training runs come from the fine mesh and dominate the cost, then $Q^{*} \approx N\,(e/e_\text{f})^{d/p}$. A solver whose time grows faster than the number of cells has a larger $d$ and gains more from a coarser mesh. The law holds only on meshes that are fine enough for the error to follow the power of $h$.

> **Calculation.** Exponent for a pulsating flow: 4.64^(4 ÷ 2) = 21.5; Solver at 1%: 800 s ÷ 21.5 = 37 s; Ratio 37.1 s ÷ 0.05 s = 743

**To remember.** Take $p$ and $d$ from runs on at least three meshes of your own problem. The nominal order of a method is often not reached near a wall with a complicated shape.

### Two rules and what follows from them

McGreivy and Hakim formulate this as the first of two rules: compare at equal accuracy or at equal run time [McGreivy and Hakim 2024, Section 2 Weak baselines]. The second rule is to compare with an efficient method for the problem [McGreivy and Hakim 2024, Section 2 Weak baselines]. A slow classical method makes every network appear fast.

They applied both rules in a systematic review of networks for flow equations. Of 82 papers that compared the speed with a classical method, 76 claimed to outperform it [McGreivy and Hakim 2024, Section 2 Weak baselines]. In 60 of these 76, or 79%, the baseline was weak by at least one rule [McGreivy and Hakim 2024, Section 2 Weak baselines]. For 14 papers it was judged to be strong [McGreivy and Hakim 2024, Section 2 Weak baselines], where a rule counted as satisfied also if the reviewers were unsure [McGreivy and Hakim 2024, Section 2 Weak baselines]. For the remaining two, the authors suspected a weak baseline without being certain.

The authors then repeated the comparisons of ten papers with a stronger classical method. In seven of the ten the classical method was better than the network [McGreivy and Hakim 2024, Section 2 Weak baselines]. In the three others the advantage of the network remained but became smaller.

**Figure 3.** With a stronger classical method, large advantages became small ones or turned into disadvantages. Each row is one of the ten papers that McGreivy and Hakim examined again. Open circles show the ratio claimed in the paper, and filled ones the ratio with the stronger baseline. Values to the right of 1 mean that the network was faster. *Simplified:* four rows contain words, because the review gives one of the two results or both without a ratio of times.

The review has limits that its authors state. It covers forward problems in fluid mechanics only [McGreivy and Hakim 2024, Section 4 Limitations], and physics-informed networks were excluded, because classical methods are already known to outperform them on forward problems [McGreivy and Hakim 2024, Section 2 Weak baselines] (§6). The repeated comparisons concern equations in one and two dimensions on simple domains [McGreivy and Hakim 2024, Section 2 Weak baselines]. Whether the proportion is similar for blood flow has not been examined there.

The published results may also be a favourable selection. The authors also drew a separate random sample of papers on machine learning for differential equations. Of the 232 abstracts in it that mention positive or negative results, 94.8% mention only positive ones [McGreivy and Hakim 2024, Section 3 Reporting biases]. The authors consider a bias in reporting likely but write that they have evidence and no proof [McGreivy and Hakim 2024, Section 4 Limitations].

**To remember.** A weak baseline does not show that a network is useless. It shows that the advantage is still unknown. Ask an expert in the classical method which solver is normally used for this problem, and repeat the comparison with it.

### The hardware

Networks run on graphics processors (GPUs), and many solvers on ordinary processors (CPUs). Part of a ratio can be due to the hardware. McGreivy and Hakim lay down no fixed rule. They write that comparisons with a GPU, or another accelerator of one kind, on both sides are usually the fairest [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’], that comparisons involving CPUs can be fair in some contexts, and that authors should justify their choice.

The heart model PhysCARD, whose built-in constraints Lecture 4 §7 describes, is an example with equal hardware. Its authors tested it on simulated hearts. The reference solver, openCARP, used the same GPU as the network [Tran et al. 2026, Table 6]. For each simulated millisecond the solver needed 1.21 to 4.96 s and the network 7 to 47 ms, a ratio of 106 to 168 depending on the mesh [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency]. The hardware is thus no explanation here. The accuracy still is a possible one. The solver served as the reference, and on the finest mesh the voltage of the network deviated from it by 7.2 mV [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency] (root mean square over a complete simulation). A run of the solver with an error as large as that is not reported in the passage. The ratio also leaves out the training and the simulations for it.

**To remember.** State the processor, the number of cores, and the error on both sides. If the solver cannot use a GPU, say so, and give the ratio as that of the two programs in practice and not of the two methods.

## 3. Untuned learned baselines

**In short.** Networks are also compared with other networks, and there the baseline can be weak for a different reason: its settings have hardly been adjusted. In one study, some tens of settings were tried for each task, each training limited to twelve hours as in the published table. The best one beat the published values of the same kind of network on 15 of 17 tasks. A new network that beats a published value may therefore owe its lead to the adjustment and not to its design.

A paper that proposes a new network usually compares it with older ones. The settings of the new network, such as the number of layers, the width, and the learning rate, have been adjusted by its authors over weeks. For the older ones, a published value is often taken from a table. The difference then has two possible causes, the design and the effort.

The benchmark The Well offers such a table. It collects simulations from many fields of physics and gives values for four networks, two of them Fourier neural operators (see Lecture 2 §2). The authors limited the training to twelve hours on one GPU [Ohana et al. 2024, Section 4 Benchmark] and state that the settings are not meant to show the best possible performance [Ohana et al. 2024, Section 4 Benchmark].

Pincha et al. adjusted one of the two operators, the TFNO, separately for each task (Pincha et al. 2026). Each training had the same limit of twelve hours, but the number of trainings was not equal. Pincha et al. tried some tens of settings for each task [Pincha et al. 2026, Section 2.5 Extent of the Hyperparameter Search], whereas the authors of The Well had varied only the learning rate, in five steps [Ohana et al. 2024, E.1 Standard Methodology]. In another respect, Pincha et al. made the task harder for their network, which received one time step as input, where the published ones received up to four [Pincha et al. 2026, Section 1 Introduction, ‘In this paper’]. Even so, it was better than both published operators on 15 of 17 tasks [Pincha et al. 2026, Section 3.1 Updated Performance, ‘Overall performance’].

| Task                      | Published error ÷ adjusted error, same network | The same against the best of four published networks |
|:--------------------------|-----------------------------------------------:|-----------------------------------------------------:|
| Convection between plates |              4.3 [Pincha et al. 2026, Table 1] |                                                  4.3 |
| Shear flow                |               17 [Pincha et al. 2026, Table 1] |                                                  9.6 |
| Sound in a maze           |               22 [Pincha et al. 2026, Table 1] |                                                  0.7 |
| Magnetised gas            |              1.7 [Pincha et al. 2026, Table 1] |                                                  0.8 |
| Envelope of a star        |              0.9 [Pincha et al. 2026, Table 1] |                                                  0.9 |

Five of the 17 tasks in Pincha et al., chosen by us to show the range. Values above 1 mean that the adjusted network was better.

The last column shows the limit of the result. On some tasks a published network of another kind remained better than the adjusted operator. The authors therefore do not claim that the operator is the best design. Their claim concerns the table: beating a published value alone is no evidence for a better design [Pincha et al. 2026, Section 1.1 Scope and Interpretation of the Results].

The limit of twelve hours matters as well. Seven of the 17 trainings were still improving when they were stopped [Pincha et al. 2026, Section 3.2 Termination Status and Compute Saturation]. For the maze, a new search with a limit of 36 hours, which also led to other settings, reduced the error by a further factor of 4.7 [Pincha et al. 2026, Section 3.3 Beyond the Fixed Budget, ‘The reachable error continues to fall’]. A fixed time thus favours networks that learn quickly over those that would be more accurate in the end. Each setting was trained only once [Pincha et al. 2026, Section 2.5 Extent of the Hyperparameter Search], so that small differences may be due to the random start. The study is a preprint by one group on one benchmark.

**To remember.** Compare networks with the same number of trials, the same training time, and several random starts for each. If a paper does not say how its baselines were adjusted, treat its lead over them as provisional.

The search for good settings is also a cost. It appears again in §5, where it is added to the training.

## 4. Reduced models of vessels

**In short.** For pressure and flow in vessels, simplified models without a network exist that run in a minute or a few minutes on one processor. In one study of 72 vessel models, their pressures differed from those of a three-dimensional simulation by about 2% on average, and by more at the peak of the heartbeat. If only pressure and flow are needed, such a model is the rival that a network has to beat. For local quantities such as the wall shear stress it is no substitute.

The solver of §2 calculated the flow in three dimensions. Physics allows a simplification that involves no training. A *one-dimensional* (1D) model describes a vessel by its cross-sectional area, its mean velocity, and its pressure along the centre line. A *zero-dimensional* (0D) model goes further and treats each piece of vessel like a component of an electric circuit, with a resistance, an inertia, and a capacity to store blood (see the background module M5 §13).

### Accuracy and time

Pfaller et al. generated both kinds of model automatically from the three-dimensional shapes of 72 vessel models and compared them with three-dimensional simulations with rigid walls (Pfaller et al. 2021). The shapes include vessels of the brain, the lungs, and the heart, and the aorta, many of them diseased [Pfaller et al. 2021, Section 3.1 Vascular Model Repository].

|                                                    |                            1D model |                            0D model |
|:---------------------------------------------------|------------------------------------:|------------------------------------:|
| Average error of the pressure                      | 1.8% [Pfaller et al. 2021, Table 1] | 2.1% [Pfaller et al. 2021, Table 1] |
| Average error of the flow                          |                                3.4% |                                3.9% |
| Error of the pressure at the peak of the heartbeat |                                4.2% |                                5.2% |
| Largest error of the flow during the beat          |                                 11% |                                 13% |
| Run time on one processor                          |                             4.9 min |                            0.84 min |

Means over 72 models, at the ends of the vessels, from Pfaller et al. The pressure errors are divided by the mean pressure and the flow errors by the difference between the highest and the lowest flow, so the two cannot be compared with each other (§1).

A three-dimensional simulation took about two days [Pfaller et al. 2021, Section 3.2 Computational performance] on 48 processor cores [Pfaller et al. 2021, Section 2.1 3D modeling]. The authors tested their own software, and the reference is a simulation, not a measurement. The averages hide the difficult cases. In models with many branchings one after the other the errors were high [Pfaller et al. 2021, Section 3.3 Approximation quality]. In a model of a small animal with a severe artificial narrowing, the pressure fell by 37 mmHg in the three-dimensional simulation, by 32 in the 1D model, and by 27 in the 0D model [Pfaller et al. 2021, Section 3.3 Approximation quality]. Reduced models also do not show local variations of the wall shear stress [Pfaller et al. 2021, Section 1 Introduction].

In the example, the choice of the rival therefore depends on the question. If the clinic asks for the mean pressure in front of the narrowing, a 0D model that runs in a minute is the first candidate, and training an operator may be superfluous. Its error has to be checked for narrowed vessels first, because in the severe narrowing above the 0D model missed 10 of the 37 mmHg. If it asks for the wall shear stress in the narrowing, the rival is the three-dimensional solver on a mesh that is just fine enough. The calculation in §5 assumes the second question.

**To remember.** Start with the quantity that the decision requires. If a 1D or 0D model provides it with an acceptable error, compare the network with this model and not with a three-dimensional simulation.

### A network against a 1D model

Pegolotti et al. made this comparison (Pegolotti et al. 2024). They trained a graph network on three-dimensional simulations to predict pressure and flow along the centre lines, and compared it with a 1D model on three shapes. Both performed well on the vessels of the pelvis, and the network was more accurate on those of the lungs and on a narrowed aorta [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models]. Averaged over all simulations, the errors of the network were lower on all three shapes [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models]. The authors tested their own network. They state errors below 3% [Pegolotti et al. 2024, Abstract] for it if there are enough training data, and show those of the 1D model only in figures.

The times were less clear. The network was about as fast as the 1D model on the pelvis and slower on the narrowed aorta [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models]. On the lungs, one beat took 60.6 s with the 1D model and about 4 s with the network [Pegolotti et al. 2024, 5.2. Comparison against physics-based one-dimensional models]. The article speaks of orders of magnitude, and the numbers give a factor of 15. The time for the training and for the three-dimensional simulations is not part of it. The network ran on the processor of a laptop [Pegolotti et al. 2024, 5. Results]. For the 1D model the article names none. In addition, the training cases belonged to the same shapes, with changed inflow and changed conditions at the outlets [Pegolotti et al. 2024, Three-dimensional simulation]. On this evidence, the gain is one of accuracy, above all in difficult shapes, and one of time in one shape out of three.

> **Calculation.** One-dimensional model against graph network, one heart beat: 60.6 s ÷ 4.0 s = 15

**To remember.** A network trained on three-dimensional simulations can correct what a 1D model leaves out, for example losses at branchings. Test this on shapes that were absent from the training, since otherwise the comparison favours the network.

### Reduced models obtained from data

Lecture 2 §8 describes a further kind of reduced model, which represents the solution by a few patterns taken from solved cases. Here only its cost is of interest.

In the comparison by Bhattacharya et al., a reduced basis method and a network had very similar errors on a problem of flow through a porous medium. For 5,000 cases, the reduced basis method needed about 28 hours in total and the network 28 minutes [Bhattacharya et al. 2020, 4.3. Darcy Flow], without parallel computing. This is a factor of 60. The network is the authors’ own. The passage gives no values for the errors, does not name the processor, and does not say whether the simulations for the training are included. Both methods need them.

> **Calculation.** Time for one of 5,000 cases, from the reported total of preparation and use: Reduced basis: 28 h ÷ 5,000 = 20 s; Network: 28 min ÷ 5,000 = 0.3 s; Ratio 28 h ÷ 28 min = 60

Westermann et al. separate three costs: the number of solver runs, the preparation or training, and the evaluation [Westermann et al. 2026, Section 6.3 Performance]. On their two simulated problems, the order of the methods changed with the kind of cost. Neural operators took much longer to prepare [Westermann et al. 2026, Section 6.3 Performance, ‘6.3.4 L μ 2 L^2mu -error vs training time t T tT’], while one polynomial method required almost no preparation. The times in use are shown for one of the two problems, diffusion. There, for low accuracy, all methods except the Fourier neural operator were similarly fast in use [Westermann et al. 2026, Section 6.3 Performance, ‘6.3.3 L μ 2 L^2mu -error vs evaluation time t E tE’]. For high accuracy, the Fourier neural operator was the choice for rough inputs and the polynomial method for smooth ones. The study is a preprint, its results are shown as graphs without numbers for the times, and the solver runs are not included in the times [Westermann et al. 2026, Section 6.3 Performance, ‘6.3.4 L μ 2 L^2mu -error vs training time t T tT’].

**To remember.** Ask for three costs separately: solver runs, preparation, and use. A method that is slow in one of them can still be the best choice for a small number of patients.

## 5. Full cost and break-even

**In short.** A trained operator has cost a great deal before the first patient, mostly for the simulations from which it learned. In our example, with made-up costs and 500 runs for each patient, it repays this cost after 21 patients if it replaces the solver on the fine mesh, and after about 206 if it is compared with the same solver at equal accuracy. With cheaper and less accurate training data the number falls to between 25 and 72. The accuracy of the rival, the mesh of the training data, and the number of runs for each patient decide the result. For an operator for arteries, described in a preprint, the result by our calculation depends on what is counted. It is between about 66,000 and 237,000 subjects if the hours of all processors are added, and about 1,900 if only the elapsed time counts and the solver runs on a single core. The data set of the operator had 1,783 cases.

### The formula

Before the first query, an operator causes three costs: the simulations for the training, $C_\text{data}$, the training itself, $C_\text{train}$, and the search for suitable settings, $C_\text{search}$. After that, each query takes the time $t_\text{op}$. The solver has no cost in advance and takes the time $t_\text{solver}$ for each run. After $Q$ runs, both have taken equally long if

$$
C_\text{data} + C_\text{train} + C_\text{search} + Q\,t_\text{op} = Q\,t_\text{solver} .
$$

Solving for $Q$ gives the number of runs after which the operator has repaid its cost, the *break-even*:

$$
Q^{*} = \frac{C_\text{data} + C_\text{train} + C_\text{search}}{t_\text{solver} - t_\text{op}} .
$$

McGreivy and Hakim recommend that this number be reported in every study [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’]. They define the time of the solver as that at equal accuracy [McGreivy and Hakim 2024, Section 6.1 Systematic review, ‘6.1.4 Criteria for evaluating baselines’]. The search for the settings is our addition to their formula. If the operator is not faster than the solver, there is no break-even at all.

**To remember.** The denominator is the time saved in each run. As soon as the operator is much faster than the solver, making it faster still changes almost nothing. Only the cost in advance and the time of the rival matter.

### The example in patients

The clinic lets its operator learn from 10,000 runs of the solver on the fine mesh, with different shapes, flows, and viscosities. The training takes 12 hours, and four further trainings were needed to find the settings. Together this amounts to 2,282 hours, of which 97% are the simulations. Each patient requires 500 runs.

> **Calculation.** Cost before the first patient: Training data: 10,000 × 800 s = 8,000,000 s = 2,222 h; Training 12 h, search 4 × 12 h = 48 h; Sum 2,282 h, of which data 97%

**Against the solver on the fine mesh.** The break-even lies at 10,271 runs, which is reached with the 21st patient. The number is close to the 10,000 training runs, and this is no coincidence. If the training data come from the solver that is to be replaced, each training run costs as much as one run saved.

> **Calculation.** Break-even against the fine solver: Saved per run: 800 s − 0.05 s = 799.95 s; 8,216,000 s ÷ 799.95 s = 10,271 runs; ÷ 500 runs per patient = 20.5, so the 21st patient

**Against the solver at equal accuracy.** The rival now takes 80 s (§2). The operator still has to repay the same cost, but saves only a tenth in each run. The break-even rises to about 206 patients.

> **Calculation.** Break-even against the solver of equal accuracy: 8,216,000 s ÷ (80 s − 0.05 s) = 102,764 runs; ÷ 500 = 205.5, so about 206 patients

If only the training time were counted, the operator would appear to have paid off after 54 runs, before the calculations for the first patient are finished.

> **Calculation.** Training time alone against the fine solver: 43,200 s ÷ 799.95 s = 54 runs

**Figure 4.** The operator repays its cost where its line crosses that of the solver. Both axes are logarithmic: patients to the right, total computing time upwards. The line of the operator is flat for a long time, because almost all of its cost arises in advance. *Try:* choose the coarse mesh for the training data, then change the number of runs for each patient. *Simplified:* all times are made up. Hours of CPU and GPU are counted alike, and the operator keeps an error of 1% whatever data it was trained on.

The speed of the whole project can be stated as a ratio too: the time of the fine solver for all patients divided by the time of the operator with all costs. For one patient it is 0.05, so that the operator is twenty times slower. For 100 patients it is 4.9, and for 1,000 patients 49. Even half of the ratio of 16,000 for a single query would be reached only after more than 300,000 patients.

> **Calculation.** Time of the fine solver ÷ time of the operator with all costs: 1 patient: 400,000 s ÷ 8,216,025 s = 0.05; 100 patients: 4.9; 1,000 patients: 400,000,000 s ÷ 8,241,000 s = 49; Half of 16,000: when the runs of the operator take as long as the cost in advance, 8,216,000 s ÷ 0.05 s ÷ 500 = 328,640 patients

**To remember.** If the training data come from the solver that is to be replaced, expect the break-even at about as many runs as there were training cases. Against a faster rival it lies later, in proportion to the ratio of the solver times.

### Which assumptions decide

**Mesh of the training data.** If the clinic is satisfied with 1%, it might also generate the training data on the coarser mesh. The cost in advance falls to an eighth. If the error of the operator remained at 1%, the break-even against the fair rival would be reached after 25 patients. This assumption is too favourable, however. The data now have an error of 1% themselves, and the network adds its own. In the worst case the errors add to 2%. The fair rival is then a solver with an error of 2%, which takes only 28 s, and the break-even lies at 72 patients. Cheap data thus help in both cases, but the error of the operator against the exact solution has to be measured again.

> **Calculation.** Training data from the mesh that takes 80 s: Cost: 10,000 × 80 s + 216,000 s = 1,016,000 s; Error of the operator still 1%: ÷ 79.95 s = 12,708 runs = 25.4 patients; Errors of data and network add to 2%: solver with 2% needs 28.3 s, 1,016,000 s ÷ 28.23 s = 35,985 runs = 72 patients

**Accuracy and order of the rival.** With a solver of first order, which would reach 1% in 8 s, the break-even would be at about 2,070 patients. With one of third order, it would be at 95. The result for the rival thus varies by a factor of twenty, although the operator is the same.

**Runs for each patient.** With 50 instead of 500 runs, ten times as many patients are needed. With 5,000 runs, 21 patients are sufficient even against the fair rival. The number of runs depends on the task. With a single run for each patient, the fair rival would be overtaken only after about 100,000 patients.

**Number of training cases.** If 1,000 runs were sufficient, the break-even against the fair rival would fall from 206 to 25 patients. This is the main economic argument for methods that learn from fewer cases, such as an additional loss from the equation (see Lecture 2 §6).

> **Calculation.** One assumption changed at a time, solver of equal accuracy: 50 or 5,000 runs per patient: 2,055 or 20.6 patients; 1,000 training runs: 1,016,000 s ÷ 79.95 s ÷ 500 = 25 patients; Solver of first order, 8 s: 2,067 patients; Solver of third order, 172 s: 95 patients

**Cases returned to the solver.** An operator should give no answer for inputs that are unlike its training cases, and the solver then has to compute them (see Lecture 5 §6). Suppose that this happens in a quarter of the runs, a share that we made up. Each of these runs costs the time of both, so the average saving falls from 80 s to 60 s, and the break-even against the fair rival rises from 206 to 275 patients. It rises further if the returned cases are the ones for which the solver takes longest.

> **Calculation.** Break-even with a quarter of the runs returned to the solver: Average cost of a run with the operator: 0.05 s + 0.25 × 80 s = 20.05 s; Saved per run: 80 s − 20.05 s = 59.95 s; 8,216,000 s ÷ 59.95 s = 137,048 runs; ÷ 500 = 274.1, so the 275th patient

A further assumption is hidden in the word *once*. The operator is trained once and then used for every patient. This holds only if all patients lie within the range of the training, including the shapes of their vessels (see Lecture 2 §5 and §7). Each new group that requires further simulations and a new training adds to the cost in advance.

**To remember.** Give a break-even as a range, and name the assumption behind each end. Three questions suffice for a first estimate: how accurate must the result be, how many runs does a patient need, and how many patients resemble the training cases?

### An operator for arteries from the literature

In a preprint, Zhao et al. provide the numbers for a tree of 55 arteries, whose accuracy Lecture 2 §5 discusses (Zhao et al. 2026). The rival is a 1D solver and thus already a fast one. It needs 113 s for one subject [Zhao et al. 2026, Table 6], and the operator, asked for one subject at a time, is 17 times faster [Zhao et al. 2026, Section 6.4 Network-Level Performance], with an error of about 1% for the pressure and 2% for the velocity against this solver. The operator ran on a GPU and the solver on one processor core, and the authors call the ratio a comparison of the two in use [Zhao et al. 2026, Appendix E Parallelized Throughput and Hardware-Usage Disclosure]. The time of a 1D calculation with an equal error is not given.

The cost in advance is stated: 35 hours on 200 processor cores for the training data and 20 hours of training [Zhao et al. 2026, Section 6.1 Experimental Setup, ‘Datasets’]. How many subjects repay it depends on how an hour of the GPU is weighed against an hour of a processor core. If an hour of each counts the same, the result by our calculation lies between about 66,000 and 237,000 subjects.

> **Calculation.** Break-even of the operator for a tree of 55 arteries, an hour of a GPU counted like an hour of a core: Saved per run: 113.3 s − 113.3 s ÷ 17.3 = 106.8 s; From the time of one case, if it holds for one core: 113.3 s ÷ 0.03 = 3,777 s, and 113.3 s for the reference, together 3,890 s = 34 runs of the solver; 1,783 cases × 3,890 s = 1,927 h, with 20 h of training 1,947 h, ÷ 106.8 s ≈ 66,000 runs, or 37 times the 1,783 cases; From the stated total, if all cores were busy: 35 h × 200 cores = 7,000 h, or 125 runs of the solver for each case; 7,000 h + 20 h = 7,020 h, ÷ 106.8 s ≈ 237,000 runs, or 133 times the 1,783 cases

The range is wide because the article allows two estimates of the cost of the data. The first starts from a single case. Each contains one run of the solver and, in addition, the repeated calculations by which the parts of the tree are matched to each other. This second part runs at 0.03 times the speed of the solver [Zhao et al. 2026, Table 6], so one case costs about as much as 34 runs, if the value holds for one core. The second estimate takes the stated total and assumes that all 200 cores were busy for 35 hours. One case then costs as much as 125 runs. The article does not explain the difference. Idle cores or discarded cases, for example, could cause it.

If the GPU hour counts for more, both numbers are higher still, as the folded box shows.

By both estimates, the break-even is far above the 1,783 cases of the data set, by a factor of 37 or 133. The rule that it is about the number of training cases does not apply, because a training case was much more expensive here than a run of the solver.

If only the elapsed time is counted, about 1,900 subjects are sufficient. This comparison favours the operator, however, because its training data were computed on 200 cores and the solver is restricted to one.

**To remember.** Check whether one training case costs as much as one run of the rival. If the preparation of the data is more expensive, the number of training cases underestimates the break-even.

The same operator in other units

| How the hours are counted             | One subject at a time | 128 subjects at once |
|:--------------------------------------|----------------------:|---------------------:|
| GPU hour = 1 core hour                |     66,000 to 237,000 |    62,000 to 224,000 |
| GPU hour = 10 core hours              |    160,000 to 542,000 |    71,000 to 240,000 |
| GPU hour = 60 core hours              |                 never |   139,000 to 365,000 |
| Elapsed time only, solver on one core |                 1,900 |                1,800 |

Subjects until the cost of the operator of Zhao et al. is repaid, by our calculation. In the first three rows, the lower number uses the time of one case, and the higher one the stated total. [Calculation: The same with other units, runs until the cost is repaid: Data: 1,927 h or 7,000 h of cores, training 20 h on a GPU; Time on the GPU for one run: 113.3 s ÷ 17.3 = 6.5 s, or 0.54 s with 128 at once; GPU hour = core hour: 1,947 h or 7,020 h, ÷ 106.8 s = 66,000 or 237,000, ÷ 112.8 s = 62,000 or 224,000; GPU hour = 10 core hours: 2,127 h or 7,200 h, ÷ 47.8 s = 160,000 or 542,000, ÷ 107.9 s = 71,000 or 240,000; GPU hour = 60 core hours: 60 × 6.5 s is more than 113.3 s, and 3,127 h or 8,200 h, ÷ 80.9 s = 139,000 or 365,000; Elapsed time, solver on one core: 55 h ÷ 106.8 s ≈ 1,900, ÷ 112.8 s ≈ 1,800; Solver on 200 cores, one subject on each: 113.3 s ÷ 200 = 0.57 s per subject]

The first two weights are examples. The third follows from a statement of the authors on the price: a computer with about 210 cores typically costs three to four times as much as the GPU, in purchase and operation [Zhao et al. 2026, Appendix E Parallelized Throughput and Hardware-Usage Disclosure], which makes one GPU hour worth between 50 and 70 core hours. From about 17 core hours upwards, a query for a single subject costs at least as much as a run of the solver, so the cost in advance is never repaid. If 128 subjects are computed at once and the numbers are stored with lower precision, one subject takes only 0.54 s on the GPU [Zhao et al. 2026, Appendix E Parallelized Throughput and Hardware-Usage Disclosure], with errors that are larger by about 0.2 percentage points. The operator is then the cheaper choice for each subject even at the third weight.

The last row counts elapsed time with 200 cores for the training data and one for the solver. If the solver also had 200 cores, with one subject on each, it would need 0.6 s for each subject on average. That is less than the 6.5 s of a single query and about as much as the 0.54 s, so hardly any time would be left to repay the preparation.

**To remember.** A break-even is incomplete without its unit. For the same study the number ranges from about 1,800 to never.

### Costs that hours do not show

The calculation adds hours of different machines. An hour on a GPU and an hour on one CPU core differ in price and energy, and the ratio depends on the place and the year. In our example, an hour of each was counted the same. If a GPU hour counts as ten solver hours, the 206 patients become 256, and the range of 25 to 72 with cheaper data becomes 74 to 213. The conversion matters little only if the simulations dominate the cost in advance and a query remains far cheaper than a run of the solver in the chosen unit. The hours of simulation and those of training should therefore be given separately, each with its processor.

> **Calculation.** Example of the clinic, one GPU hour counted as ten solver hours: Saved per run: 80 s − 10 × 0.05 s = 79.5 s; Data from the fine mesh: 2,222 h + 10 × 60 h = 2,822 h, ÷ 79.5 s ÷ 500 = 256 patients; Data from the coarse mesh: 222 h + 10 × 60 h = 822 h, ÷ 79.5 s ÷ 500 = 74 patients; The same if the errors add to 2%: 822 h ÷ (28.3 s − 0.5 s) ÷ 500 = 213 patients

Waiting time is another matter. The 2,222 hours of simulation can be spread over many machines and completed in a few days, long before the first patient arrives. A clinic that needs an answer within a minute may accept a higher total cost. This is a legitimate reason for an operator, but it is a different one, and it has to be stated as such. A solver can also be run in parallel for the 500 runs of a patient, which shortens the wait but not the total.

Finally, the hours of people are missing: the preparation of shapes and meshes, the choice of settings, and the checks. For the solver they arise with every patient, unless they are automated, and for the operator mostly in advance.

**To remember.** Decide first whether total cost or waiting time is the reason for an operator. The break-even answers only the first question.

Two published examples

**A physics-informed network without simulated data.** The network of Sun et al. learns the flow in narrowed or widened vessels for a range of viscosities or shapes from the equations alone, so that $C_\text{data}$ is zero (see Lecture 4 §7). The authors compare 40 s for one run of their solver on one processor core with less than 0.02 s of processor time for the network, and report a speed-up of 2,000 for 500 runs [Sun et al. 2019, Section 3.2 Blood Flow with Standardized Geometry, ‘3.2.4 Computational Cost of Uncertain…]. The training took about 3.5 hours on a GPU [Sun et al. 2019, Section 3 Numerical Results]. With this training, the break-even lies at 315 runs, and for the 500 runs of the study the ratio is 1.6 and not 2,000. The training times in the tables of the paper vary between 1.6 and 12 hours, depending on the vessel and the number of training points, which gives 140 to 1,070 runs. The authors tested their own network. They call its errors against the solver reasonably small, but these are about ten times larger for a narrowing of changing shape than in the other cases [Sun et al. 2019, Section 3.2 Blood Flow with Standardized Geometry, ‘3.2.3 Summary of Training and Predict…], in a measure of the authors that cannot be read as a percentage. The solver, OpenFOAM, used a fully converged calculation in two dimensions [Sun et al. 2019, Section 3.2 Blood Flow with Standardized Geometry, ‘3.2.4 Computational Cost of Uncertain…], and its time at the accuracy of the network is not given.

> **Calculation.** Break-even of Sun et al., CPU and GPU seconds counted alike: 3.5 h = 12,600 s, ÷ (40 s − 0.02 s) = 315 runs; Shortest and longest training in the tables, 5,731 s and 42,814 s: 143 and 1,071 runs; 500 runs: 20,000 s ÷ (12,600 s + 10 s) = 1.6

**A heart model with the data included.** Salvador et al. replaced a simulation of the whole heart of one patient by a small network that predicts pressures and volumes (Salvador et al. 2023). They state a ratio of 1,718 for the complete project [Salvador et al. 2023, Section 4 Discussion], and this number includes the 405 simulations for training and testing, which took almost 107 days on 512 cores [Salvador et al. 2023, Table 4]. The ratio is so large because the project required 704,000 evaluations for a sensitivity analysis [Salvador et al. 2023, Table 4]. Its unit is time, with 512 cores on one side and a single core for everything but the simulations on the other. By our formula the break-even lies at about 407 simulations. The search for the settings on 40 cores [Salvador et al. 2023, Appendix D Training of the Latent Neural Ordinary Differential Equations] is mentioned without a time. The authors tested their own network. On five test simulations, its pressures and volumes deviated from those of the full simulation by about 2 to 5% [Salvador et al. 2023, Section 3.1 Learning atrial and ventricular pressure-volume loops]. We found no time for a coarser simulation with an error of this size. The network belongs to the anatomy of one patient, so that the cost arises again for the next one.

> **Calculation.** Break-even of Salvador et al. in simulations, core hours not converted: 106 days 21 h of simulations and 10 h of training = 2,575 h; ÷ 6 h 20 min = 407 simulations

**To remember.** The size of a project ratio reflects the number of evaluations above all. For a project with 500 evaluations instead of 704,000, the second network would hardly have been worthwhile.

## 6. Inverse problems

**In short.** If an unknown quantity has to be estimated from measurements, a network for this one case competes with a solver that an optimiser calls repeatedly. In two studies with synthetic data, the solver was more accurate in most tests with noise. In one of them, however, the case in three dimensions had no clear winner: about a fifth of the runs of the solver failed, it needed far more memory, and more than a quarter of the networks ended at the edge of the allowed range. A network is also an option if the geometry or the conditions at the boundary are incompletely known.

So far, the operator replaced a solver that was run many times. A physics-informed network (PINN) as in Lecture 1 is trained for one case only, and there is no later use that could repay the training. Its competitor depends on the task.

For the *forward problem*, in which everything but the solution is known, it is a single run of a solver. Grossmann et al. compared both on six problems with one to three dimensions in space (Grossmann et al. 2023). In their study the networks did not outperform the finite element method in time and accuracy together [Grossmann et al. 2023, Section 7 Discussion and Conclusions]. The solver ran on a CPU and the training on a GPU [Grossmann et al. 2023, Section 3.1 Experimental Setup]. In favour of the networks, they sometimes gave the values at new points faster once they were trained, and in the only problem with three dimensions, a Poisson equation, they mostly reached the same or a better accuracy than the solver [Grossmann et al. 2023, Section 4.3 3D, ‘Results’], after a training that took 10 to 1,000 times longer. The equations of blood flow were not among the six problems, so for them the comparison remains to be made.

For an inverse problem, in which measurements are given and a parameter is unknown, the competitor is an optimiser that calls the solver again and again with changed parameters. Two studies made this comparison.

### An unknown viscosity

Jekic et al. estimated the viscosity from noisy velocities, once with a PINN and once with a finite element solver and a standard optimiser (Jekic et al. 2025). All data were synthetic, and in three dimensions they came from another solver [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.1 Specific experimental setup’]. The three test problems were Burgers’ equation in one dimension and a decaying vortex in two and three. Neither the solver nor the optimiser was tuned extensively [Jekic et al. 2025, Section 1.1 Contributions and outline].

| Problem                          | Accuracy of the velocity                                                                                                                                                                                                                                            |                                                                                                           Time of the PINN |                                                                                 Time of the solver with optimiser |
|:---------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------------------------:|
| Burgers’ equation, one dimension | PINN slightly better without noise [Jekic et al. 2025, Section 4.1 1D Burgers’ equation, ‘4.1.2 Results, 1D Burgers’ equation’], solver better at every level of noise [Jekic et al. 2025, Section 4.1 1D Burgers’ equation, ‘4.1.2 Results, 1D Burgers’ equation’] |                    110 s, GPU [Jekic et al. 2025, Section 4.1 1D Burgers’ equation, ‘4.1.2 Results, 1D Burgers’ equation’] |                                                                                                    25 s, one core |
| Vortex, two dimensions           | solver better on average [Jekic et al. 2025, Section 4.2 2D Taylor-Green Vortex, ‘4.2.2 Results, 2D Taylor-Green Vortex’]                                                                                                                                           | 6.6 h, one core and a GPU [Jekic et al. 2025, Section 4.2 2D Taylor-Green Vortex, ‘4.2.2 Results, 2D Taylor-Green Vortex’] |                                                                                                  11.2 h, 10 cores |
| Vortex, three dimensions         | solver better, but about 20% of its runs failed [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’]                                                                                                                    |                                                                                                                10.8 h, GPU | 19.9 h, 55 cores [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’] |

Results of Jekic et al., averages over repeated runs. A GPU was used for most of the PINN runs [Jekic et al. 2025, Section 3 General experimental setup], and the article does not say for which not.

The table compares the predicted velocity [Jekic et al. 2025, Section 3 General experimental setup], and not the viscosity, although the viscosity is the unknown. The two can lead to different judgements. In one dimension, the authors also put the viscosity found by the PINN into the solver. The velocities could then hardly be distinguished [Jekic et al. 2025, Section 4.1 1D Burgers’ equation, ‘4.1.2 Results, 1D Burgers’ equation’] from those of the solver with optimiser. This does not show that its viscosity was as good, because similar velocities can belong to different viscosities. The viscosities did differ. If the noise was as large as the largest velocity, the middle result of 30 runs was 45% too low with the PINN [Jekic et al. 2025, Table 40] and 10% too low with the solver. With five times this noise, it was 80% too low with the PINN and 73% too high with the solver, so that neither value was of use.

> **Calculation.** Viscosity in one dimension, true value 0.01 ÷ π = 0.00318, median of the deviations over 30 runs: Noise 1: PINN 0.001424 too low = 45%, solver 0.000314 too low = 10%; Noise 5: PINN 0.002549 too low = 80%, solver 0.002336 too high = 73%

In two dimensions, the solver was also better for the viscosity [Jekic et al. 2025, Section 4.2 2D Taylor-Green Vortex, ‘4.2.2 Results, 2D Taylor-Green Vortex’]. With the strongest noise, the error of the velocity was 0.0013 for the solver and 0.01 for the best PINN variant [Jekic et al. 2025, Abstract], for velocities of at most 1. The viscosity was on average 0.1% too high with the solver and 10% too low with the PINN [Jekic et al. 2025, Table 49].

> **Calculation.** Viscosity in two dimensions with the strongest noise, true value 0.1, averages over 30 runs: Solver: 0.00012 too high, ÷ 0.1 = 0.1%; PINN: 0.0098 too low, ÷ 0.1 = 10%

The case in three dimensions is not a clear victory. When the solver failed, it remained near its starting value, which would be easy to notice in practice [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’]. Of the PINNs, less than 1% failed in this way, but more than a quarter ended at the lowest value that was allowed [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’] and were not counted as failures, because the authors consider this value a decent estimate for the task. Even with its failed runs included, the solver remained more accurate [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’]. Because of its many failures, however, the authors write that it is not straightforward to call it better here [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’].

The times should not be turned into a ratio. The authors exclude a careful comparison of cost [Jekic et al. 2025, Section 5.2 2D Taylor-Green Vortex], the hardware differs, and the large number of measurements may have favoured the network [Jekic et al. 2025, Section 5.2 2D Taylor-Green Vortex], since a solver might need fewer. The solver needed almost 2,000 MB on each of 55 cores in three dimensions [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’], and the network about 1,100 MB in total, hardly more than in two. The authors conclude that PINNs scale better with the difficulty of the problem [Jekic et al. 2025, Abstract]. According to them, the network also required less labour and specialised knowledge [Jekic et al. 2025, Section 6 Conclusion].

**To remember.** For an inverse problem, program the simplest classical rival first: a solver, an optimiser, and several starting values. Count failed runs separately, and check whether an estimate lies at the edge of the allowed range.

### An unknown wall shear stress

The second study is closer to the artery. Elhadidy et al. reconstructed the wall shear stress from the concentration of a dye that is observed only in a limited region, without any measured velocity and with an unknown inflow (Elhadidy et al. 2026a). The same group applied both methods. The first is a finite element solver whose inflow is adjusted by an optimiser. The gradient comes from the adjoint method, which obtains it for all unknowns at the cost of about one additional solution. The second is a PINN. The work is a preprint, and the data of the following table are simulated.

| Case                                                               |                                                                PINN |                                           Solver with adjoint method |
|:-------------------------------------------------------------------|--------------------------------------------------------------------:|---------------------------------------------------------------------:|
| Step in a channel, dye seen near the wall                          |            2.7% [Elhadidy et al. 2026a, Section 3.1 2D-BFS Results] |               6% [Elhadidy et al. 2026a, Section 3.1 2D-BFS Results] |
| Step in a channel, dye seen far from the wall                      |            100% [Elhadidy et al. 2026a, Section 3.1 2D-BFS Results] |             2.4% [Elhadidy et al. 2026a, Section 3.1 2D-BFS Results] |
| Step in a channel, both regions                                    |            4.8% [Elhadidy et al. 2026a, Section 3.1 2D-BFS Results] |             2.5% [Elhadidy et al. 2026a, Section 3.1 2D-BFS Results] |
| Narrowed coronary artery, three dimensions, dye seen near the wall | 31% [Elhadidy et al. 2026a, Section 3.2 3D Coronary Artery Results] | 2.5% [Elhadidy et al. 2026a, Section 3.2 3D Coronary Artery Results] |

Errors of the wall shear stress in Elhadidy et al. The coronary artery has the shape of one patient, and its flow is simulated. For the PINN, the table shows the best setting where several were tested.

In the coronary artery the difference persisted over five repetitions [Elhadidy et al. 2026a, A.3 Uncertainty Quantification] and grew with noise. With noise whose standard deviation was 70% of that of the observed concentrations, the error of the solver was 3% and that of the PINN 71% [Elhadidy et al. 2026a, A.4 Noise and Sparse Data]. These values rest on one run of the solver and three of the PINN per level [Elhadidy et al. 2026a, A.4 Noise and Sparse Data]. The better accuracy had its price. The solver needed about 138 hours on a single processor core, and the PINN 13 hours on a GPU [Elhadidy et al. 2026a, Table 4]. The solver was restricted to one core by the software used for the adjoint method [Elhadidy et al. 2026a, A.6 Computational Cost].

The conditions were not equal, and the differences point in both directions.

- **In favour of the solver.** It knew the complete geometry and the concentration at the inlet. For the PINN, the authors also tried this concentration together with a condition at the wall. In the first case of the table, its error then rose from 2.7% to 5.3% [Elhadidy et al. 2026a, Section 4 Discussion], so the main results do without them. The synthetic data also came from the same solver that was used for the reconstruction, so that its numerical errors were present on both sides. This last remark is ours. Real data would contain deviations that no solver reproduces.
- **In favour of the PINN.** It received the dye at several times, and the solver at a single one [Elhadidy et al. 2026a, Section 2.3 Inverse Reconstruction Frameworks, ‘2.3.2 Differentiable Physics (DP)’]. Its 2.7% in the first case is the best of several settings and holds if the equations are imposed only where the dye was seen. With a small weight on the rest of the channel, the error exceeded 50% [Elhadidy et al. 2026a, Section 3.1 2D-BFS Results].

The authors also show a case in which only the network could be applied. In a published experiment with a dye in a straight pipe, the concentration at the inlet was unknown, so that the solver had no starting point [Elhadidy et al. 2026a, A.7 Experimental Validation, ‘PINN inference’]. The PINN estimated the wall shear stress 3.5% too low against the analytical value [Elhadidy et al. 2026a, A.7 Experimental Validation, ‘Results’]. The concentration was measured here, and the parabolic shape of the velocity profile was prescribed, so that a single number remained unknown. The authors describe their work as a controlled comparison on synthetic problems and not as a clinical tool [Elhadidy et al. 2026a, Section 4 Discussion].

**To remember.** Use a solver with an optimiser if shape and boundary conditions are known, and consider a PINN if one of them is missing and cannot be estimated by the solver as a further unknown. In both cases, test the location of the measurements with synthetic data, because in one study it changed the error of the PINN from 3% to 100%, while that of the solver stayed between 2% and 6%.

## 7. A checklist, applied to a heart-valve operator

**In short.** Nine questions summarise the previous sections. Applied to an operator for heart valves, described in a preprint, they show a carefully reported study in which one number is easily misread. On a GPU, the operator answers a query more than 15,000 times faster than the solver on four processor cores and the fine mesh. The time of the solver at the error of the operator is not known. If the simulations for the training are included, the operator repays its cost against the same solver by our calculation after about 21,400 queries on the fine mesh, and not after the 52 that result from the training time alone. With the mixture of coarse and fine meshes on which it was trained, about 95,300 queries are needed.

| Question                                                    | Why it matters                                                       | Section             |
|:------------------------------------------------------------|:---------------------------------------------------------------------|:--------------------|
| 1\. Which quantity is needed, and with which error?         | an average can hide the value on which the decision depends          | §1                  |
| 2\. What is the reference?                                  | an error against a simulation leaves out the error of the simulation | §1                  |
| 3\. Was the solver coarsened to the same error?             | otherwise the ratio also contains a difference in accuracy           | §2                  |
| 4\. Is there a simpler model that suffices?                 | a 1D or 0D model can be faster than a network with all its costs     | §4                  |
| 5\. Were competing networks adjusted with the same effort?  | otherwise the lead may be due to the effort                          | §3                  |
| 6\. On which hardware did each method run?                  | part of the ratio can come from the processor                        | §2                  |
| 7\. Which costs arose before the first query?               | the simulations for the training usually dominate                    | §5                  |
| 8\. After how many queries and patients is the cost repaid? | it decides whether the training is worthwhile                        | §5                  |
| 9\. For which cases was the accuracy tested?                | a cost is repaid only by cases for which the network is valid        | Lecture 2 §5 and §7 |

Our checklist for a study that reports a speed advantage.

### The study

Koohy et al. trained an operator that predicts the deformation of heart valves (Koohy et al. 2026). The inputs are the shape of the valve, the pressure, and the stiffness of the tissue. The outputs are displacement, strain, and stress at every point of the mesh. Such an operator could replace a finite element solver where many combinations of pressure and stiffness have to be tried, for example to find the stiffness of a patient’s valve. The training data are synthetic valves calculated by a finite element solver [Koohy et al. 2026, Limitations]. The work is a preprint, and the authors test their own method.

**Quantity and reference (questions 1 and 2).** The errors are 0.9% for the displacement and 3.7% for the stress [Koohy et al. 2026, Table 1] for test cases that resemble the training. For higher pressure combined with stiffer tissue than in the training, they rise to 4.5% and 11.6% [Koohy et al. 2026, Table 1]. The averages leave out the worst hundredth of the cases [Koohy et al. 2026, Problem Setup and Evaluation Framework], and a supplementary table gives them with all cases, where they are slightly higher [Koohy et al. 2026, Table S6]. The authors also calculate geometric measures that are used to judge a valve, which is a strength of the study. The reference is always the finite element solver, and no error is measured against a real valve [Koohy et al. 2026, Discussion]. We found no refinement study for the mesh in the article.

**Accuracy, rival, and hardware (questions 3 to 6).** On the fine mesh one calculation took 848 s on average with the solver and 53 to 56 ms with the operator [Koohy et al. 2026, Computational Cost], and on the coarse mesh 13.6 s and 6 ms. This gives ratios of 15,300 to 15,900 and of about 2,260. The solver used 4 processor cores and the operator a GPU. The authors describe the numbers as costs of the two programs as they are used, and not as a comparison of the algorithms [Koohy et al. 2026, Computational Cost]. The two meshes belong to different shapes and conditions, so that the coarse one is not a cheaper version of the fine one. A time of the solver at the error of the operator is not reported, nor is a simplified model of the valve. Two graph networks served as competitors, with the same training cases and the same inputs [Koohy et al. 2026, Relation to Other Surrogate Architectures]. They were also trained with the settings of the operator [Koohy et al. 2026, Supplementary Section 2: Details of the GNN and GNO baselines], and we found no report of an adjustment to each of them. This is equal treatment, but it may favour the operator (§3). The large version of the operator was better than both. A small version, with about as many parameters as the graph networks, was slightly worse than one of them on ordinary test cases [Koohy et al. 2026, Table 6] and better outside the training range, after 2 hours of training instead of about 12 [Koohy et al. 2026, Relation to Other Surrogate Architectures].

> **Calculation.** Ratio of the times for one run of the valve: Fine: 847.98 s ÷ 55.57 ms = 15,260, and ÷ 53.38 ms = 15,886; Coarse: 13.59 s ÷ 6.01 ms = 2,261

**Cost and break-even (questions 7 and 8).** The authors state the cost in advance openly. For the most demanding test, the simulations for the training took 5,028 hours for 95,102 cases [Koohy et al. 2026, Table 5], and the training 12.29 hours on a GPU [Koohy et al. 2026, Computational Cost]. They conclude that the cost is repaid after about as many queries as there were training cases [Koohy et al. 2026, Computational Cost]. Our formula gives the same: about 95,300 queries with the same mixture of meshes, 21,400 if all of them concern the fine mesh, and 1.3 million if all concern the coarse one. If the training time alone is divided by the time of a fine run, the result is 52. This number leaves out more than 99% of the cost. For the existing training data, 95,300 is a favourable value: a solver coarsened to the error of the operator would be faster and move the break-even further away. Cheaper training data would move it closer (§5).

> **Calculation.** Break-even of the valve operator, an hour of the GPU counted like an hour of the solver on four cores: Mean time of a training run: 5,028 h ÷ 95,102 = 190 s; (5,028 h + 12.29 h) ÷ 190 s ≈ 95,300 runs with the same mixture of meshes; Fine mesh only: 5,040.29 h ÷ 847.9 s ≈ 21,400 runs; Coarse mesh only: 5,040.29 h ÷ 13.58 s ≈ 1.3 million runs

> **Calculation.** Training time of the valve operator alone, fine mesh: 12.29 h ÷ 847.98 s = 52 runs

**Range (question 9).** Every shape of the test also occurred in the training [Koohy et al. 2026, Problem Setup and Evaluation Framework]. The shapes were created by changing one reference valve of each type [Koohy et al. 2026, Limitations]. The cost would be repaid over many patients only if the operator were valid for their valves, and this has not been tested. For one valve with a prolapse, the predicted leaflets penetrated each other in 57% of the test cases outside the training range, by at most 0.22 mm [Koohy et al. 2026, Geometric and Constitutive Consistency]. In the corresponding training cases it was 22%. This is another property that an average error does not show.

**To remember.** A speed ratio, a training time, and a number of training cases are often printed on the same page. Combine them yourself: the break-even is approximately the number of training cases if solver and mesh are the same.

### What the checklist cannot do

The questions examine a comparison and not the value of a method. An operator that never repays its cost can still be useful for research, or where a result is needed at once. Conversely, a method that passes all nine questions may answer a question that nobody asks in the clinic. The checklist is our own and is based on the studies of this lecture. It has not been tested on a larger set of papers.

**To remember.** Apply the same nine questions to your own project before the training starts. Questions 1, 4, and 8 can be answered with estimates on one page, and they often settle the matter.

## 8. What the series has shown

**In short.** Networks that know the equations of blood flow were accurate in simulations, and in some cases useful with few measurements. Most of the evidence in this series comes from simulated data and from authors who tested their own method. Comparisons with measurements in people are rare. The table contains three, on the pressure in the neck arteries of three volunteers, on the arm pressure of two patients, and on a pressure ratio in coronary arteries. Of the third study we know only the abstract. In the papers read, we found no vessel operator that was shown to repay its training against a classical method at equal accuracy.

The series asked what a network that knows the equations can tell us about the flow in an artery, how wrong it can be, and when it is worth its cost. The table collects the main results from the literature on which the six lectures rest. The column on the reference is the most important one, because it shows what an error was measured against. The numbers of cases can be compared only if their units are the same: ten starting values on one cube are one case, and not ten.

| Lecture | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Reference                                 | Unit                              | Number                                                                                | Tested by                                                  |
|:--------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------|:----------------------------------|:--------------------------------------------------------------------------------------|:-----------------------------------------------------------|
| 1       | PINN with a specially adapted (asymptotic-preserving) equation loss for the pressure in a large artery, with geometry, slow stiffness, and diastolic pressure given: error 0.28% [Bertaglia and Cabini 2026, Table 3], against 21% [Bertaglia and Cabini 2026, Table 3] for an ordinary PINN. By our estimate with an assumed pulse pressure, a formula with the same inputs would do about as well at the measured place                                                                      | simulated                                 | vessel                            | 1                                                                                     | authors, preprint                                          |
| 1       | The same in the carotid artery: errors 4.9 to 6.5% [Bertaglia and Cabini 2026, Section 3.2 In vivo data tests results]                                                                                                                                                                                                                                                                                                                                                                         | measured, scaled to an arm cuff           | volunteer                         | 3                                                                                     | authors, preprint                                          |
| 2       | Operator for a tree of arteries: error of the pressure 1.2% [Zhao et al. 2026, Table 9] and of the velocity 2.2%. Outside the training range 7.6% [Zhao et al. 2026, Table 10] and 12%                                                                                                                                                                                                                                                                                                         | simulated                                 | virtual subject                   | 1,783, a tenth of them for testing, and 32 outside                                    | authors, preprint                                          |
| 2       | Two networks for the activation of the heart: a graph network with errors of 2.4% on synthetic shapes and 4.1% [Naghavi et al. 2026, Performance analysis of GNN and GINO models] on real ones, and a neural operator with 1.4% [Naghavi et al. 2026, Performance analysis of GNN and GINO models] and 4.8%. On the 50 patients with heart failure among the real shapes, the errors were, in the same order, 7.8% [Naghavi et al. 2026, Performance analysis of GNN and GINO models] and 6.4% | simulated                                 | shape of a heart                  | 8,750 synthetic and 275 real                                                          | authors                                                    |
| 2       | Operator used to infer the state of the circulation from measured flow: pressure in the arm consistent with the cuff [Ryan et al. 2026, Results], without a value for the error                                                                                                                                                                                                                                                                                                                | measured with an arm cuff                 | patient                           | 2                                                                                     | authors                                                    |
| 3       | Weights of the loss for muscle tension: error 2.0% [Höfler et al. 2025, Table 2] with fixed weights chosen by means of the true value, 7.2% [Höfler et al. 2025, Table 1] with the first fixed choice, and 4.6 to 29% [Höfler et al. 2025, Table 1] with adaptive ones                                                                                                                                                                                                                         | simulated                                 | cube of muscle                    | 1, with ten starting values                                                           | authors who did not develop the adaptive weights, preprint |
| 4       | Built-in constraints for the voltage in the heart: error about a tenth lower [Tran et al. 2026, Section 4.5 Ablation Study], charge much better balanced                                                                                                                                                                                                                                                                                                                                       | simulated                                 | simulation of a heart             | 25 for testing [Tran et al. 2026, Table 3], in a study with the hearts of 37 patients | authors, preprint                                          |
| 4       | Narrowed vessel: networks trained on simulations more accurate than those trained on the equations [Sun et al. 2019, Section 4.3 Physics-Constrained Data-Free Learning vs. Traditional Data-Driven Learning], with errors 12 to 28 times smaller by our division, all of them small                                                                                                                                                                                                           | simulated                                 | idealised shape in two dimensions | 1                                                                                     | authors                                                    |
| 5       | 95% intervals of physics-informed networks contained the truth in 12 [Yu et al. 2025, Table 2] to 100% of the points before a correction, depending on method and problem                                                                                                                                                                                                                                                                                                                      | exact solution, synthetic data            | test problem                      | 2                                                                                     | authors, preprint                                          |
| 5       | Interval for the stiffness of lung arteries several times wider [Paun et al. 2020, Physiological data] if persistent deviations are allowed, no network                                                                                                                                                                                                                                                                                                                                        | measured pressure, true stiffness unknown | mouse                             | 1                                                                                     | authors                                                    |
| 6       | Operator for the pressure ratio along coronary arteries: for the distal (downstream) value high agreement [Xie et al. 2025 (abstract), ¶4], without a number in the abstract                                                                                                                                                                                                                                                                                                                   | measured inside the artery                | vessel                            | 215, of 184 persons [Xie et al. 2025 (abstract), ¶4]                                  | authors, only the abstract read                            |
| 6       | Weak baseline in 60 of 76 [McGreivy and Hakim 2024, Section 2 Weak baselines] papers                                                                                                                                                                                                                                                                                                                                                                                                           | published comparisons                     | paper on flow                     | 76                                                                                    | authors who did not write the papers reviewed              |
| 6       | Unknown viscosity: solver with optimiser mostly better than a PINN [Jekic et al. 2025, Section 6 Conclusion] with noisy data, judged mainly by the predicted velocity                                                                                                                                                                                                                                                                                                                          | synthetic                                 | test problem                      | 3                                                                                     | authors of the comparison                                  |
| 6       | Wall shear stress from a dye: error 2.5% [Elhadidy et al. 2026a, Section 3.2 3D Coronary Artery Results] for the solver and 31% for the PINN in an artery                                                                                                                                                                                                                                                                                                                                      | simulated                                 | shape of a patient                | 1                                                                                     | one group, both methods, preprint                          |
| 6       | 0D and 1D models: average pressure errors of about 2% [Pfaller et al. 2021, Table 1]                                                                                                                                                                                                                                                                                                                                                                                                           | simulated                                 | vessel model                      | 72                                                                                    | authors                                                    |

Main results from the literature in the six lectures. “Authors” means that those who proposed a method also tested it. Our own calculations are not listed, because they concern a made-up artery.

### What it can tell

A PINN can combine an equation with incomplete measurements and infer a quantity that was not measured, such as a pressure from area and velocity. It can determine only what the measurements contain. In the steady artery of Lecture 1, this was the ratio of pressure gradient and viscosity, and neither of the two alone. The information that is missing has to come from a further measurement or an assumption, whatever the method.

An operator can reproduce a solver within a few percent for cases that resemble its training. It then answers within seconds or less.

### How wrong it can be

The error is not visible from within. In Lecture 1 a wrong wall left the training loss small as long as no measurements were used, in Lecture 2 formulas that agreed inside the training range separated outside, in Lecture 4 a field satisfied two physical laws and had no wall shear stress, and in Lecture 5 more data narrowed the interval around a wrong curve. Each of these is a calculation or a small training run of ours on a simple artery and shows that such errors are possible. How often they occur in practice, it does not show.

The numbers from the literature agree with this picture as far as they go. In two studies of Lecture 2, errors of 1.2 to 2.4% on cases like those of the training became 4 to 12% outside its range or on real shapes. For measurements in people, only the study of three volunteers gives an error that we could read.

### When it is worth its cost

For a single case with an unknown quantity, a solver with an optimiser was mostly more accurate in the two comparisons of §6, which used synthetic data. In the larger problems it also took longer, on other hardware. For many patients, an operator can repay its cost if the number of queries exceeds the number of training runs by enough to compensate for the faster classical rival (§5). For pressure and flow, a reduced model has to be examined first (§4).

One study tests an operator against measurements inside the arteries of patients. Xie et al. calculate a pressure ratio along the coronary arteries from X-ray images with a physics-informed operator, and compare it with the ratio measured inside the artery, the diagnostic reference for a narrowing [Xie et al. 2025 (abstract), ¶4]. They report high agreement for the distal (downstream) value of the ratio, and the best balance of accuracy and speed [Xie et al. 2025 (abstract), ¶4] among the methods compared. The authors tested their own method, and we could read only the abstract. It contains no value for the agreement, the times, the hardware, or the cost of the training, and it does not say in how many of the 215 vessels the ratio was measured. From the abstract alone it cannot be judged whether such an operator is worth its cost.

### What was not found

In the papers read for the six lectures, up to December 2026, we found no study that shows any of the following with measurements from patients:

- that built-in conservation of mass improves the prediction of the flow in a vessel (see Lecture 4),
- that the interval of a physics-informed network or an operator for blood flow has the stated coverage (see Lecture 5), or
- that a vessel operator repays its cost, including the training, against an efficient classical method at equal accuracy.

For the third point we found no such study with simulated data either. The nearest is a graph network for the flow in aneurysms by Garnier et al., a preprint in which the authors test their own method (Garnier et al. 2025). They count data and training, about 20 days, and state a break-even after 100 cases [Garnier et al. 2025, Section 4 Results and Discussion]. With the 3 to 4 hours that they give for one run of the solver, we obtain 120 to 160. The network ran on a GPU and the solver on 64 processor cores [Garnier et al. 2025, Section 3 Graph Neural Network], and we take the 20 days as elapsed time. On five aneurysms from another dataset, the authors state an accuracy above 93% [Garnier et al. 2025, Section 4 Results and Discussion] against the solver, without defining the measure in this passage. The wall shear stress averaged over the beat was less accurate on the same aneurysms. It deviated by 1.17 Pa from 3.34 Pa in one of them, and by 0.11 Pa from 0.29 Pa on average in the other four [Garnier et al. 2025, Section 4.2 Risk metric analysis], by our division 35% and 38%. The rival in the break-even was the solver at its high resolution and not one with the error of the network.

> **Calculation.** Break-even of Garnier et al., elapsed hours: 20 days = 480 h; 480 h ÷ 4 h = 120 cases, 480 h ÷ 3 h = 160 cases, one minute per query neglected

> **Calculation.** Deviation of the wall shear stress averaged over the beat, Garnier et al: One aneurysm: 1.17 Pa ÷ 3.34 Pa = 35%; The four others, on average: 0.11 Pa ÷ 0.29 Pa = 38%

The papers were chosen for the lectures and not by a systematic search. Such studies may exist, and this list says only where a reader should look for them.

**To remember.** Ask of each new result in this field what the error was measured against, on how many cases, and by whom. A measurement in patients by an independent group would carry more weight than a further decimal place in a simulation.

## 9. Summary

**In short.** A network should be compared with the cheapest classical method that is accurate enough, and all its costs should be counted. In our example, with made-up costs and 500 runs for each patient, the operator is 16,000 times faster than the solver on its fine mesh for a single query. It repays its cost after about 206 patients against a solver of equal accuracy, and after 25 to 72 with cheaper training data. A solver of another order, or between 50 and 5,000 runs for each patient, moves the result from about 20 to more than 2,000 patients, so a study has to state these assumptions.

- **Error.** A percentage has a meaning only together with its divisor. A flat line has an error of 15% or 100% on the same pressure curve.
- **Equal accuracy.** A solver becomes faster if it is allowed the error of the network. In our example this reduced the ratio from 16,000 to 1,600, and the factor has to be measured for each solver.
- **Strong baseline.** In a review of forward flow problems, 60 of 76 papers that claimed an advantage used a weak baseline. PINNs and inverse problems were not part of it.
- **Learned baselines.** Published values of networks can be far from the best possible ones. In one benchmark, some tens of trials for each task improved them on 15 of 17 tasks.
- **Reduced models.** For pressure and flow, 1D and 0D models had average pressure errors of about 2% against simulations, and larger ones at peaks, at branchings, and in a severe narrowing. They do not provide local wall shear stress.
- **Break-even.** The cost in advance, divided by the time saved in each run, gives the number of runs. If each training case costs as much as one run of the rival, it is about the number of training cases. A faster rival and cases that have to be returned to the solver increase it, and cheaper training data reduce it. The unit in which hours of different processors are added belongs to the number.
- **Inverse problems.** The rival is an optimiser that calls a solver. In two synthetic studies it was mostly more accurate, at a higher cost in memory or time in the larger cases. A PINN remains an option if geometry or boundary conditions are incomplete.
- **Evidence.** The results of the series rest mostly on simulations and on authors testing their own method. Measurements in people are rare among them.

## 10. Open questions

- **How should shared training data be counted?** If a set of simulations serves several operators, each of them carries only a part of the cost. The calculation of §5 charges everything to one. We know of no agreed rule.
- **In which unit should cost be stated?** Hours of CPU and GPU, energy, and money lead to different ratios. A common unit would make the break-evens of different papers comparable.
- **What is equal accuracy outside the training range?** The error of an operator grows there, while that of a solver may remain nearly the same. A coarser and faster solver then suffices for the comparison, and the advantage of the operator becomes smaller exactly where it is least accurate. A single ratio cannot describe a project with both kinds of cases.
- **How large is the gain for vessels at equal accuracy?** A useful study would take one task, such as the wall shear stress in a narrowed artery, run the solver on several meshes, include a reduced model where it applies, and state all costs. In the papers read for this lecture, up to December 2026, we did not find one.
- **When does a short waiting time justify a higher cost?** This would have to be examined in the clinic, by asking whether a decision is taken earlier or differently.

## 11. Check yourself

**One question.** A trained operator answers a query 1,000 times faster than a solver. What else do you need to know before you call it the cheaper choice?

Answer

The cost of the training data and of the training, the number of queries that are expected, and the time of the solver at the accuracy of the operator. For few queries, or against a solver on a coarser mesh, the operator can be the more expensive choice. If a suitable operator already exists, its training is paid for. Then the cost of a query counts, with the checks, the validation for the new use, and the cases that are sent back to the solver.

**Explain**

1.  A paper reports that an operator is 10,000 times faster than a solver. Why does this not mean that a project with the operator is finished 10,000 times sooner?
2.  Why is the break-even about equal to the number of training cases if the training data come from the solver that is to be replaced?
3.  Why can a flat line have an error of only 15% on a pressure curve?

**Estimate**

4.  An operator was trained on 4,000 runs of a solver. A solver of equal accuracy is five times faster than the one used for the training. Training and search are cheap in comparison. After about how many runs is the cost repaid?
5.  A solver takes 600 s on its fine mesh and 60 s at the accuracy of the operator. The operator was trained on 2,000 fine runs, training and search took 20 hours, and a query takes 0.1 s. Each patient requires 100 runs. After how many patients is the cost repaid against each of the two versions of the solver?

**Diagnose**

6.  A study reports: “Our network predicts the pressure with an error of 2% and is 5,000 times faster than the simulation.” Name four pieces of information that are missing.
7.  A new network has half the error of a well-known one on a public benchmark. The value of the well-known network was taken from the original table, where training was limited to twelve hours. Which explanation has to be excluded, and how?
8.  A PINN estimates a viscosity, and 8 of 30 runs end at exactly the same value, the lowest one allowed. What does this mean, and how should the result be reported?

**Decide**

9.  A hospital wants the mean pressure in the aorta for 40 patients a year, with 20 runs per patient. An operator trained on three-dimensional simulations is offered. What do you recommend?
10. A group wants the highest wall shear stress in narrowed carotid arteries for 5,000 patients, with 500 runs each. The shapes differ widely. Would you train an operator, and which test would you require first?
11. The pressure gradient is to be estimated from velocities in one patient. The shape is known from an image, the flow at the inlet is not. Which method do you try first, and when would you change to another one?

Answers

1.  The ratio concerns a single query. Before the first query, the training data have to be calculated, the settings found, and the network trained. The project ratio depends on the number of runs, and for few runs the operator is the slower choice (§5).
2.  The cost in advance consists mainly of the training runs. Each later query saves almost exactly one run of the same solver. The cost is therefore repaid when as many runs have been saved as were spent (§5).
3.  The error is divided by the size of the pressure, which is dominated by its high mean. The variation during the beat is small in comparison. Divided by the variation, the error of a flat line at the mean is 100% (§1).
4.  Each query saves one run of the faster solver, a fifth of a training run. The cost is repaid after about 5 × 4,000 = 20,000 runs (§5).
5.  After 22 and after 213 patients. [Calculation: Question 5: Data 2,000 × 600 s = 1,200,000 s, training and search 20 h = 72,000 s; Fine solver: 1,272,000 s ÷ 599.9 s = 2,120 runs = 21.2 patients; Solver of equal accuracy: 1,272,000 s ÷ 59.9 s = 21,235 runs = 212.4 patients] The calculation gives 21.2 and 212.4, so the cost is repaid during the calculations for the 22nd and the 213th patient. The faster rival makes the difference (§5).
6.  For example: what the error is divided by and which error a flat line has, whether the reference is a simulation or a measurement, the time of the solver at an error of 2%, the hardware of both sides, the cost of data and training, and the cases for which the error was tested. Four of these are sufficient (§7).
7.  The published value may be poorly adjusted. The well-known network has to be trained again with the same number of trials, the same time, and several random starts. If the difference remains, it can be attributed to the design more reliably (§3).
8.  The estimate is stuck at the limit and says nothing about the viscosity except that the optimisation pushed it downwards. The proportion of such runs should be reported, and the limit changed to see whether the estimates move with it (§6).
9.  No training. The mean pressure is a quantity for a 0D or 1D model, which takes a minute or a few on one processor. Even a three-dimensional solver would need only 800 runs a year, probably fewer than the training of the operator. The error of the reduced model has to be checked, especially in vessels with a narrowing. If the operator has already been trained and was tested on vessels like these, only its queries count, and using it is a defensible answer as well (§4, §5).
10. With 2.5 million runs the cost can probably be repaid, and a reduced model does not provide the local wall shear stress. The first test concerns the validity: the error of the highest wall shear stress on shapes that were absent from the training. If the operator fails on many of them, its low cost per query is of no use, and it is also a good answer not to train one if most shapes would have to go back to the solver. A solver at equal accuracy has to be timed as well (§5, §7).
11. A solver with an optimiser that adjusts the inflow until the velocities fit. The viscosity has to be assumed or measured, because in a straight artery steady velocities determine only the ratio of pressure gradient and viscosity (see Lecture 1 §3). The method is transparent and was mostly more accurate in the studies cited. A PINN would be considered if the calculation fails repeatedly, or if boundary conditions are missing that the solver requires. In both cases, synthetic data for the same shape show beforehand whether the measurements determine the pressure gradient (§6).

## 12. Limits of the evidence

**In short.** The costs in our example are made up, and only the way of calculating can be transferred. The review of weak baselines concerns equations of flow in general and no blood vessels. The comparisons for inverse problems use synthetic data, and the reduced models were tested against simulations.

- **Assumed costs.** The 800 s, 0.05 s, 10,000 training runs, and 500 runs for each patient are ours. The conclusions on the order of magnitude hold for these values, and §5 shows how far they move, also with the unit in which the hours of a GPU are counted.
- **An ideal solver.** In our example, error and time follow simple power laws. In a real vessel with a complex shape, the error may fall more slowly, and a coarse mesh can become useless. The fair ratio can therefore be larger or smaller than assumed.
- **Transfer of the review.** The count of 60 out of 76 papers concerns forward problems in fluid mechanics. The papers on vessels and hearts in this lecture are single examples and no representative sample.
- **Few comparisons for inverse problems.** Two studies with synthetic data do not settle which method is better for a patient. In both, the solver used the equation with which the data were generated.
- **Selection by us.** The papers of the series were chosen for their subject, and no systematic search was made. Statements that something was not found refer to these papers only.

**To remember.** Transfer the formula of the break-even, and replace every number in it with your own.

Table of evidence

| Result                                            | Source                                              | Kind of evidence                            | Cases                                                                | Reference                           |
|:--------------------------------------------------|:----------------------------------------------------|:--------------------------------------------|:---------------------------------------------------------------------|:------------------------------------|
| Two measures for a flat line                      | this lecture                                        | calculation                                 | one made-up curve                                                    | exact                               |
| Ratio at equal accuracy, break-even in patients   | this lecture                                        | calculation with assumed costs              | one made-up project                                                  | none                                |
| Weak baselines                                    | McGreivy and Hakim 2024                             | systematic review, ten comparisons repeated | 82 papers                                                            | stronger classical methods          |
| Adjusted against published networks               | Pincha et al. 2026, preprint                        | training runs, one random start             | 17 tasks                                                             | simulations of a public benchmark   |
| 1D and 0D models                                  | Pfaller et al. 2021, own software                   | simulation                                  | 72 vessel models                                                     | 3D simulation, rigid walls          |
| Graph network against 1D model                    | Pegolotti et al. 2024, own method                   | simulation                                  | 3 shapes, 50 simulations each                                        | 3D simulation                       |
| Reduced basis against network                     | Bhattacharya et al. 2020, own network               | simulation                                  | 5,000 test cases                                                     | numerical solver                    |
| Neural against polynomial operators               | Westermann et al. 2026, preprint                    | simulation                                  | two problems on a square                                             | numerical solver                    |
| PINN without data for narrowed or widened vessels | Sun et al. 2019, own method                         | simulation                                  | idealised shapes, 500 random samples                                 | numerical solver                    |
| Operator for a tree of arteries                   | Zhao et al. 2026, preprint, own method              | simulation                                  | 1,783 virtual subjects, a tenth of them for testing                  | 1D solver                           |
| Operator for coronary arteries                    | Xie et al. 2025, own method, only the abstract read | comparison with measurements in patients    | 215 vessels of 184 persons                                           | pressure measured inside the artery |
| Operator for two patients                         | Ryan et al. 2026, own method                        | demonstration                               | 2 patients                                                           | flow used for the fit, arm cuff     |
| Graph network for aneurysms                       | Garnier et al. 2025, preprint, own method           | simulation                                  | 147 simulations for training and validation, 5 for testing           | numerical solver                    |
| Model of the whole heart                          | Salvador et al. 2023, own method                    | simulation                                  | one patient’s anatomy, 405 simulations                               | numerical solver                    |
| PINN against finite elements, forward             | Grossmann et al. 2023                               | comparison of methods                       | six problems                                                         | exact or fine solutions             |
| PINN against solver with optimiser                | Jekic et al. 2025                                   | comparison of methods                       | three synthetic problems, 30 runs for each method and level of noise | known velocity and viscosity        |
| Wall shear stress from a dye                      | Elhadidy et al. 2026a, preprint                     | comparison of methods                       | two simulated flows, one experiment in a pipe                        | simulation, formula for the pipe    |
| Operator for heart valves                         | Koohy et al. 2026, preprint, own method             | simulation                                  | 331,777 and 41,052 simulations                                       | finite element solver               |

## Further reading

- McGreivy and Hakim, *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations* (2024): the review of §2, with practical recommendations (McGreivy and Hakim 2024).
- Pincha et al. (2026): how far a short search can change published values of a benchmark (Pincha et al. 2026).
- Pfaller et al., *Automated generation of 0D and 1D reduced-order models of patient-specific blood flow* (2021): what simple models of vessels achieve (Pfaller et al. 2021).
- Jekic et al. (2025): PINNs against a solver with an optimiser, with failures reported on both sides (Jekic et al. 2025).
- Westermann et al. (2026): an example of a comparison in which three kinds of cost are measured separately (Westermann et al. 2026).
- Grossmann et al., *Can Physics-Informed Neural Networks beat the Finite Element Method?* (2023): the forward problem in several dimensions (Grossmann et al. 2023).
- Background modules: M2 §1 and §11 for the order of a solver and refinement studies, M5 §13 for 0D and 1D models, and M8 §1 and §10 for measures of error and baselines.

## References

- Bertaglia and Cabini 2026. Asymptotic-Preserving Neural Networks for Pressure Reconstruction in Multiscale Blood Flow Modeling. https://arxiv.org/abs/2604.06287
- Bhattacharya et al. 2020. Model Reduction and Neural Networks for Parametric PDEs. https://arxiv.org/abs/2005.03180
- Elhadidy et al. 2026a. Wall Shear Stress Reconstruction from Concentration: Differentiable Physics and Physics-Informed Neural Networks. https://arxiv.org/abs/2606.06313
- Garnier et al. 2025. Graph Deep Learning for Intracranial Aneurysm Blood Flow Simulation and Risk Assessment. https://arxiv.org/abs/2512.09013
- Grossmann et al. 2023. Can Physics-Informed Neural Networks beat the Finite Element Method?. https://arxiv.org/abs/2302.04107
- Höfler et al. 2025. Physics-informed neural network estimation of active material properties in time-dependent cardiac biomechanical models. https://arxiv.org/abs/2505.03382
- Jekic et al. 2025. Examining the robustness of Physics-Informed Neural Networks to noise for Inverse Problems. https://arxiv.org/abs/2509.20191
- Koohy et al. 2026. A Physics-Conditioned Neural Operator for Generalization of Atrioventricular Valve Mechanics across Pressure and Tissue Properties. https://arxiv.org/abs/2609.23826
- McGreivy and Hakim 2024. Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations. https://arxiv.org/abs/2407.07218
- Naghavi et al. 2026. Rapid prediction of cardiac activation in the left ventricle with geometric deep learning: a step towards cardiac resynchronization therapy planning. https://pmc.ncbi.nlm.nih.gov/articles/PMC12992576/
- Ohana et al. 2024. The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning. https://arxiv.org/abs/2412.00568
- Paun et al. 2020. Assessing model mismatch and model selection in a Bayesian uncertainty quantification analysis of a fluid-dynamics model of pulmonary blood circulation. https://doi.org/10.1098/rsif.2020.0886
- Pegolotti et al. 2024. Learning Reduced-Order Models for Cardiovascular Simulations with Graph Neural Networks. https://pmc.ncbi.nlm.nih.gov/articles/PMC10886437/
- Pfaller et al. 2021. Automated generation of 0D and 1D reduced-order models of patient-specific blood flow. https://arxiv.org/abs/2111.04878
- Pincha et al. 2026. Performance of Neural Operator Baselines on 'The Well' Dataset. https://arxiv.org/abs/2610.33967
- Ryan et al. 2026. Physics-Informed Neural Operators for Parameter Inference in Multi-vessel Cardiovascular Networks. https://doi.org/10.1007/s10439-026-04219-1
- Salvador et al. 2023. Real-time whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://arxiv.org/abs/2306.05321
- Sun et al. 2019. Surrogate Modeling for Fluid Flows Based on Physics-Constrained Deep Learning Without Simulation Data. https://arxiv.org/abs/1906.02382
- Takamoto et al. 2022. PDEBENCH: An Extensive Benchmark for Scientific Machine Learning. https://arxiv.org/abs/2210.07182
- Tran et al. 2026. PhysCARD: Physics-Grounded Reaction-Diffusion Learning for Long-Horizon Electrophysiology Simulation in Cardiac Digital Twins. https://arxiv.org/abs/2611.39819
- Westermann et al. 2026. Performance of Neural and Polynomial Operator Surrogates. https://arxiv.org/abs/2604.00689
- Xie et al. 2025 (abstract). Bi-variational physics-informed operator network for fractional flow reserve curve assessment from coronary angiography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/40245779?resultType=core&format=json
- Yu et al. 2025. A Conformal Prediction Framework for Uncertainty Quantification in Physics-Informed Neural Networks. https://arxiv.org/abs/2509.13717
- Zhao et al. 2026. A Bifurcation-Based Domain Decomposition Method with Neural Operators for Blood Flow Simulation. https://arxiv.org/abs/2610.02238
- Zhu et al. 2026. Imaging-Derived Coronary Fractional Flow Reserve: Advances in Physics-Based, Machine Learning, and Physics-Informed Methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC12935008/
