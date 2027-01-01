# Neural operators

Source: https://xserban.github.io/folia/pinns/posts/pn2-neural-operators/ · Version 0.28 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Kovachki et al. 2021, Section 1.1 Our Approach, ‘Discretization-Invariant Models’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains networks that learn the map from the input of a flow problem to its solution, for a whole family of cases, and when such a network is a better choice than a solver or a reduced model. The lecture builds on Lecture 1, which introduces the running example and the residual of an equation.*

## Introduction

A physics-informed neural network represents the solution of one problem (see Lecture 1 §2). If the waveform at the inlet of the artery changes, the solution changes as well, and the network has to be trained again. Many questions about blood flow, however, require the solution for hundreds or thousands of related cases: for each patient of a cohort, for each candidate value of an unknown parameter, or for each beat of a recording.

A neural operator addresses this situation by learning a different object. Instead of one solution it learns the *map* from the input of the problem, for example the pressure waveform that drives the flow, to the solution. Training requires many solved cases and is expensive, whereas a new case afterwards requires only one evaluation of the network. The advantage exists only for a family of related cases, and the map is learned only for inputs like those used in training. Both restrictions return throughout this lecture.

**Running example.** The lecture uses the artery of this series, a straight vessel with the size of a carotid: radius 4 mm, mean flow 6 mL/s, viscosity 3.5 mPa·s, density 1,060 kg/m³, and 72 beats per minute. In Lecture 1 the flow was steady. Here the pressure gradient pulsates, and the task is to compute the flow and the wall shear stress from it. The artery and its waveform are made up, with round values, and they describe no patient or dataset. Because the wall is rigid and the vessel straight, the exact solution is known and every error can be computed. A real artery is harder: it branches and bends, its wall moves, and its shape is known only from an image.

The artery shows causes that can be calculated. A recent preprint shows errors of a trained operator: Zhao et al. predict the flow in entire networks of arteries, for ordinary cases and for cases outside the training range (§5).

**Outline.** The background section recalls how a pulsating flow is divided into harmonics. §1 states what an operator learns. §2 explains the Fourier layer and calculates what is lost when modes are cut. §3 shows how a coarse grid introduces errors. §4 treats DeepONet, a design that reads the input at fixed points and gives the output at any point. §5 examines inputs outside the training range, and §6 adds the differential equation to the training. §7 turns to vessels and hearts of different shape, and §8 compares operators with classical reduced models. The compute required and the number of cases after which an operator pays off are treated in Lecture 6, and the uncertainty of its predictions in Lecture 5.

**To remember.** Consider a neural operator when many cases of one well-described family have to be solved. For a single case, a solver or a network for that case requires less work.

## Background: pulsating flow in harmonics

**In short.** A periodic waveform is a sum of harmonics, waves with whole numbers of cycles in one beat. In a straight, rigid artery each harmonic of the pressure gradient produces the same harmonic of the flow, made smaller and delayed. The faster the harmonic, the smaller the part of it that reaches the flow.

The examples of this lecture rest on one property of pulsating flow, which makes the exact map from pressure to flow simple enough to write down. The full theory is given in the background module M5 §7, and Fourier series and sampling in M3 §2 and §3.

A periodic waveform can be written as a Fourier series: a mean value and a sum of *harmonics*. Harmonic 1 completes one cycle in each beat, harmonic 2 two cycles, and so on. Each harmonic has an amplitude and a phase, that is, a size and a position in the beat. Slow changes of the waveform are contained in the low harmonics, and rapid ones, such as the closing of the heart valve, in the high ones.

The pressure gradient of the artery, the fall in pressure per metre of vessel that drives the flow, has a mean of about 210 Pa/m. We add the harmonics 1, 2, 3, 4, and 6 with amplitudes of 800, 800, 600, 400, and 200 Pa/m, which all reach their maximum at one tenth of the beat. The pulsating part is thus several times larger than the mean.

> **Calculation.** Mean pressure gradient: 8 × 0.0035 Pa·s × 6 × 10⁻⁶ m³/s ÷ (π × (0.004 m)⁴); = 209 Pa/m

In a long, straight, rigid vessel with constant viscosity, the equation of motion is linear. The harmonics therefore do not influence each other, and the solution can be found for each harmonic alone and added up. Painter et al. derive it (Painter et al. 2006). Compared with a steady pressure gradient of the same size, a pulsating one drives less flow, and the flow follows it with a delay, because the blood has to be accelerated in every cycle. The Womersley number measures this effect:

$$
\mathrm{Wo}_n = R\sqrt{\frac{2\pi n f \rho}{\mu}},
$$

with the radius $R$, the heart rate $f$ in beats per second, the density $\rho$, the viscosity $\mu$, and the number $n$ of the harmonic. For values well below 1 the flow follows the pressure as if it were steady. For large values inertia dominates.

In the artery the first harmonic has a Womersley number of about 6. Its amplitude in the flow is only 17% of the value that a steady gradient of the same size would produce, and it is delayed by about a fifth of the beat. For harmonic 6 only 3% remains. These fractions, together with the delays, are called the *weights* of the harmonics here.

> **Calculation.** First harmonic of the flow: if the flow were steady, 800 Pa/m would drive 6 × 800 ÷ 209 = 23.0 mL/s; Womersley number 6.04, so the weight is 0.1735 and the lag 74.9°; 23.0 × 0.1735 = 3.99 mL/s

| Harmonic                |    1 |    2 |    3 |    4 |    6 |
|:------------------------|-----:|-----:|-----:|-----:|-----:|
| Pressure gradient, Pa/m |  800 |  800 |  600 |  400 |  200 |
| Weight                  | 0.17 | 0.09 | 0.06 | 0.05 | 0.03 |
| Flow, mL/s              |  4.0 |  2.1 |  1.1 | 0.56 | 0.19 |
| Wall shear stress, Pa   | 0.50 | 0.36 | 0.22 | 0.13 | 0.05 |

The wall shear stress in the last row has weights of its own, which decrease more slowly.

> **Calculation.** Weights of the harmonics 1, 2, 3, 4, and 6: Womersley numbers 6.04, 8.55, 10.47, 12.09, 14.81; weights 0.1735, 0.0928, 0.0638, 0.0487, 0.0332; amplitudes of the flow 3.986, 2.133, 1.099, 0.560, 0.191 mL/s; amplitudes of the wall shear stress 0.4997, 0.3593, 0.2217, 0.1286, 0.0528 Pa

**To remember.** In this artery the exact map from pressure gradient to flow is one weight, a factor and a delay, for each harmonic. The weights depend on the vessel, the blood, and the heart rate, but not on the waveform.

## 1. From one solution to a family

**In short.** A network of Lecture 1 represents one solution, whereas a neural operator represents the map from an input function to its solution. The map is learned from solved cases, and its error is an average over the kind of inputs from which these cases were drawn. The description of this collection of inputs is therefore part of the result.

The most direct way to treat many cases is to solve each of them separately, with a numerical solver or with a network of its own. The effort then grows with every case, although neighbouring cases have much in common. An operator uses this common structure. Before its design is discussed, it has to be clear what exactly is learned, and for which inputs.

### Functions as inputs

An ordinary network receives a list of numbers of fixed length. The input of a flow problem is usually a function: a waveform over time, a velocity profile over the inlet, or a stiffness that varies along the vessel. A function can be recorded with 50 values or with 500, and it remains the same function. A neural operator is meant to respect this. With the same parameters, it should accept the input at any set of points, give the output at any requested point, and approach one fixed map between functions as the points become denser. Kovachki et al. make these properties the definition [Kovachki et al. 2021, Section 1.1 Our Approach, ‘Discretization-Invariant Models’] of what they call discretisation invariance. Not every design in use meets all of them, as §3 and §4 show.

For the artery the input is the pressure gradient over one beat, and the output is the flow over the same beat. Figure 1 shows three different waveforms and the flows that belong to them. The operator in the middle is the same for all three: it is the set of weights from the background section. Once these weights are known, a further waveform requires no new solution of the equation.

**Figure 1.** One set of weights turns every waveform of the family into its flow. Above, three pressure gradients over one beat. In the middle, the weights of the harmonics, which are the exact operator of this artery. Below, the three flows. *Try:* choose another waveform and compare the weights. *Simplified:* the artery is straight and rigid, the waveforms are made up, only the size of each weight is drawn and not its delay, and harmonic 5 does not occur in the three inputs.

### The distribution of the inputs

Real problems rarely offer such weights in closed form, so the map has to be learned from examples. A solver computes the solutions for a set of inputs, and the parameters of the network are adjusted until its outputs match them. The inputs are drawn from a *distribution*, a rule that states which waveforms, geometries, or parameters occur and how often. The training reduces the average error over inputs drawn from this distribution [Li et al. 2021, Section 2.3 Learning the solution operator via neural operator].

Two consequences follow. First, an error of 1% is a statement about an average over this distribution. Single inputs can be far worse, in particular rare ones, so the largest error and the error by group are also needed. Second, nothing in the training refers to inputs outside the distribution. The test set usually does not show this, because it is drawn from the same distribution as the training set.

A useful description of an operator therefore names three things: the input function and its range, the output, and the way in which the training cases were generated. “An operator for carotid flow” is not such a description. “Flow over one beat in straight vessels of 3 to 5 mm radius, for 60 to 90 beats per minute, trained on simulations with a rigid wall” is one.

**To remember.** Ask for the distribution of the training inputs before the error. Without it, a mean test error does not indicate for which patients or conditions it holds.

Other ways to share work between cases

Between one network for each case and one operator for all cases lie methods that share part of the work. They keep a physics-informed network for each case but shorten its training.

| Approach                                       | Done once                                        | Done for each new case                                |
|:-----------------------------------------------|:-------------------------------------------------|:------------------------------------------------------|
| One network for each case                      | nothing                                          | full training                                         |
| Learned starting point (meta-learning)         | a common initialisation is found from many tasks | a short training                                      |
| Network that generates networks (hypernetwork) | the generating network is trained on many tasks  | one evaluation, which yields the network for the case |
| Neural operator                                | the operator is trained on many solved cases     | one evaluation                                        |

For the second approach, Qin et al. search for initial weights from which the residual on a new task decreases quickly [Qin et al. 2022, ABSTRACT]. In one experiment of Huang et al. on Burgers’ equation, with randomly generated initial conditions and with their own method among those compared, three such methods needed about 200 training steps, compared with 1,200 from scratch, for nearly the same final error [Huang et al. 2021, Section 3.1 Burgers’ Equation]. A second variant of their own method did not reach this error [Huang et al. 2021, Section 3.1 Burgers’ Equation], and merely starting from a network trained for another case saved no steps [Huang et al. 2021, Section 3.1 Burgers’ Equation].

A cardiac example of the third approach estimates the electrical activation of a heart from a few given maps (Toloubidokhti et al. 2025). In its main experiment the maps were simulated, and the training and test maps came from the same four hearts and scars [Toloubidokhti et al. 2025, Section 4.1 Synthetic Data Experiments], and the authors ask for a study with unseen geometries [Toloubidokhti et al. 2025, Section 4.3 Conclusion &amp; Discussion]. The restriction to the training distribution thus applies to these methods as well.

**To remember.** If each case has its own measurements that a network should fit, methods that keep one network for each case are worth considering. If only the inputs change, an operator is simpler to use.

## 2. The Fourier layer

**In short.** A Fourier layer transforms its input into harmonics, multiplies each of the lowest ones by a learned weight, discards the others, and transforms the result back. For linear pulsating flow at one heart rate, one such layer can represent the exact map, provided that enough harmonics are kept. The loss from discarded harmonics depends on the output: in our artery, keeping two harmonics leaves an error of 13% in the flow and 29% in the wall shear stress, even if the weights of the two are exact.

The map from pressure gradient to flow consists of one weight for each harmonic. This suggests a design in which a network learns such weights from data. The Fourier neural operator (FNO) is built in this way, and it is one of the two designs on which most later operators are based. For the artery its central component can be compared with the exact answer, which shows both why the design suits this problem and what its main setting, the number of harmonics kept, costs.

### Weights for the lowest modes

In the general description the harmonics are called *modes*, because the coordinate may be a position instead of time. A Fourier layer performs four steps.

1.  It computes the modes of its input with the fast Fourier transform.
2.  It keeps the modes up to a fixed number $k_{\max}$ and sets the higher ones to zero [Li et al. 2020, Section 4 Fourier Neural Operator, ‘The discrete case and the FFT’].
3.  It multiplies each kept mode by a learned complex weight, which changes its size and its phase.
4.  It transforms the result back to the original coordinate.

With $\hat v_k$ for mode $k$ of the input and $W_k$ for its weight, the output is

$$
v'(t) = \sum_{|k| \le k_{\max}} W_k\, \hat v_k\, e^{2\pi i k t},
$$

where $t$ is the time as a fraction of the beat. Multiplying modes is equivalent to a convolution, in which the output at one instant collects contributions from all others. A single layer therefore connects the entire beat, whereas an ordinary convolutional layer connects only neighbouring points.

For the artery this formula is the exact solution. If $W_k$ is set to the weight of harmonic $k$ from the background section, the layer turns the pressure gradient into the flow without any error, as long as $k_{\max}$ is at least 6, the highest harmonic of the waveform. A layer trained on enough waveforms with these harmonics would have to find these weights, because no others reproduce the data.

The number of weights does not depend on the grid on which the waveform is recorded, so the same layer can be applied to 50 or 500 points. The fast transform requires equally spaced points [Li et al. 2020, Section 4 Fourier Neural Operator, ‘Quasi-linear complexity’], a restriction that becomes important for the shapes in §7.

**To remember.** A Fourier layer is suited to problems in which each mode of the input acts on the output through a factor of its own. This is exact for linear, periodic problems whose properties do not change along the coordinate.

### The loss from cut modes

The number of kept modes has to be chosen before training. More modes mean more weights to learn, and fewer mean that rapid changes are lost. How much is lost can be estimated in advance, if the waveform and the weights are roughly known. For this estimate the parts of the output are compared and not the parts of the input.

Suppose that the layer keeps harmonics 1 and 2 of the artery. Harmonics 3, 4, and 6 are lost, and their amplitudes in the flow are 1.1, 0.56, and 0.19 mL/s. The size of a sum of harmonics is measured by its root mean square over the beat, in which the mean value counts in full and each harmonic with half of its squared amplitude. The lost part amounts to 0.88 mL/s, and the entire flow to 6.9 mL/s, so the relative error is about 13%.

> **Calculation.** Error of the flow with harmonics up to 2: lost: √((1.099² + 0.560² + 0.191²) ÷ 2) = 0.883 mL/s; whole flow: √(6² + (3.986² + 2.133² + 1.099² + 0.560² + 0.191²) ÷ 2) = 6.855 mL/s; = 12.9%

The same calculation with the last row of the table gives the wall shear stress. It loses about 29%, more than twice as much, although the same layer and the same harmonics are used. The pressure gradient itself loses more than half.

| Harmonics kept, up to                     |   1 |   2 |   3 |   4 |   6 |
|:------------------------------------------|----:|----:|----:|----:|----:|
| Error of the flow                         | 25% | 13% |  6% |  2% |   0 |
| Error of the wall shear stress            | 50% | 29% | 16% |  6% |   0 |
| Part of the pressure gradient that is cut | 79% | 54% | 32% | 14% |   0 |

The three rows differ because the vessel weakens the harmonics to different degrees. The flow is an average over the cross-section, where the inertia of the blood suppresses rapid changes. The wall shear stress is determined by a thin layer at the wall, which follows rapid changes more readily. A layer that is adequate for one quantity can thus be inadequate for another one computed from the same input, as Figure 2 shows.

> **Calculation.** Error with harmonics up to 1, 2, 3, 4, and 6: flow 25.5%, 12.9%, 6.1%, 2.0%, 0.0%; wall shear stress 49.8%, 29.3%, 15.6%, 5.9%, 0.0%; part of the pressure gradient that is cut 78.9%, 53.9%, 32.2%, 14.4%, 0.0%

**Figure 2.** The same cut costs the wall shear stress more than the flow. Both charts show one beat: the exact curve, and the output of a layer that keeps harmonics 1 and 2 only. *Try:* keep more harmonics and find the first setting for which both errors are below 10%. *Simplified:* the kept weights are exact and not learned, so the errors shown come from the cut harmonics alone.

A related dependence was measured in a trained operator, although not in an FNO. The operator of Zhao et al. for blood flow in branching arteries, described in §5, is a transformer that reads and writes its waveforms as Fourier modes. The authors trained it with different numbers of these modes [Zhao et al. 2026, G.1 Fourier modes]. For single bifurcations of a small tree of seven arteries [Zhao et al. 2026, Appendix G Ablation Studies on Fourier Mode and Balanced Sampling], simulated for 1,819 virtual subjects [Zhao et al. 2026, Section 6.1 Experimental Setup, ‘Datasets’], the error of the velocity on the validation cases [Zhao et al. 2026, Figure 19] decreased from 4.7% with 16 modes to 0.5% with 128, and it increased again with 256. The authors explain the increase by higher modes that fit noise [Zhao et al. 2026, G.1 Fourier modes], although the data were simulated and the paper does not say which noise is meant. In this test the largest number of modes was thus not the best one, whereas in our calculation, where the weights are exact, more modes can only help.

**To remember.** Estimate the loss from cut modes in the quantity that is needed. The same number of modes can be sufficient for the flow and insufficient for the wall shear stress.

### From one layer to a network

A single Fourier layer is linear: twice the input gives twice the output. Most flow problems are not, because the wall moves, the vessel narrows, or the heart rate and the radius change together with the waveform. Single numbers such as the heart rate and the radius can be given to the operator as further inputs that are constant over the beat. A complete FNO therefore begins by raising the input to many channels, applies several Fourier layers with a nonlinear function after each, and reduces the channels to the output [Li et al. 2020, Section 3 Neural Operator]. A channel is one of several functions of the same coordinate that the network processes side by side.

Each layer also has a second path, a linear map applied separately at each point. It carries all modes, including those that the Fourier part discards. Together with the nonlinear functions, this path allows the network to produce modes above $k_{\max}$. The table above is therefore exact for a single Fourier layer, whereas for a trained network it is a guide to which modes matter.

The original paper used four such layers and 1,000 solved cases for training [Li et al. 2020, Section 5 Numerical experiments]. Its results on standard problems, measured by the authors on their own method, are given in the box.

**To remember.** The Fourier part of a network is limited to the kept modes, but the network as a whole is not. Test the modes of the output, and not only its mean error.

Results of the original Fourier neural operator

The best-known test concerns the two-dimensional Navier–Stokes equations in a periodic square, a problem without walls. The operator receives a simulated flow up to time 10 and predicts it from there up to a final time. The table shows the relative errors of two variants, one that treats time as a further coordinate and one that advances step by step, beside those of a U-Net, a common convolutional network. All flows were simulated, and 200 cases were used for testing [Li et al. 2020, Section 5 Numerical experiments].

| Viscosity | Final time | Training cases |      FNO, time as a coordinate |              FNO, step by step |                          U-Net |
|:----------|-----------:|---------------:|-------------------------------:|-------------------------------:|-------------------------------:|
| 0.001     |         50 |          1,000 | 0.9% [Li et al. 2020, Table 1] | 1.3% [Li et al. 2020, Table 1] | 2.5% [Li et al. 2020, Table 1] |
| 0.0001    |         30 |          1,000 |                            19% |                            16% |                            21% |
| 0.0001    |         30 |         10,000 |                             8% |                             8% |                            12% |
| 0.00001   |         20 |          1,000 |                            19% |                            16% |                            20% |

With lower viscosity the flow contains finer structures and becomes harder to predict. The authors shortened the predicted period as the flow became chaotic [Li et al. 2020, Section 5.3 Navier-Stokes Equation], so the rows for different viscosities do not show the effect of the viscosity alone. With 1,000 cases, all five networks tested had errors above 15% at the two lower viscosities [Li et al. 2020, Section 5.3 Navier-Stokes Equation], although the periods were shorter. Ten times as many cases reduced the errors of both variants by about half.

**To remember.** The error of an operator depends as much on the problem and on the number of training cases as on the design. An error is comparable with another one only for the same problem, the same predicted period, and the same number of cases.

#### The weights from the momentum balance (research level)

The weights of the background section follow from the balance of forces in the vessel. For a flow along the axis with velocity $u(r,t)$, driven by the pressure gradient $G(t)$,

$$
\rho\,\frac{\partial u}{\partial t} = G + \frac{\mu}{r}\frac{\partial}{\partial r}\!\left(r\,\frac{\partial u}{\partial r}\right), \qquad u(R,t) = 0 .
$$

Let one harmonic of the gradient be $\hat G e^{i\omega t}$ and the velocity $\hat u(r)\,e^{i\omega t}$. The time derivative becomes a factor $i\omega$, and the remaining equation in $r$ is solved by a Bessel function (Painter et al. 2006):

$$
\hat u(r) = \frac{\hat G}{i\omega\rho}\left[1 - \frac{J_0(z\,r/R)}{J_0(z)}\right], \qquad z = i^{3/2}\,\mathrm{Wo}, \quad \mathrm{Wo} = R\sqrt{\frac{\omega\rho}{\mu}} .
$$

Integration over the cross-section gives the flow, and the slope at the wall gives the wall shear stress. Both are written here as the steady value of a gradient of the same size, multiplied by a weight:

$$
\hat Q = \frac{\pi R^4 \hat G}{8\mu}\; \frac{8\,J_2(z)}{z^2 J_0(z)}, \qquad
\hat\tau_w = \frac{R\,\hat G}{2}\; \frac{2\,J_1(z)}{z\,J_0(z)} .
$$

For small $\mathrm{Wo}$ both weights approach 1, and the flow is quasi-steady. For large $\mathrm{Wo}$ the size of the first approaches $8/\mathrm{Wo}^2$ and that of the second $2/\mathrm{Wo}$. Since $\mathrm{Wo}^2$ is proportional to the frequency, the flow weakens harmonic $n$ in proportion to $1/n$ and the wall shear stress only in proportion to $1/\sqrt n$. This explains why cut modes cost the wall shear stress more.

**To remember.** The number of modes that an output requires can be estimated from the way in which its weights decrease with frequency. Quantities at the wall decrease more slowly than averages over the vessel.

## 3. Grids and aliasing

**In short.** An FNO can be evaluated on grids that it has not seen in training. This does not guarantee a correct result there. The nonlinear functions between the layers create rapid modes, and a grid that is too coarse represents these as slow ones, which the next layer then treats as genuine. Comparing the output on two grids can reveal this error.

Because the weights of a Fourier layer belong to modes and not to points, the network can be trained on a coarse grid and evaluated on a fine one. Li et al. demonstrated this on a simulated flow by training on a grid of 64 by 64 points in space and 20 in time and evaluating on one of 256 by 256 by 80 [Li et al. 2020, Section 5.4 Zero-shot super-resolution]. It is one of the main attractions of the design. That a network *runs* on every grid is, however, a weaker property than that it is *correct* on every grid. The difference arises from the sampling of rapid modes.

### How a coarse grid produces false modes

On a grid of $N$ equally spaced points in one beat, a harmonic with more than $N/2$ cycles cannot be recognised. Its values at the points are identical to those of a slower harmonic. This effect is called aliasing: on 16 points, harmonic 12 has the same values as harmonic 4.

> **Calculation.** Harmonic 12 on 16 points: 12 cycles and 16 − 12 = 4 cycles agree at every point, because cos(2π × 12j/16) = cos(2πj − 2π × 4j/16); the energy is read as harmonic 4

One might conclude that a grid suffices once it resolves the input. Inside the network this is not enough, because nonlinear functions create new harmonics. The simplest example is a square. The square of a wave with 6 cycles is a constant plus a wave with 12 cycles, since $\cos^2 x = \tfrac12 + \tfrac12\cos 2x$.

The highest harmonic of the artery’s waveform is the sixth. A grid of 16 points in one beat resolves it. If a layer squares this harmonic, the result contains harmonic 12, which the 16 points represent as harmonic 4. The next Fourier layer keeps harmonics up to 6, so it multiplies the false harmonic 4 by the weight of the true one and adds it to the flow. For this example, more than 18 points are required to keep the false harmonic out of the kept band.

> **Calculation.** Points for a square with six kept harmonics: the square reaches harmonic 2 × 6 = 12; on N points it is read as N − 12, which lies outside the kept band if N − 12 \> 6; N \> 18

**Figure 3.** A grid that resolves the input can still be too coarse for the network. Above, the square of harmonic 6 and its values on 16 points of the grid. The coloured curve is a wave with 4 cycles, which passes through the same points. Below, the harmonics computed from these points, with the band kept by the next layer shaded. *Try:* change to 20 and to 32 points. *Simplified:* a square stands for the nonlinear functions of a real network, which create more than one new harmonic.

The common nonlinear functions are not squares. The function used in the original FNO, which sets negative values to zero, creates modes without an upper limit [Bartolucci et al. 2023, Section 4 Examples, ‘Fourier Neural Operators (FNO)’]. No grid is then fine enough to exclude aliasing entirely, although the false modes become smaller as the grid is refined, because the amplitudes of the new modes decrease with their frequency. In their experiments with randomly generated periodic functions of one variable, and not with a flow, Bartolucci et al. found that the output of an FNO changed when it was evaluated at another resolution [Bartolucci et al. 2023, Section 5.1 Assessing Representation Equivalence, ‘Training and Evaluation’].

**To remember.** A grid has to resolve the modes that the network creates, and not only those of the input. Resolving the input is a necessary condition and not a sufficient one.

### Aliasing and missing modes

Two different faults produce a similar mean error. Either the network lacks the modes that the output needs (§2), or the grid adds false ones. The remedies are different: more kept modes in the first case, a finer grid or a different design in the second. Three observations separate them.

| Observation                             | Missing modes                                     | Aliasing                                      |
|:----------------------------------------|:--------------------------------------------------|:----------------------------------------------|
| Same network, evaluated on a finer grid | output nearly unchanged                           | output changes                                |
| Location of the error in the spectrum   | mainly above $k_{\max}$                              | also in the low modes                         |
| Remedy                                  | more modes, or an output with fewer rapid changes | finer grid, or a design that limits new modes |

A change between grids can also have other causes, such as the transfer of the input to the new grid or the treatment of the edges. Aliasing is the probable cause only if these are excluded. The statements concern a network with fixed weights. A network trained and tested on the same coarse grid may partly compensate for aliasing during training. Its test error is then small, and the fault appears only on another grid.

Designs that reduce the problem evaluate the nonlinear function on a finer grid. The convolutional neural operator of Raonić et al. raises the resolution, applies the function, and lowers the resolution again [Raonić et al. 2023, Section 2 Convolutional Neural Operators, ‘Activation Layer’]. This reduces aliasing at the price of more computation. The mathematical conditions under which a network and its grid agree are discussed in the background module M3 §9.

**To remember.** Evaluate a trained operator on at least two grids. If the output changes, the grid contributes to the error, whatever the test error on the training grid is.

## 4. DeepONet

**In short.** DeepONet reads the input function at fixed sensors and gives the output at any requested point. One network computes coefficients from the readings, and a second one supplies the functions that these coefficients combine. The sensors are part of the trained model: other positions, or another number of them, make the input unreadable or wrong.

The Fourier layer requires a regular grid for both input and output. Measurements rarely have this form. A pressure catheter records at its own rate, and the velocity may be needed at one point near the wall and not on an entire grid. DeepONet, introduced in 2019, separates the two sides. It places no requirement on the output points, but a strict one on the input.

### Branch and trunk

DeepONet consists of two networks. The *branch* network receives the input function as a list of values, measured at fixed positions called sensors, and computes $p$ coefficients. The *trunk* network receives the coordinates of the requested output point and computes $p$ values, one for each of $p$ learned functions. The output is the sum of the products:

$$
u(y) = \sum_{j=1}^{p} b_j(\text{readings})\; \phi_j(y),
$$

where $b_j$ are the coefficients from the branch, $\phi_j$ the functions from the trunk, and $y$ the output point, for example a radius and an instant of the beat. The trunk supplies a common set of shapes for all cases, and the branch states how much of each shape a particular case contains.

For the artery the exact version can be written down. The waveform consists of a mean and the harmonics up to 6. Harmonic 5 is absent in our example but may occur in others of the family. Each harmonic has two unknowns, a cosine and a sine part, so there are 1 + 2 × 6 = 13 unknowns. The trunk needs 13 functions of radius and time, the velocity patterns that belong to these parts. The branch needs at least 13 readings in one beat to determine the 13 coefficients.

Their places matter as much as their number. If the 13 readings are spread evenly over the beat, a relative error of the readings does not grow in the unknowns. If all 13 are taken within its first half, one every 1/26 of a beat, they still determine the unknowns in theory, but the relative error can grow by a factor of up to about 276,000. In practice such readings are useless. The mean and the slow harmonics suffer most, because they hardly differ from one another within half a beat.

> **Calculation.** Largest growth of a relative error from 13 readings to the 13 unknowns: Condition number of the matrix that turns the unknowns (mean, and cosine and sine parts of six harmonics, scaled to equal size) into the readings; Readings every 1/13 of a beat: 1; Readings every 1/26 of a beat: about 276,000

For nonlinear problems no such list exists, and both networks are trained from solved cases. The number of sensors is then found by experiment. In simulated tests of a pendulum over a short time, Lu et al., the authors of DeepONet, observed that the error decreased quickly up to about 10 sensors and hardly beyond [Lu et al. 2019, Section 4.2 Gravity pendulum with an external force, ‘4.2.1 Number of sensors’]. A prediction over five times that time required about 25 sensors [Lu et al. 2019, Section 4.2 Gravity pendulum with an external force, ‘4.2.1 Number of sensors’], and less smooth inputs also required more [Lu et al. 2019, Section 4.2 Gravity pendulum with an external force, ‘4.2.1 Number of sensors’]. This agrees with the count for the artery, where every additional harmonic requires two further readings.

**To remember.** Estimate the number of sensors from the fastest change that the input can contain. A waveform with harmonics up to $n$ requires at least $2n + 1$ readings in one beat. Spread them as evenly as possible, because crowded readings amplify the noise.

### Sensors as part of the model

The branch receives a list of numbers and no positions. Its first entry always means “the value at the first sensor”. Lu et al. state the condition plainly: the sensors must be at the same positions for every input, although these positions may be irregular [Lu et al. 2019, Section 1 Introduction]. In the terms of §1, DeepONet accepts any output point but not any input grid.

Suppose that a second recording device starts one fortieth of a beat late, which is 21 ms at 72 beats per minute. The 13 values are correct, but the network assigns them to the wrong instants. If these values are read as if on time, the flow has an error of about 12%, although neither the network nor the measurement is faulty. In this case the flow has the right shape and is only shifted in time, which may be harmless for a mean value and harmful for a comparison with another signal. A device with only nine readings causes a different error. The list has the wrong length, and even a network built for nine readings would confuse harmonic 6 with harmonic 3.

> **Calculation.** Readings 1/40 of a beat late: 60 s ÷ 72 ÷ 40 = 21 ms; harmonic n is turned by n × 9°, and the error of the flow is 11.5%

> **Calculation.** Nine readings instead of thirteen: harmonic 6 is read as 9 − 6 = 3; error of the flow with exact weights 4.3%, against 0.0% with thirteen readings

**Figure 4.** The branch network depends on its sensors. Above, the pressure gradient with 13 readings in one beat, each taken 21 ms later than the network assumes. Below, the exact flow, and the flow that a DeepONet with exact coefficients computes from these readings. *Try:* take the readings on time, then reduce their number. *Simplified:* no network is trained here, and for each number of readings the best possible branch is used, so the errors shown come from the sensors alone.

In practice, readings from another device are first interpolated to the positions of the sensors. This is a further step with an error of its own, and it cannot restore changes that were too fast for the original readings.

DeepONet and FNO are related. Lu et al. show that an FNO can be regarded as a DeepONet whose functions are fixed waves [Lu et al. 2021a, Section 6 Summary]. In their comparison on 16 problems, both performed similarly in most of them, once suitable extensions were used [Lu et al. 2021a, Section 6 Summary]. One major difference concerned noise: on two problems with waves, the transport of a wave and instability waves in a high-speed flow [Lu et al. 2021a, Section 6 Summary], 0.1% of noise in the test inputs was enough to make the FNO fail [Lu et al. 2021a, Section 6 Summary], whereas DeepONet remained usable. The networks had been trained without noise, and the authors include developers of DeepONet. For the choice between the two, the form of the data is thus the first criterion, and a test with realistic noise the second.

**To remember.** Record the sensor positions together with the trained network, and convert every new input to them. The network cannot detect readings from other positions.

## 5. Inputs outside the training range

**In short.** Training determines an operator only for the inputs it contains. Outside, the output can still look smooth and plausible, but no training case constrains it, and the test error gives no indication. Our calculation shows the cause with four simple formulas and without a network: all agree with the exact value within about 2% inside the training range, and far outside it three of them are wrong by 70 to 81%, whereas the fourth remains accurate. In an operator for arterial networks, described in a preprint, the errors were five to seven times larger for conditions outside the training range. A warning has to come from a separate check of the input or of the equation.

An operator is trained once and then used many times, often by others than those who trained it. Sooner or later it receives an input that differs from the training cases: a faster heart rate, a stiffer vessel, or a waveform with a sharper peak. A numerical solver treats such a case like any other, within the limits of its equations and its mesh. An operator computes an output as well, but on a different basis. This section examines how large the error can become, and how such inputs can be recognised.

### Agreement inside, disagreement outside

The cause can be shown without a network, because a trained operator is also a formula with adjustable parameters that was fitted to examples. The following calculation is ours. It contains no trained operator, so it shows what can happen outside a training range, and not how large the error of an operator is or how often it occurs.

The weight of the first harmonic of the artery depends on the heart rate, because a faster beat raises the Womersley number. At 72 beats per minute it is 0.17, and at 120 it is 0.11. An operator that had only seen 72 beats per minute, and that receives no heart rate as an input, would continue to apply 0.17 and overestimate this harmonic by more than half.

> **Calculation.** Weight of the first harmonic at 120 beats a minute: Womersley number 6.04 × √(120 ÷ 72) = 7.80; weight 0.1097 instead of 0.1735; 0.1735 ÷ 0.1097 = 1.58

Now let the heart rate be an input, with training cases between 60 and 90 beats per minute. Four formulas are fitted to the exact weights at 60, 65, 70, and so on up to 90: a straight line, a quadratic, a cubic, and a power law. Inside the range all four are accurate, with a largest error of 2% for the straight line and far less for the others. Outside they separate, as Figure 5 shows.

| Formula       | Largest error, 60 to 90 | Error at 120 | Error at 150 |
|:--------------|------------------------:|-------------:|-------------:|
| Straight line |                      2% |         −29% |         −81% |
| Quadratic     |                    0.2% |         +15% |         +74% |
| Cubic         |                   0.02% |          −8% |         −70% |
| Power law     |                   0.06% |          +1% |          +1% |

> **Calculation.** Largest error between 60 and 90 beats a minute, then the error at 120 and at 150: straight line 2%, −29%, −81%; quadratic 0.17%, +15%, +74%; cubic 0.02%, −8%, −70%; power law 0.059%, +1%, +1%

**Figure 5.** Formulas that agree inside the training range can differ widely outside it. The broad line is the exact weight of the first harmonic. The other lines are four formulas fitted between 60 and 90 beats per minute, the shaded range. *Try:* move the heart rate from 90 upwards and read the errors. *Simplified:* the formulas have two to four parameters, whereas a neural operator may have millions, and only one weight is shown.

The calculation suggests three cautions for operators, although it does not test any. First, a test with further cases between 60 and 90 beats per minute would confirm all four formulas. Second, the smallest error inside does not indicate the best formula outside: the cubic is the most accurate one inside the range and fails at 150 beats per minute. Third, the power law succeeds because it happens to have nearly the form that the equation of motion prescribes at high frequencies (§2, Research part). The data did not reveal this. It is knowledge about the physics that the choice of the formula contributed.

A second kind of gap is less visible. If none of the training waveforms contains harmonic 8, then the training error of a single Fourier layer does not depend on the weight of harmonic 8 at all. This weight keeps whatever value the start of training or the regularisation gave it. A single input with a sharp notch, and thus with harmonic 8, is then multiplied by an arbitrary number, even though its heart rate, mean, and peak lie well inside the usual range. In a complete network the nonlinear functions can produce this harmonic during training, so its weight is not entirely free, but the answer to such an input is still untested. The range of the inputs therefore has to be described by their shape as well as by their size.

**To remember.** Agreement on held-out cases from the training range says nothing about cases outside it. Ask for a test in which one property, such as the heart rate, was deliberately moved beyond the range.

### A test on arterial networks

Among the studies of blood flow read for this lecture, few report such a test. Zhao et al. do so for networks of arteries (Zhao et al. 2026). They divide the arterial tree into bifurcations, train one operator for a single bifurcation, and apply it to all of them repeatedly, until the waveforms at the joints agree [Zhao et al. 2026, Section 4.2 Multi-Level Schwarz Waveform Relaxation by BU with Parameter Lumping]. The operator is the transformer mentioned in §2. The training cases come from a one-dimensional solver with elastic walls (see M5 §13), which computed 1,783 virtual subjects for a tree of 55 arteries [Zhao et al. 2026, Section 6.1 Experimental Setup, ‘Datasets’]. All comparisons are with this solver and not with measurements.

| Test                                                         |                    Pressure error | Velocity error |
|:-------------------------------------------------------------|----------------------------------:|---------------:|
| Same kind of subjects, full tree of 55 arteries              |  1.2% [Zhao et al. 2026, Table 9] |           2.2% |
| Tree reduced to 35 arteries, without retraining              |  3.0% [Zhao et al. 2026, Table 9] |           8.7% |
| Stiff arteries and high blood pressure, mean of all 32 cases | 7.6% [Zhao et al. 2026, Table 10] |            12% |
| The same, group with the stiffer vessels                     | 9.0% [Zhao et al. 2026, Table 10] |            15% |

The third test is instructive because of the way in which it leaves the training range. In the training cases, the stiffest arteries were also the wide ones, as in healthy ageing. The test cases combined stiff arteries with the diameters of younger subjects, and with a higher pressure [Zhao et al. 2026, Section 6.7 OOD with Elastic Vascular Aging and Hypertension], as a model of vessels that age early. The authors name this new combination as the source of the shift. It was not the only change, however. The stiffness of the large elastic arteries was raised to as much as 2.5 times the baseline [Zhao et al. 2026, Section 6.7 OOD with Elastic Vascular Aging and Hypertension], whereas the training cases ended at 2.25 times [Zhao et al. 2026, Table 3]. The test therefore does not separate the effect of the combination from that of the greater stiffness. The errors rose to between five and seven times the values for ordinary subjects.

> **Calculation.** Errors outside against inside the training range: pressure 7.6 ÷ 1.15 = 6.6; velocity 12.0 ÷ 2.21 = 5.4

The authors nevertheless call the performance robust [Zhao et al. 2026, Section 6.7 OOD with Elastic Vascular Aging and Hypertension]. They compare the errors in their other tests with the 5 to 10% by which one-dimensional models are said to deviate from measurements or three-dimensional solutions [Zhao et al. 2026, Section 6.4 Network-Level Performance]. Such a comparison should be read with care, because the error of the operator is added to that of its solver and does not replace it. The study is a preprint, the two groups contained 16 simulated cases each [Zhao et al. 2026, Table 10], and the authors tested their own method. They name severe narrowings and aneurysms as future work [Zhao et al. 2026, Section 7 Conclusion].

**To remember.** An input can lie outside the training range although each of its properties lies inside, if their combination is new. Examine the combinations that the training cases contain, and not only the ranges.

### Recognising an unfamiliar input

The output itself gives no reliable sign, because it can remain smooth and of a plausible size. Three checks are available, and they can be combined.

1.  **Compare the input with the training inputs.** Elhadidy et al. predict the time-averaged wall shear stress in idealised aneurysms from the concentration of a substance carried by the flow [Elhadidy et al. 2026b, Abstract], both taken from simulations of the flow. For their own method, they store a compact description of the training inputs, from which a familiar input can be reconstructed and an unfamiliar one cannot [Elhadidy et al. 2026b, Section 2.8 SLE-FNO Routing]. The threshold is a compromise. Setting it so strictly that all unfamiliar inputs were detected also reduced the rate at which familiar inputs were assigned correctly, by about 7% [Elhadidy et al. 2026b, Section 2.8 SLE-FNO Routing]. The study used 230 simulations, of which only 30 belonged to the three unfamiliar groups [Elhadidy et al. 2026b, Section 2.2 Dataset, ‘2.2.1 Overview’].
2.  **Insert the output into the equation.** If the governing equation is known, the residual of the predicted solution can be computed for any input, without a solved case. The velocity at the wall has to be checked as well, because an error such as a constant offset of the velocity leaves no residual (see Lecture 1 §5). In the artery, an operator that computed the entire velocity of the first harmonic with the weight of the straight line at 150 beats per minute would leave 81% of the driving gradient of the first harmonic unbalanced. [Calculation: Remainder of the momentum balance for the straight line at 150 beats a minute: the fitted weight is 0.19 of the exact one; the remainder is 1 − 0.19 = 0.81 of the driving gradient of that harmonic] The remainder is this large because a velocity with 19% of the correct weight balances only 19% of the gradient. This check requires the entire velocity field and not only the flow.
3.  **Solve some of the cases.** A few new inputs are also computed by the solver, in particular those that the first two checks mark as unusual.

Another option is to prevent such inputs. In a study of two patients with a surgically altered circulation, Ryan et al. use an operator to infer parameters, and restrict the search to inputs like those of the training [Ryan et al. 2026, Patient-Specific Physical Parameter Inference]. The operator is then never used outside its range. If the true state of the patient lies outside, however, the inferred parameters are necessarily wrong, and the restriction hides this.

**To remember.** Attach a check of the input to every operator that others will use. Decide in advance what happens to a rejected input, for example a computation by the solver.

## 6. The equation in the operator’s loss

**In short.** An operator can also be trained on the residual of the equation, evaluated on its own outputs. This requires inputs but no solved cases, and it can replace part of the solver runs. In three tests by the authors of such an operator, on simulated problems with coarse solved cases, adding the equation reduced the error on the finest grid by between a quarter and nine tenths. In two others, over longer time intervals, adding it to the training hardly reduced the error. Without any solved case the error was low in one setting and very high in another. The same residual can correct the operator’s answer for one particular case, provided that the values at the wall are also right and the equation describes that case.

Solved cases are the main expense of an operator, and the previous section showed that they also limit its range. The governing equation offers a second source of information. Lecture 1 used it to train a network for one solution. The same idea applies to an operator, with one difference: the equation now has to hold for every input of a family.

### Training without solved cases

An operator trained in this way is called *physics-informed*. Its loss has two parts. The data loss compares outputs with solved cases. The equation loss inserts the output into the equation and measures the residual, for which only the input is needed. As in Lecture 1, the conditions at the wall and at the start are added as further terms or built into the network. New inputs can be drawn without limit during training [Li et al. 2021, Section 3.1 Physics-informed operator learning], because generating an input costs almost nothing compared with solving for it.

For the artery the effect of the equation loss can be stated exactly. Suppose that the operator multiplies harmonic $n$ by $c_n$ times the correct weight, for the velocity as for the flow, so that the velocity at the wall remains zero. The equation of motion then leaves a residual of $(c_n - 1)\,G_n$, where $G_n$ is the amplitude of this harmonic in the pressure gradient. The residual vanishes only for $c_n = 1$. Every kept weight is therefore determined by the equation and the wall condition, without a single solved case, provided that some training input contains the harmonic. A discarded harmonic has $c_n = 0$ and leaves its entire gradient as a residual. The equation loss makes this visible but cannot remedy it, because the layer has no weight to adjust.

The residual requires derivatives of the output. For DeepONet they are obtained by automatic differentiation with respect to the output point, as in Lecture 1. An FNO returns values on a grid, so its derivatives are computed by finite differences, in Fourier space, or by differentiating through the last layers [Li et al. 2021, Section 3.3 Derivatives of neural operators]. The errors of these derivatives enter the loss. Because the equation loss is evaluated on a grid, that grid also has to resolve the solution (§3).

**To remember.** The equation loss can replace part of the solved cases, but not the choice of inputs. A condition that never occurs among the training inputs is not learned from the equation either.

### Size of the benefit

Li et al. compared FNOs trained with data alone and with data and the equation, on three standard problems and always on their own method (Li et al. 2021). For each problem there were 800 to 1,000 simulated cases for training [Li et al. 2021, Section 4.1 Operator learning with physics constraints] and 200 to 500 for testing [Li et al. 2021, Section 4.1 Operator learning with physics constraints]. The solved cases were available on a coarse grid only, and the equation was evaluated on a finer one. The table shows the error at the coarse resolution of the data and at the finest one tested.

| Problem                            |              Data only, coarse and fine | Data and equation, coarse and fine |
|:-----------------------------------|----------------------------------------:|-----------------------------------:|
| Burgers’ equation, one-dimensional | 0.3% and 3.8% [Li et al. 2021, Table 1] |                      0.2% and 0.4% |
| Darcy flow in a porous medium      | 5.4% and 9.5% [Li et al. 2021, Table 1] |                      5.2% and 1.6% |
| Kolmogorov flow, two-dimensional   | 8.3% and 8.3% [Li et al. 2021, Table 1] |                      6.0% and 6.0% |

The benefit depends on what the data lack. In the first two problems the equation supplied the fine detail that the coarse data did not contain, and the error at the finest resolution fell by factors of about ten and six. In the third it fell by about a quarter, although the equation was evaluated there on 2,200 inputs, against 800 solved cases [Li et al. 2021, Section 4.1 Operator learning with physics constraints]. In a further test on this flow, over a short time interval, the error was 6.2% without any solved case, 6.0% with 800, and 5.0% with 2,200 [Li et al. 2021, Table 3]. Solved cases remained useful although the equation was known.

For the same type of flow over a time interval four times as long [Li et al. 2021, Section 4.1 Operator learning with physics constraints, ‘Chaotic Kolmogorov flow’], a further table of the paper gives an error of 74% without solved cases [Li et al. 2021, Table 7]. The low error without data thus depended on the setting. With 4,000 solved cases the error was 24% [Li et al. 2021, Table 7], against 25% for these 4,000 without the equation [Li et al. 2021, Table 7]. The operator trained without solved cases had the largest error of the three and the smallest residual.

The equation alone can also fail in training. For the build-up of a two-dimensional flow over a long time interval, neither a physics-informed network nor the physics-informed operator reached an error below 50% without data [Li et al. 2021, Section 4.2 Solve equation using operator ansatz, ‘Long temporal transient flow’]. The authors attribute this to the difficulty of carrying the initial condition to late times [Li et al. 2021, Section 4.2 Solve equation using operator ansatz, ‘Long temporal transient flow’] by the equation loss alone, a subject of Lecture 3. With 4,800 solved cases the error was 2.9%, close to the 3.0% of data alone [Li et al. 2021, Section 4.2 Solve equation using operator ansatz, ‘Long temporal transient flow’], on average over only five test cases [Li et al. 2021, A.3 Long temporal transient flow]. Correcting each case separately, as described below, reduced it to 1.8% [Li et al. 2021, Section 4.2 Solve equation using operator ansatz, ‘Long temporal transient flow’].

**To remember.** Compare an operator trained with the equation with the same operator trained on data alone, because the benefit varies from problem to problem. Judge both by their error on solved cases, since the residual can rank them the wrong way round.

### Correcting a single case

After training, the residual can be used once more, for one new input. The parameters of the operator are adjusted for this input alone, until the residual of its output is small. This is the training of Lecture 1 with a better starting point. Its price is that the case no longer requires a single evaluation but an optimisation.

Li et al. measured this on the simulated Kolmogorov flow, at a Reynolds number of 500 and averaged over 20 cases [Li et al. 2021, A.4 Chaotic Kolmogorov flow, ‘Comparison study’]. All three rows of the table were obtained by the authors of the operator.

| Trained on the residual of one case           |                          Error |    Time |
|:----------------------------------------------|-------------------------------:|--------:|
| Physics-informed network, from random weights |  19% [Li et al. 2021, Table 4] | 4,600 s |
| Same operator design, from random weights     | 0.9% [Li et al. 2021, Table 4] |   610 s |
| Operator trained beforehand                   | 0.9% [Li et al. 2021, Table 4] |   470 s |

Most of the gain did not come from the earlier training, because the design alone reached the same error. The earlier training shortened the correction by about a fifth. In another test, over a longer time interval and at high Reynolds numbers, starting from a trained operator also gave a lower error [Li et al. 2021, A.5 Transfer learning across Reynolds numbers], on average over 40 cases [Li et al. 2021, A.5 Transfer learning across Reynolds numbers]. At lower Reynolds numbers it gave no consistent gain in accuracy [Li et al. 2021, Table 8]. The times are only a rough guide. For its experiments in general, the paper names two types of graphics processor [Li et al. 2021, Appendix A Implementation details] but not which of them gave these times.

The correction is particularly useful near the edge of the training range, because it requires no solved case. It relies entirely on the equation, however. If the real vessel has a moving wall and the equation assumes a rigid one, the correction moves the output towards the solution for the rigid wall. The residual becomes small, and the error against the real flow may remain. Lecture 1 §5 examines this distinction in detail.

**To remember.** A small residual, together with the right values at the wall and at the start, shows that the output nearly satisfies the equation for the stated input. How close it is to the solution depends on the constant of the equation (see Lecture 1 §5). Whether the equation describes the vessel has to be judged by measurements.

## 7. Vessels and hearts of different shape

**In short.** The designs of §2 and §4 assume one fixed domain, but every patient has a vessel or heart of another shape. Shapes can be mapped to a common reference, described by a graph on their own mesh, transferred to a regular grid, or treated as sets of points. A low error on shapes generated in the same way as the training shapes does not show that real ones are predicted equally well. In one cardiac study, with computed and not measured activation, the mean errors of two networks were 1 to 2% on synthetic hearts, 3 to 4% on hearts of young adults, and 6 to 8% on hearts of patients with heart failure.

In the running example only the waveform changed, and the vessel stayed the same. For patients the reverse is often the main difficulty. Two carotid arteries differ in their bends, their branching angle, and possibly in a narrowing, and the flow depends strongly on these features. The shape therefore has to become an input of the operator. It is an awkward input, because the domain on which the solution is defined changes with it.

### Four ways to represent a shape

**A common reference.** All shapes are mapped smoothly onto one reference shape, on which an ordinary operator is trained. DIMON follows this approach and learns the problem on the reference domain, with the equation changed accordingly [Yin et al. 2024, ¶4]. A straight vessel of variable radius is the simplest case: with the radial position given as a fraction of the radius, all such vessels coincide. The approach requires that the shapes can be deformed into one another. A vessel with an additional branch cannot be reached in this way, and the authors exclude such cases [Yin et al. 2024, ¶79].

**A graph on the mesh.** The points of the numerical mesh become the nodes of a graph, and the network passes information between neighbours. A graph neural network of this kind accepts any mesh. In each step, information travels only to adjacent nodes, so many steps are required to connect the inlet with the outlet, and refining the mesh increases their number.

**A regular grid in between.** One layer collects the values from the irregular points onto a regular grid, Fourier layers process them there, and a further layer returns them to the points of interest. The geometry-informed neural operator (GINO) combines graph layers and Fourier layers in this way [Li et al. 2023, Abstract]. The grid has to resolve the thinnest relevant structure, for example the layer of blood near the wall. If it does not, detail is lost before the Fourier layers begin.

**A set of points.** The shape is given as a cloud of points, and attention, the operation used in language models, lets every point take account of the others. The box below explains how the cost of this is limited.

**To remember.** Choose the representation by the way in which the shapes differ. For smooth variations of one form a common reference is sufficient, whereas additional branches or changing meshes require one of the other three.

Attention over points

If each of $N$ points compares itself with every other one, the cost grows with $N^2$, which is prohibitive for meshes with hundreds of thousands of points. Transolver therefore assigns the points to a small number of groups according to their state [Wu et al. 2024, Abstract], lets the groups exchange information, and returns the result to the points. For a fixed number of groups the cost then grows only in proportion to $N$.

Which part of this design is responsible for its accuracy is disputed. Hu et al. describe it as a special case of linear attention, a cheaper form of the operation, and report that the exchange between the groups can even reduce accuracy [Hu et al. 2025, Abstract].

**To remember.** Methods for points avoid the regular grid. Whether they are correct on a finer mesh than that of the training still has to be tested, as in §3.

### Shapes from another source

Training an operator on shapes requires thousands of them, more than most image collections contain. They are therefore often generated by a statistical shape model, which varies the shapes of a small number of real organs. The resulting operator is trained on the distribution of this model, and not on the distribution of patients. §5 then applies with full force.

A study of the electrical activation of the left ventricle shows the difference. Activation is the wave of excitation that precedes each contraction, and the operator predicts the time at which it reaches each point of the heart muscle. Naghavi et al. generated 35,000 shapes with a model built from 75 real ventricles [Naghavi et al. 2026, LV geometries] and computed the activation of each by finite elements, with a common model of the electrical activity of heart tissue [Naghavi et al. 2026, Governing equations of cardiac electrophysiology]. They trained a graph network and a GINO on half of these cases [Naghavi et al. 2026, Geometric DL surrogate modeling], and then tested both on 275 ventricles of real persons [Naghavi et al. 2026, Performance analysis of GNN and GINO models], for which the same solver supplied the reference.

| Test set                    | Cases |                                                           Graph network | GINO |
|:----------------------------|------:|------------------------------------------------------------------------:|-----:|
| New synthetic shapes        | 8,750 | 2.4% [Naghavi et al. 2026, Performance analysis of GNN and GINO models] | 1.4% |
| Young adults                |   225 |                                                                    3.2% | 4.4% |
| Patients with heart failure |    50 | 7.8% [Naghavi et al. 2026, Performance analysis of GNN and GINO models] | 6.4% |
| Both groups of real shapes  |   275 | 4.1% [Naghavi et al. 2026, Performance analysis of GNN and GINO models] | 4.8% |

On synthetic shapes GINO had about half the error of the graph network. In the mean over all real shapes this advantage disappeared. By the authors’ account, the graph network was slightly better on the young adults, and the two were similar on the patients [Naghavi et al. 2026, Performance analysis of GNN and GINO models]. In the authors’ interpretation, the mismatch between synthetic and real shapes limited the result, and not the capacity of the networks [Naghavi et al. 2026, Discussion]. The means also conceal the difficult cases. Among the patients with heart failure, the largest error was 49% for the graph network and 24% for GINO [Naghavi et al. 2026, Performance analysis of GNN and GINO models]. In cases close to the largest error, the graph network did not even reproduce the pattern of activation [Naghavi et al. 2026, Performance analysis of GNN and GINO models], whereas GINO reproduced it roughly, with large errors in the times [Naghavi et al. 2026, Performance analysis of GNN and GINO models]. The activation times were computed and not measured, so the study tests the transfer to real shapes and not agreement with real hearts. Such models of the heart are the subject of another series (see hc2).

**To remember.** A ranking of designs on synthetic shapes need not hold for real ones. Test on shapes from another source, and report the worst cases as well as the mean.

## 8. Operators and reduced models

**In short.** Classical reduced models also compute new cases of a family quickly. They combine a few precomputed patterns, and find the coefficients from the equation or by a simple fit. In a recent comparison on two simulated problems, polynomial methods required less data than neural operators when the inputs were smooth, whereas the Fourier neural operator was better for rough inputs. The choice depends on the smoothness of the inputs, the form of the data, the number of parameters, and whether the equation is available.

Solving many related cases is a much older task than neural operators. Engineers have worked on the approach that led to the reduced basis method since the 1970s [Bhattacharya et al. 2020, 1.1. Literature Review]. Reduced basis methods belong to the reduced-order models, which should not be confused with one-dimensional models of blood flow, in which the physics itself is simplified. A comparison among networks does not show whether a network is needed at all. This section therefore asks when a reduced model is the better choice.

### A few patterns and their coefficients

The solutions of one family usually resemble each other. A reduced basis method uses this fact in two steps. First, a number of cases are solved in full, and the few patterns that best reproduce these solutions are extracted, for example by proper orthogonal decomposition. Second, a new solution is written as a sum of these patterns, and only their coefficients are computed. In the classical version, they are determined by inserting the sum into the equation.

This has the same form as DeepONet: coefficients that depend on the case, multiplied by functions that are common to all cases. The difference lies in how the coefficients are found. The classical method needs the equation, whereas a network that learns the coefficients from solved cases does not [Bhattacharya et al. 2020, 2.4. Comparison to Existing Methods]. Several designs lie between the two. One variant of DeepONet, for instance, takes its functions from a proper orthogonal decomposition instead of a trunk network. In tests on flow through porous media of three complex shapes, by a group that includes developers of DeepONet, it was more accurate than the original DeepONet in all three [Lu et al. 2021a, Table 5]. On the instability waves of §4, whose sizes differ by a factor of more than a hundred [Lu et al. 2021a, Section 5.4 Wave propagation for continuous and discontinuous problems, ‘Results’], however, its error was 21%, against 9% for a DeepONet that also received waves of the coordinates as inputs [Lu et al. 2021a, Section 5.4 Wave propagation for continuous and discontinuous problems, ‘Results’].

In the artery at a fixed heart rate, the velocity is a combination of 13 patterns, as counted in §4. A reduced model with these 13 patterns is exact, and its coefficients are found directly from the equation. No training is required. A neural operator could at best equal this model. It becomes interesting when the number of patterns grows large, for example if the shape of the vessel varies, or if no equation is available.

A small set of patterns is not always sufficient. If a sharp front or a jet moves to another place in each case, every position requires patterns of its own. The number of patterns then grows quickly, and this limits every method that adds fixed patterns, including DeepONet.

**To remember.** Before training a network, compute how many patterns are needed to reproduce the solved cases. If a few suffice, a reduced model is a strong candidate and always a useful comparison.

### Two comparisons

Bhattacharya et al. compared the two ways of finding the coefficients, with the same patterns, on flow through a porous medium. The errors of the reduced basis method and of their network were very close [Bhattacharya et al. 2020, 4.3. Darcy Flow]. The advantage of the network was the time for each new case, which is examined in Lecture 6. Even a purely linear map between the coefficients gave comparable errors here. For Burgers’ equation, a more strongly nonlinear problem, the linear map was much worse than the network [Bhattacharya et al. 2020, 4.4. Burgers’ Equation].

Westermann et al. compared neural operators with *polynomial surrogates*, which approximate the coefficients by polynomials of the input parameters (Westermann et al. 2026). They used two simulated problems on a square, diffusion and the deformation of an elastic material, and varied the smoothness of the inputs. A smooth input is dominated by a few slow modes, whereas in a rough one the fast modes also carry weight. The result depended on this property.

- For smooth inputs the polynomial methods needed less data and less time for each evaluation [Westermann et al. 2026, Section 7 Conclusions].
- For rough inputs the neural operators, and the FNO in particular, tended to be more accurate [Westermann et al. 2026, Section 7 Conclusions]. The FNO also improved fastest as data were added [Westermann et al. 2026, Section 6.3 Performance, ‘6.3.1 L μ 2 L^2mu -error vs number of training data n n’], although its own accuracy there remained comparatively low [Westermann et al. 2026, Section 7 Conclusions].
- No method worked without adjustment, and the authors conclude that there is no best method in general [Westermann et al. 2026, Section 7 Conclusions].

The study is a preprint, and its two problems are far simpler than blood flow. Its approach can nevertheless be transferred: the methods were compared by their error for a given number of solver runs [Westermann et al. 2026, Section 6.3 Performance, ‘6.3.1 L μ 2 L^2mu -error vs number of training data n n’], and each was tried with a range of settings. The solver runs themselves differed, because a polynomial method chooses its own points. Our artery favours simple methods for a reason other than smoothness: with harmonics up to 6, its waveform is described by only 13 numbers.

**To remember.** Include a reduced model or a polynomial fit in the comparison, with the same number of solver runs. An advantage over other networks does not show an advantage over simpler methods.

### How to choose

The choice can be made by a few questions about the task. The table summarises the preceding sections. It is our summary and describes tendencies, and a test on the actual problem takes precedence.

| Situation                                               | First candidate                                                                                                                                 | Reason                                                                           |
|:--------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|
| One case, or a few                                      | a solver, or a physics-informed network if measurements have to be fitted and the shape or a boundary condition is not known (see Lecture 6 §6) | there is no family over which training could be shared                           |
| Many cases, a few smooth parameters, equation available | reduced basis method or polynomial fit                                                                                                          | few patterns, few solved cases, coefficients that can be checked by the equation |
| Many cases, input and output on a regular grid          | Fourier neural operator                                                                                                                         | modes and fast transforms apply directly                                         |
| Readings at fixed sensors, output at arbitrary points   | DeepONet                                                                                                                                        | free choice of output points                                                     |
| Varying shapes or meshes                                | an operator of §7                                                                                                                               | the shape is an input                                                            |
| Inputs often outside the training range                 | a solver, or an operator with a check and the solver as a fallback                                                                              | errors outside are not indicated (§5)                                            |

Two further questions apply to every row. How many cases will be computed in total, and does this number justify the training (see Lecture 6)? And which error is acceptable for the decision that depends on the result, in the quantity used for it?

**To remember.** Decide in this order: whether a family of cases exists, how smooth its inputs are, which form the data have, and whether inputs outside the range are to be expected. The design of the network comes last.

## 9. Summary

**In short.** A neural operator learns the map from an input function to a solution, for a stated family of inputs. The Fourier layer weights modes on a regular grid, and DeepONet combines functions with coefficients read from fixed sensors. Cut modes, coarse grids, and moved sensors each cause errors that can be estimated or tested. Outside the training range the output is not constrained. For smooth problems with few parameters, a reduced model may require less effort.

- **The object that is learned.** An operator represents a map and not one solution. Its error is an average over the distribution of the training inputs, which has to be stated with it.
- **Modes.** A Fourier layer is exact for linear pulsating flow at one heart rate if enough harmonics are kept. The loss from cut modes has to be estimated for the quantity of interest. In the artery it was more than twice as large for the wall shear stress as for the flow.
- **Grids.** An operator can be evaluated on a new grid without being correct there. Nonlinear functions create rapid modes that a coarse grid misreads. A second grid reveals this.
- **Sensors.** DeepONet gives the output at any point but requires its input at fixed sensors, which belong to the trained model.
- **Range.** Formulas that agree inside the training range can differ widely outside. The test error does not show this, and a new combination of familiar properties can suffice to leave the range. An operator therefore needs a check of its inputs.
- **Equation.** Together with the condition at the wall, the equation loss can replace part of the solved cases and correct a single case. It favours agreement with the equation and does not test agreement with the real vessel.
- **Shapes.** A test on shapes from another source is more informative than one on further synthetic shapes.
- **Alternatives.** A reduced model or a polynomial fit belongs in every comparison, in particular for smooth inputs with few parameters.

## 10. Open questions

- **How can the training range of an operator be described?** Ranges of single parameters are easy to state, but §5 gave reasons why combinations and the shape of a waveform can matter as well. We know of no accepted form in which such a range is reported.
- **Is there an error estimate for one case?** A numerical solver allows an estimate by refining the mesh. For an operator, the residual indicates a problem, but converting it into an error in the wall shear stress requires a constant that is rarely known for real vessels (see Lecture 1 §5).
- **How many shapes are enough?** The cardiac study of §7 used 35,000 synthetic shapes and still had larger errors on real ones. Whether more real shapes, a better shape model, or a different design would help most has not been tested there.
- **Do the comparisons with reduced models hold for blood flow?** The two comparisons of §8 used simple problems on a line or a square. Moving walls and branching vessels of varying shape are harder for both kinds of method.

## 11. Check yourself

**One question.** An operator was trained on heart rates from 60 to 90 beats per minute, and its mean error on held-out cases is 1%. What does this say about a patient with 130 beats per minute?

Answer

Very little. The held-out cases have the same range of heart rates as the training cases, and nothing in the training determined the output at 130. Compare each input with the training range before using the result.

**Explain**

1.  An operator for flow in the carotid has a mean error of 1% on 1,000 held-out cases. Why does this say little about a patient with a heart rate of 130 beats per minute, if the training cases ranged from 60 to 90?
2.  Why can a Fourier neural operator be evaluated on a grid that it has never seen, and why can the result still be wrong?
3.  What are the two networks of a DeepONet, what does each receive, and what does each compute? Explain why the output may be requested at any point, whereas the input has to be read at fixed positions.

**Estimate**

4.  In a sharper waveform the amplitudes of harmonics 4 and 6 are twice as large as in the running example, and the other values are unchanged. A Fourier layer keeps harmonics up to 3. How large is the relative error of the flow? Use the table of the background section.
5.  The input of a network contains harmonics up to 8, a layer squares its values, and the next layer keeps harmonics up to 8. How many grid points in one beat keep the false harmonics out of the kept band? How many equally spaced sensors would a DeepONet need for this input?
6.  At the depth Research: for large Womersley numbers the weight of the flow approaches 8 ÷ Wo² and that of the wall shear stress 2 ÷ Wo. Harmonic 4 of the artery has a Womersley number of 12.1. Estimate both weights. The exact ones are 0.049 and 0.16. For which of the two is the estimate better?

**Diagnose**

7.  Two trained operators both miss the notch in a flow waveform. The output of the first is the same on 64 and on 128 points. The output of the second changes between the two grids, also in the slow harmonics. What is the probable fault in each case, and what do you change?
8.  An operator with an equation loss is applied to a patient’s artery. The residual is very small, but the predicted flow is 20% above the flow measured by ultrasound. Name possible explanations, and state what the small residual excludes.
9.  An operator was trained on waveforms with harmonics up to 6 and heart rates from 60 to 90 beats per minute. It now receives a waveform with 72 beats per minute and the usual mean and peak, but with a very sharp notch. The predicted flow is smooth and looks plausible. Is this input familiar to the operator? How do you find out, and what do you do with the result?

**Decide**

10. A team wants to compute the wall shear stress in straight vessels for all combinations of radius, mean flow, and heart rate within narrow ranges. The equation is known, and 50 solved cases are available. Which method do you try first?
11. A hospital needs the flow in one complex vessel of one patient, once. A colleague proposes a neural operator trained on 10,000 synthetic vessels. What do you recommend?

Answers

1.  The mean error is an average over the training distribution, and the held-out cases come from the same one. Nothing in the training constrains the output at 130 beats per minute, and formulas that agree between 60 and 90 can differ widely there (§5).
2.  The weights belong to modes and not to grid points, so any regular grid can be used. The nonlinear functions, however, create rapid modes, which a coarse grid represents as slow ones, and the following layers process these as genuine (§3).
3.  The branch network receives the readings of the input function at the sensors and computes the coefficients. The trunk network receives the coordinates of the requested output point and computes the values of the common functions there. The output is the sum of the products. The trunk takes the position itself as its input, so any position is possible. The branch receives only the values and not the positions, so each entry of its list has a fixed meaning (§4).
4.  The lost harmonics are 4 and 6, now with 1.12 and 0.38 mL/s. Their root mean square is √((1.12² + 0.38²) ÷ 2) ≈ 0.84 mL/s. The entire flow is √(6² + (4.0² + 2.1² + 1.1² + 1.12² + 0.38²) ÷ 2) ≈ 6.9 mL/s. The error is about 12%, twice that of the original waveform (§2).
5.  The square contains harmonics up to 16. On N points harmonic 16 is read as N − 16, which has to exceed 8, so more than 24 points are needed. The DeepONet needs 2 × 8 + 1 = 17 sensors (§3, §4).
6.  8 ÷ 12.1² ≈ 0.055 and 2 ÷ 12.1 ≈ 0.165. The first is about 12% too large and the second about 3%, so the estimate is better for the wall shear stress (§2, Research part).
7.  The first operator probably lacks the high modes, because its output does not depend on the grid: keep more modes, and check that the training cases contain the notch. The second probably suffers from aliasing, provided that both grids received the same input: refine the grid, or use a design that limits new modes (§3).
8.  The artery may differ from the assumptions of the equation, for example by a moving wall, a wrong radius, or another viscosity. The operator may violate the condition at the wall, because a constant offset of the velocity raises the flow and leaves no residual. The input waveform may be wrong, or the ultrasound measurement may have an error of its own. The small residual only excludes that the output clearly violates the stated equation for the stated input at the points tested (§6, and see Lecture 1 §5).
9.  Probably not, although its heart rate, mean, and peak lie inside the range. A sharp notch contains fast harmonics that the training waveforms lacked. Compute the harmonics of the input and compare each amplitude with those of the training waveforms. The appearance of the output is no evidence. If the velocity field is available, its residual and its values at the wall can be checked as well. Do not use the result before the case has been computed by a solver, and add such waveforms to the training cases if they are to be expected (§5).
10. A reduced basis method or a polynomial fit. Three smooth parameters, a known equation, and few solved cases favour it (§8). For a straight, rigid vessel the exact solution of the background section is even simpler. To use it alone is an equally good answer, and in any case it should serve as the reference.
11. A solver for this one case. The training would not pay off for a single evaluation, and a complex vessel may lie outside the synthetic training shapes (§5, §7). If an operator had already been trained and tested on vessels of this kind, using it would be defensible too, because its training would no longer count. If the same task is expected for many patients, the question has to be asked again (see Lecture 6).

## 12. Limits of the evidence

**In short.** Nearly all errors in this lecture were measured by the authors on their own method and against a numerical solver. No study cited here compares the predictions of an operator with outcomes in patients. The examples on the artery are our own calculations with exact weights, and no network was trained for them.

Three limitations are most relevant to the conclusions.

- **The reference is a simulation.** In the studies of arteries and hearts, the operator was compared with the solver that produced its training data. An error of 1% then means that the solver is reproduced within 1%. The error of the solver itself, for example from an assumed stiffness, is added to it.
- **Few studies test inputs outside the training range.** The results of §5 rest on one operator, described in a preprint, with 32 such cases, all simulated. Our calculation with four formulas illustrates the cause but is no evidence on trained operators. The size of the effect elsewhere may be smaller or larger.
- **The comparisons with reduced models concern simple problems.** Two studies on such problems do not settle the question for blood flow.

The running example is deliberately simple. It is linear, straight, and rigid, so that every error has one known cause. Trained networks combine several causes, add the errors of the optimisation, and can partly compensate for others. The percentages calculated for cut modes, coarse grids, and sensors should therefore be used to judge the direction and the approximate size of an effect, and not to predict the error of a particular network. Those of the four fitted formulas do not even indicate the size of the error of an operator (§5).

**To remember.** Read each error with three additions: who measured it, against which reference, and on which family of inputs.

Table of evidence

The table lists the main results of the lecture. In most cases the authors tested their own method. Several of the studies, among them Bartolucci et al., Lu et al. 2021, Naghavi et al., and Westermann et al., also tested methods that others had proposed.

| Result                                                  | Source                           | Kind of evidence                             | Cases                                                                                                                    | Reference                                 |
|:--------------------------------------------------------|:---------------------------------|:---------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|:------------------------------------------|
| Loss from cut modes, aliasing, sensors, fitted formulas | this lecture                     | calculation, made-up artery                  | one waveform                                                                                                             | exact solution, derived by Painter et al. |
| Fourier neural operator                                 | Li et al. 2020                   | simulation                                   | 1,000 to 10,000 for training, 200 for testing                                                                            | numerical solver                          |
| Change of output with the grid                          | Bartolucci et al. 2023           | simulation                                   | one-dimensional functions                                                                                                | same network on another grid              |
| DeepONet and number of sensors                          | Lu et al. 2019                   | simulation                                   | pendulum and other small problems                                                                                        | numerical solver                          |
| DeepONet against FNO                                    | Lu et al. 2021                   | simulation                                   | 16 problems                                                                                                              | numerical solver                          |
| Operator for arterial networks                          | Zhao et al. 2026, preprint       | simulation, virtual subjects                 | 1,783, of which a tenth for testing, and 32 outside the range                                                            | one-dimensional solver                    |
| Detection of unfamiliar inputs                          | Elhadidy et al. 2026b, preprint  | simulation, idealised aneurysms              | 230 simulations                                                                                                          | numerical solver                          |
| Physics-informed operator                               | Li et al. 2021                   | simulation                                   | three standard problems with 800 to 1,000 cases for training and 200 to 500 for testing, and further tests with 5 to 300 | numerical solver                          |
| Activation of real and synthetic ventricles             | Naghavi et al.                   | simulation on synthetic and real shapes      | 8,750 synthetic, 275 real                                                                                                | finite elements, no measured activation   |
| Operator used for two patients                          | Ryan et al. 2026                 | simulation, with a demonstration on patients | 2 patients                                                                                                               | authors call it a proof of concept        |
| Network against reduced basis method                    | Bhattacharya et al. 2020         | simulation                                   | 1,024 for training, 5,000 for testing                                                                                    | numerical solver                          |
| Neural operators against polynomial methods             | Westermann et al. 2026, preprint | simulation                                   | two problems on a square, 250 test cases [Westermann et al. 2026, Section 6.1 Setting, ‘L μ 2 L^2mu -error’]             | numerical solver                          |

**To remember.** None of these sources shows a benefit for patients. Nearly all show how well a method reproduces a simulation, and the comparison with measurements by Ryan et al. covers two patients.

## Further reading

- Kovachki et al., *Neural Operator: Learning Maps Between Function Spaces* (2021): the definitions behind §1, and the common form of several designs (Kovachki et al. 2021).
- Li et al., *Fourier Neural Operator for Parametric Partial Differential Equations* (2020): short, and the source of the Fourier layer (Li et al. 2020).
- Lu et al., *DeepONet* (2019), §4: experiments on the number of sensors (Lu et al. 2019).
- Lu et al., *A comprehensive and fair comparison of two neural operators* (2021): 16 problems, with extensions for complex shapes (Lu et al. 2021a).
- Li et al., *Physics-Informed Neural Operator for Learning Partial Differential Equations* (2021): data, equation, and the correction of single cases (Li et al. 2021).
- Zhao et al. (2026): an operator for bifurcations that is combined into arterial trees (Zhao et al. 2026).
- Westermann et al. (2026): neural operators beside polynomial methods, with attention to data and effort (Westermann et al. 2026).

## References

- Bartolucci et al. 2023. Representation Equivalent Neural Operators: a Framework for Alias-free Operator Learning. https://arxiv.org/abs/2305.19913
- Bhattacharya et al. 2020. Model Reduction and Neural Networks for Parametric PDEs. https://arxiv.org/abs/2005.03180
- Elhadidy et al. 2026b. SLE-FNO: Single-Layer Extensions for Task-Agnostic Continual Learning in Fourier Neural Operators. https://arxiv.org/abs/2603.20410
- Hu et al. 2025. Transolver is a Linear Transformer: Revisiting Physics-Attention through the Lens of Linear Attention. https://arxiv.org/abs/2511.06294
- Huang et al. 2021. Meta-Auto-Decoder for Solving Parametric Partial Differential Equations. https://arxiv.org/abs/2111.08823
- Kovachki et al. 2021. Neural Operator: Learning Maps Between Function Spaces. https://arxiv.org/abs/2108.08481
- Li et al. 2020. Fourier Neural Operator for Parametric Partial Differential Equations. https://arxiv.org/abs/2010.08895
- Li et al. 2021. Physics-Informed Neural Operator for Learning Partial Differential Equations. https://arxiv.org/abs/2111.03794
- Li et al. 2023. Geometry-Informed Neural Operator for Large-Scale 3D PDEs. https://arxiv.org/abs/2309.00583
- Lu et al. 2019. DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators. https://arxiv.org/abs/1910.03193
- Lu et al. 2021a. A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data. https://arxiv.org/abs/2111.05512
- Naghavi et al. 2026. Rapid prediction of cardiac activation in the left ventricle with geometric deep learning: a step towards cardiac resynchronization therapy planning. https://pmc.ncbi.nlm.nih.gov/articles/PMC12992576/
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Qin et al. 2022. META-PDE:. https://lips.cs.princeton.edu/pdfs/qin2022meta.pdf
- Raonić et al. 2023. Convolutional Neural Operators for robust and accurate learning of PDEs. https://arxiv.org/abs/2302.01178
- Ryan et al. 2026. Physics-Informed Neural Operators for Parameter Inference in Multi-vessel Cardiovascular Networks. https://doi.org/10.1007/s10439-026-04219-1
- Toloubidokhti et al. 2025. Meta-Learning Physics-Informed Neural Networks for Personalized Cardiac Modeling. https://papers.miccai.org/miccai-2025/paper/3583_paper.pdf
- Westermann et al. 2026. Performance of Neural and Polynomial Operator Surrogates. https://arxiv.org/abs/2604.00689
- Wu et al. 2024. Transolver: A Fast Transformer Solver for PDEs on General Geometries. https://ise.thss.tsinghua.edu.cn/~mlong/doc/Transolver-icml24.pdf
- Yin et al. 2024. DIMON: Learning Solution Operators of Partial Differential Equations on a Diffeomorphic Family of Domains. https://arxiv.org/abs/2402.07250
- Zhao et al. 2026. A Bifurcation-Based Domain Decomposition Method with Neural Operators for Blood Flow Simulation. https://arxiv.org/abs/2610.02238
