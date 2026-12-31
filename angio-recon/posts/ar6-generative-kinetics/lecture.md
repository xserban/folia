# Learned priors for reconstruction

Source: https://xserban.github.io/folia/angio-recon/posts/ar6-generative-kinetics/ · Version 0.14 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Bhadra et al. 2021, III-A Hallucination map in the generalized measurement space], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what a generative model that was trained on coronary trees can add to two angiograms, why all of its results can fit the images and still be wrong, and when a further view is needed in its place. This lecture builds on Lectures 1 to 5.*

## Introduction

A network that was trained on coronary trees returns one tree for two angiograms (see Lecture 4). Where the images do not decide, this tree is a compromise between the cases of the training set, and nothing in the output indicates that a compromise was made. A *generative model* uses the same training cases in another way. It learns how frequent the different shapes are, and it can then draw many different trees, each of which looks like a coronary tree. Combined with the measured views, it returns many trees that all agree with the images of the patient.

This is an attractive property. A method that can return several answers can also reveal that it is undecided. It is also a risk, since every one of the trees looks like anatomy and fits the images, whether or not it is the right one. The knowledge that selects these trees is called a *learned prior*, because it was acquired before the patient was examined. This lecture examines what a learned prior adds to two views of a coronary artery, which of its errors can be found, and when a further view is needed in its place.

**Running example.** The series follows one invented narrowing in the left anterior descending artery on the front of the heart (see Lecture 1). Its lumen, the open channel, is 3.0 mm wide and narrows to 1.2 mm over a length of 10 mm. Two views in directions 62 degrees apart show it. A narrowest diameter that is measured 0.15 mm too wide is enough to move the calculated pressure ratio across the usual threshold for treatment. In this lecture we ask what a method draws at this place if the images show it poorly and most of the training trees have no narrowing there.

**Outline.** The background explains what it means to learn a distribution of trees and to draw samples from it. §1 contains the main calculation, a case with two pixels and one ray in which all samples fit the measurement and most are wrong. §2 separates the errors that the views can reveal from those that they cannot. §3 explains diffusion models and how the views enter them, and §4 why such a method does not have to begin from noise. §5 reports the results on simulated coronary trees, with two views and with more. §6 examines whether the disagreement between samples marks the doubtful places, and §7 what happens to a narrowing that is rare in the training set. §8 turns these results into a decision between a prior and a third view.

**To remember.** For each part of a reconstruction from a learned prior, ask whether the views determined it or the training cases did. The appearance of the result does not tell you.

## Background: distributions, samples, and averages

**In short.** A generative model learns a distribution, that is, how frequent each kind of tree is in its training set. A sample is one tree drawn from it. The trees that remain possible after the images have been taken into account form a narrower distribution, the posterior. The average of its samples need not be a possible tree.

Readers who work with generative models can skip this section, apart from its last part.

### Prior and posterior

A *distribution* assigns a probability to every possible volume. The distribution of coronary trees before any image has been taken is the *prior*. In practice it is learned from a training set, so it states what was frequent there. The images of a patient change these probabilities. Trees that do not match the images become improbable, and the others share the probability among themselves. The result is the *posterior*, the distribution of the trees that remain possible.

Bayes’ rule states how the two are connected. The posterior probability of a tree is proportional to the product of two numbers: its frequency in the prior, and the probability of the measured images if this tree were the true one. If two trees explain the images equally well, the second number is the same for both. Their ratio in the posterior is then the same as in the prior, and the images have contributed nothing to the choice between them.

**To remember.** Images change the ratio of two possible trees only if the trees would produce different images. Otherwise the prior alone decides between them.

### Samples and averages

A generative model does not return the probabilities. It returns *samples*, trees drawn at random so that frequent ones appear often and rare ones seldom. Ten samples of the posterior are ten trees that match the images, and their differences show what the images leave open.

A network trained with a squared error gives something else. Its output is the average over all possible trees (see Lecture 4 §7). If a hidden place is 1.2 mm wide in half of the cases and 3.0 mm wide in the other half, the average is 2.1 mm, a width that no case has. A sample is either 1.2 or 3.0 mm wide. Each sample is a possible shape, and only the comparison of several shows that both widths are possible.

Drawing samples therefore solves one problem of Lecture 4 and not the other. It avoids the compromise and can show the doubt. It does not add any information about the patient.

**To remember.** Look at several samples and not at one. A single sample is as sharp and as plausible where the images decide as it is where they do not.

## 1. Two pixels and one ray

**In short.** In a case with two pixels and one ray, two types of anatomy fit the measurement equally well. One of them makes up 70% of the training set, and the patient has the other. All 400 samples fit the ray exactly, and 69% of them show the wrong type. The share follows the frequency in the training set and not the patient. A further view that separates the types corrects it. If the types fit the ray unequally well, the share should change as well, but only a method that weighs the fit achieves this. The simple method used here does not.

The effect of a prior can be followed completely in a very small case. We use a perfect prior, which knows the frequencies of its training set exactly, and a measurement without noise. The errors that remain are then not caused by a poor network or by a poor image.

### Samples that all fit

One ray passes through two vessels, one in front and one behind. Each vessel is represented by one pixel, whose value is the amount of contrast agent on the ray. The detector measures only the sum of the two values, and this sum is 1. It does not show which vessel contributes more, because the order along a ray is lost (see Lecture 1 §2).

The training set contains two types of anatomy. In the *front type* the wide vessel lies in front, and the pair of values is (0.8, 0.2). In the *back type* it lies behind, with the values (0.2, 0.8). Within each type both values vary a little, with a standard deviation of 0.08. The front type makes up 70% of the training set and the back type 30%. The patient belongs to the back type. The values, the frequencies, and the patient are chosen by us.

Both types have the sum 1, so both explain the measurement equally well. By the rule from the background, their ratio does not change. The posterior contains 70% of the front type and 30% of the back type, exactly as the training set did.

We drew 400 samples from this case with the method that §3 explains. All of them fit the ray exactly, and 69% belong to the front type (Figure 1). The small difference from 70% is due to chance. More than two thirds of the samples thus show the wrong anatomy for this patient, although the prior is perfect, the measurement is exact, and every sample fits it.

> **Calculation.** Deviation expected by chance: 400 samples, each of the front type with a probability of 0.7; √(0.7 × 0.3 ÷ 400) = 2.3 percentage points; 69% differs from 70% by less than this

**Figure 1.** All samples fit the measured ray, and most of them show the wrong anatomy. Each dot is one of 400 samples. Its position gives the values of the two pixels, and the line contains all pairs with the measured sum. The ring marks the patient. *Try:* change the frequency of the front type, and then add a second view, which measures the front pixel alone. *Simplified:* two pixels, a prior that is known exactly, and measurements without noise.

**To remember.** Do not count a perfect fit to the images as evidence for a sample. In this case the wrong samples fit as exactly as the right ones.

### Dependence on the assumptions

The 69% is a result of the assumptions, and three of them determine it.

**The frequency in the training set.** This is the assumption that sets the number. If the front type makes up 30, 50, or 90% of the training set, 28, 47, or 90% of our 400 samples show it. The small deviations are again due to chance. Neither more samples nor a better network would change this, because the samples repeat the frequencies correctly.

**The patient.** We chose a patient of the rarer type. For a patient of the front type the same 69% would be right. If the patients have the same frequencies as the training set, 42% of all samples are wrong on average, against 50% if the type were chosen by tossing a coin. The prior is therefore a little better than chance for the group and misleading for the patients of the rarer type, and the measurement does not show who they are.

> **Calculation.** Wrong samples in an average over many patients: Patients of the front type: 70%, and 30% of their samples are wrong: 0.7 × 0.3 = 21%; Patients of the back type: 30%, and 70% of their samples are wrong: 0.3 × 0.7 = 21%; Sum: 42%. Two types drawn with equal chances would be wrong in 50%

**An equal fit of both types.** This assumption can turn the message. Suppose that the front type had the values (0.9, 0.3) and therefore the sum 1.2. The measured sum of 1 would then speak against it, and by Bayes’ rule its share in the posterior would fall from 70 to 33%. This number depends on the variation within each type, which we chose. If the values varied half as much, the share would fall to 0.4%, and if they varied twice as much, only to 61%. The larger the difference compared with the variation, the more the measurement decides and the less the frequency matters.

> **Calculation.** Share of the front type if its sum is 1.2 instead of 1: Spread of the sum of two pixels: √2 × 0.08 = 0.113; The sum 1 lies 0.2 away from the front type: exp(−0.2² ÷ (2 × 0.113²)) = 0.21, against 1 for the back type; Frequency times fit: 0.7 × 0.21 = 0.147 for the front type, 0.3 × 1 = 0.300 for the back type; Share of the front type: 0.147 ÷ (0.147 + 0.300) = 33%; With a spread within each type of 0.04 the share would be 0.4%, and with 0.16 it would be 61%

The samples follow this rule only if the method weighs how well each type fits. The simple method with which we drew the 400 samples does not. In this second case it still returned the front type in 70% of the samples, because it makes every sample fit and does not record how much it had to change it (see the Research part of §3).

A second view removes the problem if it separates the two types. If it measures the front pixel alone, only the back type fits, and all samples agree with the patient. A second ray that measured the same sum again would change nothing. What counts is whether the new view distinguishes the types, and not the number of measurements.

Two views of a real tree lie between these cases. In a slice of 128 by 128 pixels about which nothing is known, two exact views leave 98% of the independent patterns open (see Lecture 1 §6). A tree is far more restricted than such a slice, so this number does not say how much a prior has to supply. It shows that the unmeasured part is large.

**To remember.** Compare the images that the possible trees would produce. If the images would be the same, the samples can only show the frequencies of the training set. If they differ clearly, compared with the noise and with the variation within each type, the images can decide, provided that the method weighs how well each tree fits.

## 2. Seen and unseen errors

**In short.** Every error of a reconstruction can be split into two parts. One part changes the images and can be found by projecting the result into the views. The other part changes nothing in them, and no test against these views can reveal it. A correction that enforces agreement with the images removes the first part only.

The case with two pixels contained only one kind of error, since all samples fitted the ray. Reconstructions of real data usually disagree with the images as well, and the two kinds have to be distinguished before a result can be judged.

### Two parts of one error

Take the same patient, with the values (0.2, 0.8), and a sample with the values (0.9, 0.3). Its sum is 1.2, although the ray measured 1. Both pixels are wrong, by 0.7 and by −0.5.

The *seen part* of this error is the smallest change of both pixels that explains the wrong sum, 0.1 for each pixel. The *unseen part* is the rest, 0.6 for the front pixel and −0.6 for the back pixel. It adds up to zero, and the ray does not react to it. In the language of Lecture 1, it lies in the null space of the measurement.

> **Calculation.** The two parts of an error: Error of the sample: (0.9 − 0.2, 0.3 − 0.8) = (0.7, −0.5); Seen part, half of the wrong sum for each pixel: (0.7 − 0.5) ÷ 2 = 0.1, so (0.1, 0.1); Unseen part, the rest: (0.7 − 0.1, −0.5 − 0.1) = (0.6, −0.6), with the sum 0

If 0.1 is subtracted from each pixel, the sample becomes (0.8, 0.2). Its sum is now right, and its misfit is zero. The unseen part has not changed at all, and the sample still shows the wrong type.

The same split exists for any number of views. The seen part can be calculated without knowing the patient’s anatomy, by comparing the result with the images [Bhadra et al. 2021, III-A Hallucination map in the generalized measurement space]. For the unseen part, the true object must be known [Bhadra et al. 2021, III-B Hallucination map in the generalized null space]. Papers often call the false structures of the unseen part *hallucinations*. This split assumes that the geometry and the images themselves are right. A wrong angle or a movement between the views also causes a disagreement, even for the right shape (see Lecture 2 §3).

The authors of the two definitions demonstrated them on simulated magnetic resonance images of single slices [Bhadra et al. 2021, IV-A Stylized imaging system], but the argument requires only a linear measurement. In the papers read for this lecture, nobody has calculated the two parts for a coronary reconstruction.

**To remember.** Project a reconstruction into its views and look at the difference. If it is large, the shape, the outlines, or the assumed geometry is wrong (see Lecture 2 §3). If it is small, only the seen part has been tested.

### Unseen errors at a narrowing

For the narrowing of the example, two kinds of unseen error are possible. The first concerns the shape of the cross-section. If both views show a width of 1.2 mm, an oval lumen with a smaller area fits as well as a round one (see Lecture 1 §6). The second concerns a place that no view shows without overlap. If another vessel covers the narrowing in both views, and only the outlines of the vessels are used, a healthy vessel of 3.0 mm and a narrowed one of 1.2 mm can give the same outlines. The prior then decides whether the reconstruction contains a narrowing.

The second kind is the more dangerous one for a diagnosis, because the error is large and the result looks healthy. It is also the easier one to anticipate. Overlap can be seen in the images before any reconstruction begins, and the brightness inside the outlines may still contain a trace of the narrowing if the method uses it (see Lecture 1 §4).

A test against the views used is not the only possible one. A view that was withheld from the method can reveal a part of the unseen error, namely the part that this view sees (see Lecture 4 §3).

**To remember.** Before the reconstruction, mark the places that no view shows without overlap. An error there can pass every comparison with the images that were used.

#### Definitions for a linear measurement (research level)

Let $A$ be the projector, $x$ the true volume, $y = Ax$ the images without noise, and $x_{\mathrm{rec}}$ the reconstruction. The pseudoinverse $A^{+}$ returns the smallest volume that fits the images, and $A^{+}A$ keeps the part of a volume that the views see. The error then splits into

$$
\begin{aligned} x_{\mathrm{rec}} - x = {} & \underbrace{A^{+}(Ax_{\mathrm{rec}} - y)}_{\text{seen}} \\ & {} + \underbrace{(I - A^{+}A)(x_{\mathrm{rec}} - x)}_{\text{unseen}}. \end{aligned}
$$

The first term contains only $x_{\mathrm{rec}}$ and the images. The second contains $x$, and $A$ maps it to zero. For one ray through two pixels, $A = (1, 1)$ and $A^{+} = (0.5, 0.5)^{\mathsf T}$, which gives the numbers above.

With noise, patterns that are only weakly determined belong in practice to the unseen part, because their inversion multiplies the noise (see Lecture 1 §6). The definitions of Bhadra et al. therefore allow directions with small singular values to be left out [Bhadra et al. 2021, II-B Generalized measurement and null components] of the seen part, with a tolerance that has to be chosen. In their test, a network was applied to images unlike those of its training. False structures of the unseen kind appeared [Bhadra et al. 2021, V-A Differences between error and hallucination maps], and the authors attribute them to the change of the images.

**To remember.** State the tolerance when you report the unseen part. It decides which weakly measured patterns count as seen.

## 3. Diffusion with measured views

**In short.** A diffusion model is a network that was trained to remove noise from examples. Starting from noise and removing it in many small steps, it produces new examples. To reconstruct a patient, the guess of the network is corrected in every step so that it agrees better with the measured views. The network is trained without any X-ray image, so the same prior can serve different numbers and directions of views.

The samples of §1 came from a perfect prior. For coronary trees the distribution is not known, and a method has to learn it from a training set. Several kinds of generative model can do this. The coronary study of this lecture uses a diffusion model, so we explain this kind.

### Learning to remove noise

Take a clean example $x_0$, for instance a volume with a coronary tree, and add random noise to it. This is done in many levels, from almost none to so much that the tree has disappeared. At level $t$ the noisy volume is

$$
x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1-\bar\alpha_t}\;\epsilon .
$$

Here $\epsilon$ is noise with a standard deviation of 1 in each voxel. The number $\bar\alpha_t$ falls from 1 to nearly 0 as $t$ grows, so the first factor weakens the example and the second strengthens the noise.

A network receives the noisy volume and the level, and is trained with a squared error to predict the noise that was added. If the predicted noise is subtracted, a guess of the clean volume remains. To make good guesses, the network has to know what the training examples look like. Only the clean examples are needed, and no X-ray images (Ho et al. 2020).

With a single subtraction the result would be poor. From pure noise, the best guess under a squared error is the average of all examples, for the same reason as in Lecture 4. In the case with two pixels it is (0.62, 0.38), which belongs to neither type. The method therefore removes only a part of the noise. It mixes the guess with the present state, adds a little fresh noise, and asks the network again at the next lower level. The random parts soon move the state closer to one type, the following guesses move further in this direction, and at the end one clean example remains. If the network has learned well, different random numbers lead to the types in the proportions of the training set.

> **Calculation.** Guess from pure noise: Front pixel: 0.7 × 0.8 + 0.3 × 0.2 = 0.62; Back pixel: 0.7 × 0.2 + 0.3 × 0.8 = 0.38

**To remember.** A diffusion model learns by removing noise from examples, and it returns examples in the frequencies of its training set. Ask what this set contained before you ask how the network was built.

### One step with a measured ray

Without further measures, such a model produces some coronary tree and not the tree of the patient. The views have to enter. In the methods considered here this happens in every step, between the guess and the return to the next noise level. One step has three parts.

1.  **Guess.** The network looks at the noisy state and proposes a clean volume.
2.  **Correct.** The proposal is projected into the views and compared with the measured images. It is then changed so that the disagreement becomes smaller, as in one iteration of Lecture 2.
3.  **Return.** The corrected proposal is mixed with the present state, and a smaller amount of fresh noise is added.

One step near the end can be calculated by hand for the two pixels. Suppose that the state is (0.90, 0.25) and still contains noise with a standard deviation of 0.10.

- **Guess.** The best guess lies between the middle of the front type, (0.80, 0.20), and the state. How far it moves towards the state follows from two spreads: the variation of 0.08 within the type and the noise of 0.10. Here it covers a fraction of 0.39 of the way. At this noise level the clean pair is also weakened by the factor 0.995, so the distance is measured from 0.995 times the middle to the state, and 0.39 of it is added to the middle. This gives (0.841, 0.220). With more noise it would stay closer to the middle.
- **Correct.** The sum of the guess is 1.06, but the ray measured 1. The correction distributes the excess equally and gives (0.810, 0.190).
- **Return.** The next state should contain noise with a standard deviation of 0.05. The variance of the noise thus falls from 0.0100 to 0.0025, by three quarters. The corrected guess accordingly receives a weight of 0.75 and the old state one of 0.25, by the rule of the original diffusion model (Ho et al. 2020). The result is (0.833, 0.205), to which fresh noise with a standard deviation of 0.04 is added. [Calculation: One step with a measured ray: State (0.90, 0.25). Its noise has a spread of 0.10, a variance of 0.10² = 0.01. The clean pair in it is multiplied by √(1 − 0.01) = 0.995; Factor of the guess, for a spread of 0.08 within the type: 0.995 × 0.08² ÷ (0.99 × 0.08² + 0.01) = 0.39. The larger the noise, the smaller it is; Guess, from the middle (0.80, 0.20) of the front type: 0.80 + 0.39 × (0.90 − 0.995 × 0.80) = 0.841, and 0.20 + 0.39 × (0.25 − 0.995 × 0.20) = 0.220. The back type is too far away to count; Correction: the sum is 1.06, so each pixel is lowered by 0.03: (0.810, 0.190); Next noise: spread 0.05, variance 0.0025. One step removes the fraction b = 1 − 0.99 ÷ 0.9975 = 0.0075 of the signal power; Weight of the corrected guess: √0.9975 × 0.0075 ÷ 0.01 = 0.75. Weight of the old state: √(1 − 0.0075) × 0.0025 ÷ 0.01 = 0.25; Next state: 0.75 × 0.810 + 0.25 × 0.90 = 0.833, and 0.75 × 0.190 + 0.25 × 0.25 = 0.205; Fresh noise: spread √(0.0075 × 0.0025 ÷ 0.01) = 0.04]

The next step begins there. In the last step nothing is added after the correction, so the sample fits the ray exactly.

The calculation also shows what the correction does not do. It moved both pixels by the same amount and left their difference unchanged. The difference decides between the types, and it came from the guess and from the random numbers. The correction also keeps no record of how far it had to move the guess. This is why the samples of §1 ignored an unequal fit of the two types.

In this small case the correction makes the fit exact. For coronary images this would be a mistake, because the images contain noise and the outlines contain errors. The coronary method of §5 therefore takes only a limited step in the direction that reduces the disagreement, and doubtful pixels count less [Wang et al. 2026, III-E Projection Observation Model and Data Consistency].

**To remember.** Follow the guess through the correction. What the correction cannot change is decided by the training set and by chance.

### A prior for every geometry

The training of this model involved only volumes. The geometry of the views appears for the first time in the correction, when a patient is reconstructed. The two can therefore be exchanged separately. A paper on tomography and magnetic resonance states this advantage: the method assumes no fixed measurement process during the training [Song et al. 2021, Abstract]. The coronary study used one prior for two, four, and eight views without training it again [Wang et al. 2026, Abstract].

This is a practical difference from the networks of Lecture 4. They are trained on pairs of images and trees, so that a new arrangement of the views may require new pairs. A diffusion model can also be trained on pairs, however, and then it loses the advantage. DiffuX2CT learns the CT volume that belongs to two radiographs at right angles, for the spine, the pelvis, and the chest. Its training images were computed from the CT volumes [Liu et al. 2024b, Section 4.1 Datasets], and on real radiographs it was judged by eye only, since no true volume existed [Liu et al. 2024b, Section 4.6 Clinical Case Study].

A prior without images has its own limitation. It was trained on volumes from one source, with their resolution, their labelling, and their selection of patients. A change of the C-arm needs no new training, but a change of the population may.

**To remember.** Ask two separate questions about transfer: whether the views may differ from those of the training, and whether the patients may. A prior trained on volumes alone answers only the first with yes.

#### Approximations of practical samplers (research level)

A sampler that followed Bayes’ rule exactly would need the probability of the images given the *noisy* state. This has no simple form, since the images depend on the clean volume. A widely used method, diffusion posterior sampling, evaluates it at the guess of the clean volume [Chung et al. 2022a, Section 3.1 Approximation of the likelihood] instead and quantifies the error of this replacement by a bound. An older and widely used strategy avoids this probability altogether. One can disregard it, take a step with the prior alone, and then project the result so that it agrees with the measurement [Chung et al. 2022a, Section 2.2 Inverse problem solving with diffusion models], under the assumption of almost no noise. The authors add that such methods work well in practice for problems without noise, but provide no means to handle noise in the measurement [Chung et al. 2022a, Section 2.2 Inverse problem solving with diffusion models]. Our correction, which makes each guess fit the ray exactly, is close to this second kind, because it leaves the probability out as well. Whether the samples then have the frequencies of the true posterior is a separate question, and the case with two pixels allows a test.

Let the front type have the values (0.9, 0.3) again. Its sum of 1.2 does not agree with the ray, and by Bayes’ rule its share falls to 33% (§1). We ran the sampler with the exact correction on this case, 20 times with 400 samples. On average 70% of the samples still showed the front type, about as many as in the training set. The correction shifts each guess of the front type to about (0.8, 0.2), so that it fits, and the information that this type had to be changed in order to fit is lost.

The result belongs to this rule of correction, which enforces the fit completely. A method that weighs the types by their fit at every noise level would reach the 33%, and other approximations can lie elsewhere. The coronary method of §5 takes limited steps, and its proportions have not been tested. It nevertheless shows that a good fit at the end does not mean that the samples have the right proportions.

**To remember.** If a correction enforces the fit, record how far it had to move each sample. A type that fits only after a large correction is less probable than its share among the samples suggests.

## 4. A rough start

**In short.** The sampling does not have to begin from pure noise. It can begin from a rough volume that was computed from the outlines in the views, with a limited amount of noise added. With little noise the result stays close to this start. With much noise the prior can change more, including parts that were right. The best amount depended on the quality of the images and on the number of views.

A diffusion model begins from noise because it knows nothing about the example that it will produce. In a reconstruction something is known from the beginning: the views show roughly where the vessels are. It is therefore unnecessary to remove this information and to recover it during the sampling. This idea was proposed for reconstructions with diffusion models in general, with the argument that a start from pure noise is not needed [Chung et al. 2021, Abstract]. The coronary study applies it with a start that is made from the outlines (Wang et al. 2026).

### The volume from the outlines

In a first step, a two-dimensional network marks the vessels in each view. Unlike the prior, this second network was trained on X-ray images, namely on simulated projections with one visibility of the vessels [Wang et al. 2026, IV-B Implementation Details, ‘IV-B 3 Vessel Segmentation’]. Each marked outline is projected back through the volume, and only those voxels are kept that lie inside the outline in all views [Wang et al. 2026, III-C Fast Geometric Initialization with Visual Hull]. The result is called the visual hull. If all outlines are complete, the true vessels lie inside it, but it contains more. Two views turn a round lumen into a square, and wherever the rays of two different vessels meet, a false crossing remains (see Lecture 2 §4). If a vessel is missing in the outline of one view, it is missing in the hull as well.

In a cross-section with the healthy artery of 3.0 mm and a side branch of 1.5 mm, seen from two directions at right angles, the hull consists of four rectangles. Two contain the vessels, and two are false. On a grid with voxels of 0.75 mm, 16 of its 36 voxels belong to the false crossings. The size of the voxels, the position of the branch, and the right angle in place of the 62 degrees of the example are assumed.

> **Calculation.** Voxels in the four rectangles: Assumed voxel: 0.75 mm, so the vessels are 3.0 ÷ 0.75 = 4 and 1.5 ÷ 0.75 = 2 voxels wide; Around the true vessels: 4 × 4 + 2 × 2 = 20; False crossings: 4 × 2 + 2 × 4 = 16, or 16 of 36 voxels

### The amount of noise

The hull should be neither trusted completely nor ignored. The method therefore gives each voxel of the hull the value 0.30 and all others the value 0 [Wang et al. 2026, IV-B Implementation Details, ‘IV-B 4 Reconstruction Settings’], where 1 would mean that the voxel certainly belongs to a vessel. It then adds noise of a chosen level, the *start step*, and lets the diffusion model continue from there. The model has 200 levels [Wang et al. 2026, IV-B Implementation Details, ‘IV-B 1 Diffusion Prior Training’], and start steps from 10 to 30 [Wang et al. 2026, IV-D Effect of Measurement Quality on Diffusion Refinement] were tested.

How much of the hull survives can be calculated. At start step 10, the difference between the inside and the outside of the hull is 8 times the standard deviation of the noise. At start step 30 it is 2.7 times. At step 200, the last level of this model and close to a start from pure noise, it is 0.2 times, so that the outlines can no longer be recognised by eye. Figure 2 shows the cross-section at these levels.

> **Calculation.** Distance of the outlines from the noise: On the scale of the network, 0.30 becomes 2 × 0.30 − 1 = −0.4, and 0 becomes −1. The difference is 0.6; Start step 10: the signal is multiplied by 0.997, and the noise has a spread of 0.0741: 0.6 × 0.997 ÷ 0.0741 = 8.1; Start step 30: the signal is multiplied by 0.977, and the noise has a spread of 0.2133: 0.6 × 0.977 ÷ 0.2133 = 2.7; Start step 200: the signal is multiplied by 0.364, and the noise has a spread of 0.9316: 0.6 × 0.364 ÷ 0.9316 = 0.2

**Figure 2.** The more noise the start receives, the less of the outlines remains for the prior to follow. The first panel shows the hull of two vessels from two views, with the true vessels as circles and two false crossings without a circle. The other panels show the same section after noise has been added at start steps 10, 30, and 200. *Simplified:* one cross-section with assumed voxels of 0.75 mm, exact outlines, and one random draw of the noise. The network sees the whole volume and can also use the neighbouring sections.

The start step is thus a decision between two sources of information. With little noise the prior can change little, and mainly the correction moves the result away from the hull. What the views showed correctly is kept, but so are many false crossings and gaps. With more noise the prior can remove them, but it can also remove a vessel that was right. The authors point out that the start step is not a simple weight of the prior [Wang et al. 2026, V Discussion], because it also changes how many steps follow.

The best choice depended on the data. The authors compared the start steps on 50 trees that were not used for the final results [Wang et al. 2026, IV-C Evaluation Protocol]. With weakly visible vessels, the mean Dice score was highest at start step 25 for two views and 15 for eight [Wang et al. 2026, IV-D Effect of Measurement Quality on Diffusion Refinement]. With clearly visible vessels it was highest at 15 for two views and 10 for the others [Wang et al. 2026, IV-D Effect of Measurement Quality on Diffusion Refinement]. For weakly visible vessels, the differences between neighbouring values were modest [Wang et al. 2026, IV-D Effect of Measurement Quality on Diffusion Refinement]. For the final results they chose one step for each visibility, 20 for weakly and 10 for clearly visible vessels, and not the best one for each number of views. They conclude that no start step is best in all cases [Wang et al. 2026, IV-D Effect of Measurement Quality on Diffusion Refinement].

**To remember.** Ask how much noise a method adds to its first estimate, and on which data the amount was chosen. In the one coronary study, good outlines called for little noise, and poor outlines or few views for more. Another method or other images may need another choice.

Flow matching and fewer steps

Every step of a diffusion model requires one run of a large network, so methods with fewer steps are of practical interest. This box explains one of them, flow matching, and what is known about its use for reconstruction.

**Straight paths.** Flow matching connects noise and examples by straight lines. During the training, a random noise volume and a clean example are paired, and the network learns the direction from one to the other at each point of the line (Lipman et al. 2022). A new example is produced by following the learned directions from noise, without adding random numbers on the way. The straighter the paths are, the larger the steps can be.

**Reusing a direction.** One can also compute the direction once and use it for several steps. If nothing is done between these steps, this is the same as one large step: five steps of 1/50 in the same direction are one step of 1/10. A gain is possible only if something happens in between. A method for tomography, called EFMCT, corrects the image with the measured data after each step (Shi et al. 2026). The main table of the paper contains no plain method with the same number of network runs, so the gain from the reuse itself cannot be read from it.

**Results.** The method was tested on slices of computed tomography with simulated data from 40 and 20 views, for one test patient in each of two data sets [Shi et al. 2026, Section 3 Results]. For the first data set and 40 views, it needed 7 runs of the network and 0.83 seconds [Shi et al. 2026, Table 1], and the fastest diffusion method 50 runs and 3.83 seconds [Shi et al. 2026, Table 1]. Its images were almost as similar to the truth as those of the best method in this respect, a classical one. They fitted the measured data less well than those of the fastest diffusion method, with a mean misfit of 183 [Shi et al. 2026, Table 1] against 19 [Shi et al. 2026, Table 1]. The misfit varied strongly from slice to slice, with a standard deviation of 104. No vessels were tested, and two views were not.

> **Calculation.** Speed and fit of the fast method, 40 views, first data set: Time: 3.83 s ÷ 0.83 s = 4.6 times faster than the fastest diffusion method; PSNR: 31.94 − 31.52 = 0.42 dB below the best method; Mean misfit: 182.80 ÷ 19.09 = 9.6 times as large

**Exercise (question 4 of “Check yourself”).** The table of the paper states that the number of network runs falls by 75% [Shi et al. 2026, Table 1] for the numbers above, 7 runs against 50. Which reduction do you calculate? *Answer:* 1 − 7 ÷ 50 = 86%. The printed percentage does not agree with the two numbers beside it, so recalculate a percentage before you quote it.

**To remember.** Ask what a fast method gives up. If it takes fewer steps, compare its fit to the measured images with that of the slower methods, and not only the similarity to the truth.

## 5. Results on simulated coronary trees

**In short.** Among the papers read, one preprint tested a generative model as a prior for coronary trees in 3D. The images were simulated, and the trees did not move. With two views the Dice score was 0.33 for weakly and 0.38 for clearly visible vessels, and the correction by the views added little. With eight views the scores were about 0.65 and 0.76, and the correction added much more. Two views remained difficult with this prior as well.

The previous sections described how a prior and the views are combined. The remaining question is how much this combination achieves. We found one study of coronary trees among the papers read that tests it in three dimensions, that of Wang and co-authors (Wang et al. 2026). It is a preprint, and the authors tested their own method. We know of a second one, XRA-Diff, only through their description: a diffusion model that was trained on pairs of two projections and a volume [Wang et al. 2026, II-B Diffusion Priors for Medical Inverse Problems and Vascular Anatomy] and does not correct its result by projecting it into the views [Wang et al. 2026, II-B Diffusion Priors for Medical Inverse Problems and Vascular Anatomy].

### Two, four, and eight views

The trees come from CT scans of the ImageCAS collection. The prior was trained on their masks, that is, on volumes that state for each voxel whether it belongs to a vessel. The X-ray images were computed from 50 test trees in two, four, or eight directions, spread evenly over half a turn, so that two views are 90 degrees apart. The images contain the tissue around the vessels and noise. The visibility of the vessels was varied by the attenuation that the contrast agent adds [Wang et al. 2026, IV-D Effect of Measurement Quality on Diffusion Refinement], 0.004 or 0.008, for which the paper states no unit.

The table compares the complete method with the same method without the correction by the views. The second version still uses the views, because it begins from their hull. The scores belong to the voxelwise average of ten samples and not to a single sample. A voxel counts as vessel if this average exceeds 0.05 for weakly and 0.15 for clearly visible vessels [Wang et al. 2026, IV-D Effect of Measurement Quality on Diffusion Refinement], values that were chosen on the 50 other trees of §4. One of ten samples can thus suffice, if it marks the voxel with a value above 0.5 at the lower threshold. The result is not itself a sample, but the scores generally rose with the number of samples, with smaller and smaller gains beyond five [Wang et al. 2026, IV-F Reconstruction Sampling for Accuracy and Error Localization]. This is no contradiction to the Background: an average can overlap well with the true tree and still have a shape that no patient has.

The start step was 20 for weakly and 10 for clearly visible vessels. For two views the best values of §4 were 25 and 15, so the table may show the two-view case below its best. The Dice score measures the shared volume, and clDice the shared centreline (see Lecture 3).

| Views | Visibility | Dice without | Dice with | clDice without | clDice with |
|------:|:-----------|-------------:|----------:|---------------:|------------:|
|     2 | low        |        0.289 |     0.330 |          0.338 |       0.382 |
|     4 | low        |        0.278 |     0.578 |          0.331 |       0.696 |
|     8 | low        |        0.186 |     0.652 |          0.219 |       0.837 |
|     2 | high       |        0.367 |     0.379 |          0.517 |       0.534 |
|     4 | high       |        0.612 |     0.680 |          0.786 |       0.884 |
|     8 | high       |        0.624 |     0.757 |          0.769 |       0.933 |

The standard deviation of the Dice between the trees lies between 0.05 and 0.13. “Without” and “with” refer to the correction by the views.

**Two views.** The complete method reached a Dice of 0.330 ± 0.085 [Wang et al. 2026, Table in IV-E Comparison with Measurement-Driven Reconstruction Methods] for weakly visible vessels and 0.379 ± 0.069 [Wang et al. 2026, Table in IV-E Comparison with Measurement-Driven Reconstruction Methods] for clearly visible ones. Without the correction the values were 0.289 and 0.367. The correction thus added 0.04 in the first case and only 0.01 in the second. The clDice also rose little, from 0.338 to 0.382 and from 0.517 to 0.534. The spread between the trees is much larger than these gains. The paper gives no interval for the difference within the same patients, so we cannot say how certain the smaller gain is. The authors themselves write that the limited performance with two views [Wang et al. 2026, V Discussion] shows how difficult this case remains.

> **Calculation.** Gain in Dice from the correction: Two views: 0.330 − 0.289 = 0.041 at the lower contrast, 0.379 − 0.367 = 0.012 at the higher; Eight views: 0.652 − 0.186 = 0.466 and 0.757 − 0.624 = 0.133; Four views: 0.578 − 0.278 = 0.300 and 0.680 − 0.612 = 0.068

**Eight views.** Here the correction raised the Dice to 0.652 [Wang et al. 2026, Table in IV-E Comparison with Measurement-Driven Reconstruction Methods] and 0.757 [Wang et al. 2026, Table in IV-E Comparison with Measurement-Driven Reconstruction Methods], by 0.47 and 0.13. Without it, the score for weakly visible vessels even fell as views were added, from 0.289 to 0.186. The authors suspect the hull as the cause: each further imperfect outline can remove a part of a real vessel [Wang et al. 2026, IV-E Comparison with Measurement-Driven Reconstruction Methods], and the prior alone does not bring these parts back. They add that the share of the hull in this decline was not measured directly [Wang et al. 2026, V Discussion].

**The value of the correction.** The mean scores were higher with the correction in all six conditions [Wang et al. 2026, IV-E Comparison with Measurement-Driven Reconstruction Methods]. How much it matters depends on the condition. For weakly visible vessels and four or eight views, the hull and the prior alone were clearly not enough. For clearly visible vessels they came within 0.07 and 0.13 of the complete method. With two views the two versions differed little, and neither came close to the true tree.

**More views.** Two further views raised the score much more than the correction did with two views, by 0.25 and 0.30.

> **Calculation.** Gain in Dice from two further views: Lower contrast: 0.578 − 0.330 = 0.25; Higher contrast: 0.680 − 0.379 = 0.30

The method was also compared with the hull, with a network fitted to the single patient, and with a neural field (see Lecture 5). For weakly visible vessels it had the highest mean scores at every number of views [Wang et al. 2026, IV-E Comparison with Measurement-Driven Reconstruction Methods]. For clearly visible vessels it had the highest mean Dice with two views [Wang et al. 2026, IV-E Comparison with Measurement-Driven Reconstruction Methods], and the neural field with eight [Wang et al. 2026, IV-E Comparison with Measurement-Driven Reconstruction Methods]. This agrees with the expectation that a prior helps most where the images say least, but one study does not prove it. In clDice it led with two and four views [Wang et al. 2026, IV-E Comparison with Measurement-Driven Reconstruction Methods]. Most of these values stand only in a figure. The abstract gives the gain for eight views and weakly visible vessels, compared with the best other method: about 0.13 in Dice and 0.22 in clDice [Wang et al. 2026, Abstract].

**To remember.** With two views, ask first how much a further view would add. In this study two more views raised the Dice about six times as much as the correction did at low visibility.

### Limits of the study

A Dice of 0.38 sounds like a failure, but it needs a comparison. In narrow vessels a small shift lowers the Dice strongly (see Lecture 3 §1). With two views the clDice was 0.38 for weakly and 0.53 for clearly visible vessels, so the centrelines, too, agreed only in part. The study reports no diameters, so nothing is known about the error at a narrowing.

Five further points limit the result.

- **Simulated and static.** The authors state that the test was limited to simulated trees without motion [Wang et al. 2026, V Discussion]. Real views are usually taken one after the other, while the heart moves.
- **Possible overlap with the training.** The collection was divided by trees and not by patients. Other trees of a test patient, for instance the right artery when the left was tested, may have been in the training set [Wang et al. 2026, IV-C Evaluation Protocol].
- **Outlines from an unfamiliar visibility.** The network that marks the vessels was trained on clearly visible ones and applied to all images without new training [Wang et al. 2026, IV-C Evaluation Protocol]. The lower scores for weakly visible vessels may therefore have two causes, the weak signal and a kind of image that this network had not seen.
- **A coarse grid.** The volumes have 128 voxels on each side [Wang et al. 2026, IV-B Implementation Details, ‘IV-B 1 Diffusion Prior Training’]. On such a grid a narrowing of 1.2 mm is only one or two voxels wide if the voxels measure 0.75 mm, as we assume.
- **No narrowing.** The paper does not mention narrowings. Its scores do not show whether one would be preserved.

**To remember.** Quote these results together with their conditions: 50 simulated trees without motion, tested by the authors. They compare methods with each other and do not state the accuracy to expect in a patient.

## 6. Disagreement between samples

**In short.** Where several samples differ, the images left something open. In the coronary study, places with more disagreement contained more errors, inside a region that had been drawn around the true vessels. The opposite conclusion is not permitted. If all samples contain the same error, they agree, and nothing indicates the error.

A trained network with one output gives no sign of doubt, and with a fitted field or fitted kernels one has to repeat the fit (see Lecture 5 §3). A generative model returns several answers by its nature. This suggests an application: draw ten samples, compare them voxel by voxel, and mark the places where they differ.

### Agreement without truth

The case with two pixels shows what such a comparison measures. For each frequency of the front type, the table gives the standard deviation of the front pixel between the samples and the share of wrong samples. The patient has the back type, as before, and the small variation within each type is left out.

| Front type in the training set | Standard deviation between the samples | Wrong samples |
|-------------------------------:|---------------------------------------:|--------------:|
|                            50% |                                   0.30 |           50% |
|                            70% |                                   0.27 |           70% |
|                            95% |                                   0.13 |           95% |
|                           100% |                                      0 |          100% |

The disagreement falls while the error rises. It is largest when both types are equally frequent, and it vanishes when the training set contains only the wrong one. The comparison measures how undecided the *method* is. This doubt matches the error only if the frequencies in the training set suit the patient.

The number of samples adds a second limitation. With ten samples and a frequency of 70%, all ten are of the front type in 3% of the cases. For rarer alternatives this becomes frequent, as §7 shows.

> **Calculation.** Ten samples of the same type: All of the front type: 0.7¹⁰ = 2.8%; All of the back type: 0.3¹⁰ = 0.0006%

**To remember.** Read disagreement as a warning. Do not read agreement as a confirmation, because samples from the same prior share its errors.

### Measurement in the coronary study

Wang and co-authors tested whether disagreement points to errors (Wang et al. 2026). They ranked the voxels by the variation between the samples and measured with the average precision how well the ranking finds the wrong voxels. A ranking at random would reach the share of wrong voxels. With two views and low visibility, this share was 0.24 and the average precision 0.45 [Wang et al. 2026, Table in IV-F Reconstruction Sampling for Accuracy and Error Localization]. The gain over a random ranking was thus 0.21. With two views and high visibility it was 0.15 [Wang et al. 2026, Table in IV-F Reconstruction Sampling for Accuracy and Error Localization], near the lower end of the study. In the six conditions of the study the gains were 0.14 to 0.21, inside the evaluated region [Wang et al. 2026, Abstract].

The region matters for the meaning of this number. It was not the whole volume, but the true vessels together with the reconstructed ones, widened by two voxels [Wang et al. 2026, IV-F Reconstruction Sampling for Accuracy and Error Localization]. For a patient, this region cannot be drawn, because the true tree is not known. The value in the whole volume, where almost all voxels are empty, is not reported.

The ranking is also far from perfect. A perfect one would reach an average precision of 1, and the highest value of the study was 0.45. The authors name the reason themselves. An average of samples cannot remove an error that they share, and the samples may agree on a wrong structure [Wang et al. 2026, V Discussion]. They call the disagreement a hint to the place of errors and not a calibrated probability [Wang et al. 2026, V Discussion].

Such shared errors have several causes. All samples begin from the same hull, so that a vessel missing in one outline is missing in the start of each. They are corrected with the same images and the same geometry, and an error of either affects all of them. Finally, they come from the same training set. In the terms of §2, the disagreement can reveal unseen errors, but only those about which the prior is undecided.

At the narrowing of the example, ten samples might all show a healthy vessel. This has two possible reasons. Either the images show the healthy width clearly, or the images show nothing and the prior expects a healthy vessel. The samples look the same in both cases. A look at the views distinguishes them: it shows whether this place is visible without overlap.

**To remember.** If the samples agree at a place that matters, look for the reason in the images. Agreement counts only where a view shows the place.

## 7. Rare anatomy

**In short.** A narrowing that is rare in the training set is also rare among the samples, unless the images show it clearly. In a constructed example with narrowings in 5% of the training trees and samples that follow Bayes’ rule, a sharp image led to the narrowing in almost all samples, and a blurred one in 40%. Without a usable image, ten samples showed no narrowing at all in 60% of the cases. None of the papers read tests this on coronary narrowings.

A learned prior prefers what was frequent. In medicine the rare finding is often the one that matters. The question whether a prior removes narrowings therefore suggests itself, and it is easily answered too quickly. We calculate a small example, in which the answer depends on the quality of the image.

### A constructed example

The place of the narrowing can have only two diameters: 3.0 mm if the vessel is healthy, and 1.2 mm if it is narrowed. In the training set, 5% of the trees have the narrowing at this place. The patient has it. The prior is perfect, that is, it knows the 5% exactly, and the samples follow Bayes’ rule exactly. All these values are chosen or invented by us.

The second part of the assumption is favourable. The simple method of §1 did not follow Bayes’ rule when two types fitted unequally, and such a method need not reach the shares below.

**No information.** Suppose first that other vessels cover the place in both views and that the method uses outlines alone. The posterior is then equal to the prior, and 95% of the samples show a healthy vessel. The probability that ten samples all show a healthy vessel is 60%. The average of many samples has a diameter of 2.91 mm. In the 60% of cases with ten healthy samples, the samples agree, and nothing suggests a narrowing. In the other 40%, at least one sample shows the narrowing, usually exactly one. The standard deviation between many samples is 0.39 mm, which is not small compared with the 0.15 mm that matter in the running example. In this example, the possible narrowing is therefore visible in the samples, but only if one draws enough of them and reads a single deviating sample as a sign that the place is undecided. The average hides it. A single sample of this kind is no proof either, since a patient with a healthy vessel at a covered place gives the same samples.

> **Calculation.** Ten samples without a narrowing: No sample with a narrowing: 0.95¹⁰ = 60%; At least one: 100 − 60 = 40%, and exactly one: 10 × 0.05 × 0.95⁹ = 32%; Standard deviation between samples: (3.0 − 1.2) × √(0.05 × 0.95) = 0.39 mm; Mean diameter: 0.95 × 3.0 + 0.05 × 1.2 = 2.91 mm

**An image of limited quality.** Now one view shows the place, and a diameter of 1.2 mm is measured. The measurement has a random error, whose standard deviation we vary. For each error, Bayes’ rule compares how well the two diameters explain the measured value.

With an error of 0.4 mm, a healthy vessel would hardly ever be measured as 1.2 mm. The image outweighs the prior, and by Bayes’ rule 99.9% of the samples show the narrowing. With an error of 0.8 mm, their share is 40%. With an error of 1.2 mm it is 14%, although the measured value is still exactly right. Figure 3 shows the transition.

> **Calculation.** Share of samples with a narrowing after a measurement of 1.2 mm: Error 0.4 mm: the narrowing fits exp((3.0 − 1.2)² ÷ (2 × 0.4²)) = 24,959 times as well, and 0.05 × 24,959 ÷ (0.05 × 24,959 + 0.95) = 99.9%; Error 0.8 mm: exp(1.8² ÷ (2 × 0.8²)) = 12.6 times, and 0.05 × 12.6 ÷ (0.05 × 12.6 + 0.95) = 40%; Error 1.2 mm: 3.1 times, and 0.05 × 3.1 ÷ (0.05 × 3.1 + 0.95) = 14%

**Figure 3.** In this constructed example, a narrowing that is rare in the training set becomes rare among the samples when the image shows it poorly. The curve is calculated with Bayes’ rule and is not the result of a tested method. It gives the share of samples with the narrowing for a patient who has it, depending on the error of the measured diameter. The thin curve shows the same for a prior in which half of the trees are narrowed. *Try:* change the frequency in the training set, and compare the shares at an error of 0.8 mm. *Simplified:* only two diameters are possible, the measured value is exactly 1.2 mm, and the prior knows the frequencies without error.

### What decides the result

Three assumptions determine these shares.

- **The quality of the image** has the strongest effect within the ranges that we chose. An error of 0.15 mm, the one that matters for the pressure ratio of the running example (see Lecture 1 §1), would leave no room for the prior here. This holds for a place that is seen freely and measured well.
- **The frequency** matters where the image is weak. At an error of 0.8 mm, the share is 11% if 1% of the training trees are narrowed, and 76% if 20% are.
- **The severity** matters as well. A milder narrowing to 2.0 mm is closer to the healthy width. At an error of 0.4 mm it appears in 55% of the samples and not in 99.9%. [Calculation: The same measurement with other frequencies and a milder narrowing: Frequency 1%, error 0.8 mm: 0.01 × 12.6 ÷ (0.01 × 12.6 + 0.99) = 11%; Frequency 20%, error 0.8 mm: 0.2 × 12.6 ÷ (0.2 × 12.6 + 0.8) = 76%; Narrowest diameter 2.0 mm, frequency 5%, error 0.4 mm: exp(1.0² ÷ (2 × 0.4²)) = 22.8 times, and 0.05 × 22.8 ÷ (0.05 × 22.8 + 0.95) = 55%]

The example does not show that learned priors remove narrowings. It shows under which conditions a narrowing is at risk: it is rare in the training set, the images show it poorly, and few samples are drawn or only their average is used. A preference that rests on frequency is not a fault of the method either. For most patients with a blurred image and a healthy vessel, the same prior leads to the right answer.

A real network can deviate from the example in both directions. It may not have learned rare shapes at all, so that their frequency is effectively zero. No image quality helps then, apart from a correction that is strong enough to override the guess. It may also produce narrowings where there are none. We found no paper among those read that tests how a learned prior treats coronary narrowings, neither for their preservation nor for their invention. The coronary study trained on 1,387 trees [Wang et al. 2026, IV-A Datasets and Preprocessing]. It does not report how many of them were narrowed or whether the samples preserved narrowings.

**To remember.** Ask for a test on narrowed vessels alone, separated by how clearly the views show them. Our constructed example shows why both matter, and an average score over whole trees would hardly show a lost narrowing (see Lecture 3 §5).

### An earlier image of the same patient

A prior need not come from other people. If an earlier CT scan or a reconstruction of the same patient exists, it can serve as a preference (see Lecture 2 §7). It contains the individual course of the arteries, which no training set can supply. The same caution applies in another form: a narrowing that has developed since the earlier image is unknown to this prior, and a weak new image may not overcome it. Lecture 8 treats the alignment of an earlier CT scan with the angiogram.

**To remember.** Compare the result with the prior at the place in question. If both agree and no view shows the place clearly, the finding comes from the prior.

## 8. A third view or a prior

**In short.** A prior completes what the views leave open with what is usual. This can be sufficient for an overview of the tree. For a statement about a particular place, at least one view must show this place freely, and more than one if its depth or its cross-section matters. If this is not the case, a further view from a suitable direction is needed, or the place has to be reported as undetermined.

The previous sections lead to a decision that has to be made for a patient and not for a method. Two views have been taken, and a part of the tree is uncertain. One can let a learned prior complete it, or ask for a third view.

### Three questions

**Does the uncertain place matter for the question?** If the reconstruction is needed for an overview of the branches, an error in a small side branch may do no harm. If a pressure ratio is to be calculated across a narrowing, its diameter decides the result, and an assumed diameter makes the calculation worthless.

**Do the views show the place?** This is examined in the images and not in the reconstruction. The place should be visible without overlap and without strong foreshortening in at least one view if a width is needed, and in two views if its position in depth or its cross-section is needed. Even two free views leave an oval cross-section open (§2). If the views show the place, they can overrule the prior, provided that the method weighs how well each possibility fits. In the constructed example of §7 this also required an error clearly below 0.8 mm. A width that is visible in a free view should therefore be measured there and compared with the reconstruction.

**Would a third view separate the possibilities?** In §1 a second ray that measured the same sum changed nothing, and one that measured a single pixel decided the case. A third view helps if the possible trees look different in it. Its direction should therefore be chosen so that the overlapping vessels separate, and not only for a large angle to the others. If the new view shows the place freely, the width in this direction can be read in the view itself and does not depend on how the method weighs it. If it only makes one possibility less probable, a method like that of §1 may not take this into account.

The agreement between samples does not replace any of these questions. §6 has shown why: samples from the same prior can agree on an error.

| Situation                                        | Decision                                                   | Reason                                                                                                                                                            |
|:-------------------------------------------------|:-----------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| The place is seen freely, and the samples agree  | use the reconstruction, and check it against the views     | the images show the width, and with two free views also the depth. An oval cross-section can remain open                                                          |
| The place is seen freely, and the samples differ | find out in what they differ                               | different widths point to a poor image of this place (§7) or to an error of the geometry, the outlines, or the method. Depth and cross-section may really be open |
| The place is covered, and the samples differ     | third view                                                 | the images leave open what is there                                                                                                                               |
| The place is covered, and the samples agree      | third view, as in the line above                           | the agreement comes from the prior or from the small number of samples                                                                                            |
| No further view is possible                      | report the place as undetermined, and show several samples | a single completed tree would hide the doubt                                                                                                                      |

The table is our conclusion. It rests on the case with two pixels, on the split of the error, and on the authors’ own warning about agreement (§6). The simulated study adds only that more views raised the scores. No paper that we read tests such a rule. It also does not say whether a further film is justified for a patient, which is a clinical decision.

### The cost of a third view

A further view is not free. It requires another film and usually another injection, so it adds radiation and contrast agent (see Lecture 1 §5). If it is taken later, the heart and the breathing have moved the artery, and the new view has to be matched to the others (see Lecture 1 §7). A suitable direction may also not exist. In a study of a commercial system with 209 patients [Akrawi et al. 2025 (VERMONT), 3.1. Enrollment], 20 of 225 coronary narrowings could not be analysed, among them 10 with extensive overlap [Akrawi et al. 2025 (VERMONT), 3.1. Enrollment], despite several attempts to record suitable images [Akrawi et al. 2025 (VERMONT), 2.1. Study Design and Population].

On the other side stands what a third view gives. It is a measurement of this patient. In the coronary study, two further views raised the Dice by 0.25 to 0.30, although it did not test a third view alone. A third view can also be withheld from the reconstruction and used as a test, which reveals a part of the errors that the first two cannot show (§2).

For the example, the decision is clear. The pressure ratio depends on a few tenths of a millimetre at one place. If the two views show the narrowing freely, a prior is hardly needed for its diameter. If they do not, a prior learned from other patients cannot supply the diameter of this one. Of the two options compared here, only a third view can.

**To remember.** Ask for a third view if the statement concerns a place that the views do not show. Use a prior where an error would be harmless or would be noticed.

Contrast timing in the brain

This box describes another source of information about overlapping structures: the time at which each of them fills with contrast agent. It has been studied in the brain, for aneurysms, bulges of a weakened artery, that overlap with vessels in the image.

**Idea.** An angiogram is a film. If two overlapping structures fill at different times, the brightness of the common pixels rises in two stages, and the contributions can be separated in time. The time shows that there are two, but not which one is in front. In a film from a fixed direction with parallel rays, exchanging two layers along the ray changes nothing [Wen et al. 2026, Section 1 Introduction], as long as their thickness and the times of their filling stay the same. A second direction is needed for the order.

**Results.** X-Strata is a trained network that uses films of the brain to reconstruct such aneurysms (Wen et al. 2026). It was tested on 98 patients from the hospitals of the training and 122 from another [Wen et al. 2026, Section 5.1 Cohort and input budgets], and its reference is a 3D X-ray recording of the same session. The score is the Dice of the aneurysm, counted only where vessels overlap it [Wen et al. 2026, Section 5.2 Comparators and endpoints, ‘Sac support and depth order’].

| Patients and films                  | X-Strata | Best comparison |
|:------------------------------------|---------:|----------------:|
| Hospitals of the training, one film |    0.641 |           0.607 |
| Another hospital, one film          |    0.552 |           0.569 |

In the hospitals of the training, the network was better with a single film. In the other one, with 0.552 [Wen et al. 2026, Table 1], it was worse than two other methods, the general outline tool SAM 2 with 0.569 [Wen et al. 2026, Table 1] and an ellipse fitted to the visible part of the aneurysm with 0.559. With two films it reached 0.693 and 0.641 [Wen et al. 2026, Table 1], and the best comparison 0.679 and 0.630. The authors report that the intervals of these differences include zero [Wen et al. 2026, Section 5.3 Comparisons by input budget, ‘Sac recovery’]. The Chamfer distance between the reconstructed and the reference surface of the aneurysm then had a median over the patients of 0.34 mm and 0.48 mm [Wen et al. 2026, Section 5.3 Comparisons by input budget, ‘Sac recovery’]. The paper is a preprint.

**Coronary arteries.** We expect little from this idea for two overlapping coronary branches. Both are filled from the same ostium, and the paths from there to their crossing are short, so they fill at nearly the same time. This is our inference, and we found no test among the papers read.

**To remember.** Before you use timing, ask whether the overlapping structures fill at clearly different times. An aneurysm and the vessels that cross it in the image may. For two branches of the same coronary artery we do not expect it.

## 9. Summary

**In short.** A learned prior completes what the views leave open with what was frequent in its training set. Its samples can all fit the views and all be wrong. With two views, the one coronary study that we read shows a small gain from the correction and low scores. Whether a place was measured is seen in the views and not in the samples.

- **Fit is no evidence between types that look the same.** In the case with two pixels all 400 samples fitted the ray, and 69% showed the wrong type, because 70% of the training set belonged to it. A further view that separates the types corrects this. If the types fit unequally well, the images should shift the share, but a method achieves this only if it weighs the fit. Our simple one did not: 70% in place of the 33% that Bayes’ rule gives.
- **An error has a seen and an unseen part.** The first is found by projecting the result into the views. The second needs another view or a reference. A misfit can also come from a wrong geometry.
- **A diffusion model is combined with views step by step.** It guesses a clean volume, the guess is corrected with the views, and noise is added again. The training of the prior needs no X-ray images, so the number of views can change. In the coronary study, a second network that marks the vessels did need them.
- **The start step sets how closely the result follows the outlines.** In the one coronary study, the best value depended on the visibility of the vessels and on the number of views.
- **Two views remain difficult.** The Dice score was 0.330 ± 0.085 and 0.379 ± 0.069 in one preprint with 50 simulated trees without motion. The correction added 0.04 and 0.01. With eight views it added 0.47 and 0.13. The clDice with two views was 0.38 and 0.53.
- **Disagreement is a warning.** Inside the evaluated region it pointed to errors better than chance, by 0.14 to 0.21 in average precision. Errors that all samples share remain invisible.
- **Rare narrowings are at risk where the image is weak.** In the constructed example, with samples that follow Bayes’ rule, a narrowing with a frequency of 5% appeared in 99.9% of the samples with a good image and in 40% with a poor one. Without a usable image, at least one of ten samples showed it in 40% of the cases.
- **A third view is needed** if the statement concerns a place that the two views do not show freely.

**To remember.** When you receive a reconstruction from a learned prior, go back to the views before you compare samples. Only the views contain information about this patient.

## 10. Open questions

**In short.** It is open how learned priors behave with real coronary angiograms, what they do with rare narrowings, whether their samples have the right proportions, and how the best further view can be derived from them.

**Real coronary angiograms.** We found no learned prior among the papers read that was compared with a true 3D shape on real coronary images. Such a test would contain motion, uneven contrast agent, and errors of the geometry at the same time.

**Rare narrowings.** The constructed example of §7 could be repeated with a real network. One would train several priors with different shares of narrowed trees, place narrowings of known diameter in the test trees, and vary the quality of the images. The result would be the share of samples that keep the narrowing, together with the share that invents one.

**Proportions of the samples.** For two pixels the exact posterior is known, and the simple correction missed it when the types fitted unequally (§3, Research). For a tree it is not known how far the samples of a practical method deviate from the right proportions. Small simulated trees for which all possibilities can be counted would allow a test.

**Uncertainty for a decision.** A doctor needs the uncertainty of a diameter, and not that of single voxels. We found no paper that tests whether the diameters in several samples have a spread that matches their error.

**Choice of the third view.** The samples show which possibilities remain. In principle, one could compute the direction in which they differ most and propose it for the next film. This would use the disagreement for a measurement and not for a judgement. The proposal would still miss errors that all samples share.

**To remember.** For a project of limited size, begin with the test of rare narrowings. It needs only simulated images, and its result can be compared with an exact calculation.

## 11. Check yourself

**In short.** The questions ask you to explain, to estimate, to find a fault, and to decide. Questions 1, 2, 7, and 9 can be answered from the short summaries alone.

**Explain**

1.  Why can all samples fit two views exactly and still show the wrong anatomy?
2.  A trained network with a squared error and a generative model learn from the same trees. What does each of them return for a place that the views do not show?
3.  Where do the measured views enter in a diffusion model that was trained on volumes alone? Name the three parts of a step.

**Estimate**

4.  A paper reports 7 runs of the network in place of 50 and calls this a reduction by 75%. What is the reduction?
5.  In the case with two pixels, the front type makes up 90% of the training set. Which share of the samples is wrong for a patient of the back type? How probable is it that ten samples all show the front type?
6.  The same patient has the values (0.2, 0.8), and the ray measured the sum 1. A sample has the values (0.6, 0.7). Calculate the seen and the unseen part of its error.

**Diagnose**

7.  Ten samples agree on a healthy vessel at a place that another vessel covers in both views. The report calls the finding certain. What is wrong?
8.  A method corrects its result until it matches both images exactly. Its authors conclude that it cannot invent structures. Which part of the error did they overlook?

**Decide**

9.  The narrowing of the example is visible without overlap in one view and covered in the other. Its diameter and its cross-section are needed for a pressure ratio. Do you use a learned prior or ask for a third view?
10. A laboratory wants to use a prior for two views. It has a choice between a network trained on pairs of images and trees and a diffusion model trained on trees alone. The directions of the views vary from patient to patient. Which one do you choose, and what do you test first?

**For the Research depth**

11. In the case with unequal sums, the sampler with the exact correction gave 70% of the front type, and Bayes’ rule gives 33%. Where was the information lost?
12. Show for one ray through two pixels that the unseen part of an error does not change when the correction is applied.

Answers

The answers follow the order of the questions, with the section in which each is treated.

1.  The views measure only a part of the anatomy. Trees that differ only in the rest produce the same images. The choice between them follows the frequencies of the training set, and the patient may belong to a rarer type (§1).
2.  The network returns the average of the possibilities, which may be a shape that nobody has. The generative model returns one possible shape in each sample, and several samples can show that more than one is possible (Background).
3.  In the second part. The network guesses a clean volume, the guess is changed so that its projections agree better with the images, and noise is added again (§3).
4.  1 − 7 ÷ 50 = 86%. The printed value does not agree with the numbers beside it (box in §4).
5.  90% are wrong, because both types fit equally well. The probability of ten equal samples of the front type is 0.9¹⁰ = 35% (§1, §6).
6.  The error is (0.4, −0.1), and the sum is too large by 0.3. The seen part is 0.15 for each pixel. The unseen part is (0.4 − 0.15, −0.1 − 0.15) = (0.25, −0.25) (§2).
7.  The views contain no information about the covered place, so the agreement comes from the prior. With narrowings in 5% of the training trees, ten healthy samples occur in 60% of the cases without any information, also for a patient who has the narrowing. The place is undetermined (§6, §7).
8.  The unseen part. The correction removes only the disagreement with the images and does not change patterns that leave no trace in them (§2).
9.  A third view. The diameter can be read in the free view, but the cross-section needs a second free view (see Lecture 1 §6), and a prior would only insert the usual one. The new direction should separate the two vessels. If it cannot be obtained, the area is reported with this limitation (§8).
10. The diffusion model, because its training does not depend on the directions. The first test should use trees with narrowings of known diameter, with two views at the angles that occur in practice, and should report the narrowings separately from the average score (§3, §7).
11. In the correction. It shifts every guess of the front type so far that it fits the ray, and it does not record how large the shift was. The size of this shift is what speaks against the type (§3, Research).
12. The correction adds the same number to both pixels. The unseen part is the error minus its mean over both pixels, and adding a constant changes the error and its mean by the same amount. The difference stays the same (§2).

**To remember.** If question 7 was difficult, return to §6. The confusion of agreement with evidence is the most likely mistake with methods that return samples.

**To remember.** Questions 5 and 7 can be adapted to any new method. Replace the frequencies with those of its training set, and ask how often ten samples would agree by chance.

## 12. Limits of the evidence

**In short.** The coronary reconstructions of this lecture come from one preprint with simulated trees that did not move, tested by its own authors. The statements on rare narrowings and on the decision between a prior and a third view rest on our own calculations with chosen numbers.

Four limits concern the whole lecture.

- **One coronary study.** Everything said about scores, start steps, and disagreement comes from Wang and co-authors. XRA-Diff, a further coronary method with a diffusion model, is known to us only through their description (§5).
- **Simulated images.** The study computed its images from the trees. The test trees may come from the same patients as some training trees.
- **Chosen numbers.** The frequencies 70, 30, and 5%, the pixel values, and the measurement errors are ours. They show how the result depends on these quantities, and they are not estimates for a hospital.
- **A perfect prior and exact samples.** In §1 and §7 the prior knows the frequencies exactly, and in §7 the samples also follow Bayes’ rule. A trained network knows the frequencies only approximately, and a practical method need not follow the rule (§3, Research). For coronary trees, neither difference has been measured in the papers read.

The evidence for each statement

The table lists the studies on which this lecture rests, with their data and their reference.

| Study                                            | Kind                                                                     | Test cases                                                                    | Reference                              |
|:-------------------------------------------------|:-------------------------------------------------------------------------|:------------------------------------------------------------------------------|:---------------------------------------|
| Wang et al. (Wang et al. 2026)                   | coronary, 2 to 8 views, preprint                                         | 50 trees from 50 CT scans, simulated images                                   | true tree                              |
| Bhadra et al. (Bhadra et al. 2021)               | seen and unseen errors, magnetic resonance                               | simulated slices of the head                                                  | true image                             |
| EFMCT (Shi et al. 2026)                          | flow matching, CT with 20 and 40 views                                   | one patient in each of two data sets, simulated                               | CT image                               |
| DiffuX2CT (Liu et al. 2024b)                     | diffusion with two radiographs as input                                  | spine, pelvis, and chest, simulated, and real radiographs without a reference | CT volume                              |
| X-Strata (Wen et al. 2026)                       | trained network with films, brain, preprint                              | 98 and 122 patients, real films                                               | 3D X-ray recording of the same session |
| Commercial system (Akrawi et al. 2025 (VERMONT)) | coronary, cited in §8 only for the narrowings that could not be analysed | 209 patients with 225 narrowings, real films                                  | not used here                          |

**To remember.** Only the first line concerns the reconstruction of coronary arteries from a learned prior, and none combines real coronary films with a true 3D shape. Use the other lines for the ideas and not for the numbers.

**To remember.** Expect the coronary numbers of this lecture to change with the next study. The argument of §1 for types that fit equally well and the argument of §2 do not depend on them, because they follow from the measurement alone.

## Further reading

- **Wang et al. (2026)** (Wang et al. 2026). The coronary study of this lecture. Read its table without and with the correction, and its discussion of agreement between samples.
- **Bhadra et al. (2020)** (Bhadra et al. 2021). The definitions of seen and unseen errors, with images in which false structures appear.
- **Ho et al. (2020)** (Ho et al. 2020). The paper on which most descriptions of diffusion models build.
- **Chung et al. (2022)** (Chung et al. 2022a). Diffusion posterior sampling, with the approximation that §3 discusses.
- **Song et al. (2021)** (Song et al. 2021). Reconstruction of medical images with a prior that was trained without the measurement.

Papers read and notes

The list names what was read beyond the works above and what it contributed.

- Chung et al. (2021), the start from a first estimate in place of pure noise (Chung et al. 2021).
- Lipman et al. (2022), flow matching (Lipman et al. 2022).
- Shi et al. (2026), EFMCT, reuse of a direction (Shi et al. 2026).
- Liu et al. (2024), DiffuX2CT, two radiographs as input (Liu et al. 2024b).
- Wen et al. (2026), X-Strata, films of the brain (Wen et al. 2026).

**Read in full:** the coronary study of Wang and co-authors. Of the other papers, the passages behind the claims were read.

**A number that does not fit.** The paper on EFMCT prints a reduction of the network runs by 75%. From the numbers beside it, 7 and 50, we calculate 86%.

**To remember.** Start with the coronary study and with the paper of Bhadra and co-authors. Together they show what such a method achieves and which of its errors no agreement with the images can exclude.

**To remember.** When you read a new paper on a learned prior, look for three facts first: the results with the smallest number of views, the origin of the training trees, and a test on narrowed vessels.

## References

- Akrawi et al. 2025 (VERMONT). VERMONT: Vessel Fractional Flow Reserve (vFFR) Assessment of Stenosis Severity: A Prospective Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC12679524/
- Bhadra et al. 2021. On hallucinations in tomographic image reconstruction. https://arxiv.org/abs/2012.00646
- Chung et al. 2021. Come-Closer-Diffuse-Faster: Accelerating Conditional Diffusion Models for Inverse Problems through Stochastic Contraction. https://arxiv.org/abs/2112.05146
- Chung et al. 2022a. Diffusion Posterior Sampling for General Noisy Inverse Problems. https://arxiv.org/abs/2209.14687
- Ho et al. 2020. Denoising Diffusion Probabilistic Models. https://arxiv.org/abs/2006.11239
- Lipman et al. 2022. Flow Matching for Generative Modeling. https://arxiv.org/abs/2210.02747
- Liu et al. 2024b. DiffuX2CT: Diffusion Learning to Reconstruct CT Images from Biplanar X-Rays. https://arxiv.org/abs/2407.13545
- Shi et al. 2026. Efficient Flow Matching for Sparse-View CT Reconstruction. https://arxiv.org/abs/2603.00205
- Song et al. 2021. Solving Inverse Problems in Medical Imaging with Score-Based Generative Models. https://arxiv.org/abs/2111.08005
- Wang et al. 2026. Sparse-View 3D Coronary Reconstruction from Vessel Segmentations Using a Diffusion Prior. https://arxiv.org/abs/2611.04604
- Wen et al. 2026. X-Strata: Separating Aneurysms and Overlapping Vessels into Layers from 2D X-ray Angiography. https://arxiv.org/abs/2611.17743
