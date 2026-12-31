# Neural fields for X-ray images

Source: https://xserban.github.io/folia/angio-recon/posts/ar4-neural-fields/ · Version 0.14 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zha et al. 2022, Section 2.3 Model optimization and output], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a small network is fitted to the X-ray images of one patient without training cases, what such a fit recovers from two coronary views, and what it can only assume. This lecture builds on Lectures 1 to 4.*

## Introduction

A trained network replaces what two images do not show by what it has seen in other patients (see Lecture 4). The methods of this lecture use no other patients. They describe the attenuation inside the body by a function, compute the X-ray images that this function would produce, and adjust it until the computed images agree with the measured ones. The function is a small neural network that receives the coordinates of a point and returns the attenuation at this point. Such a network is called a *neural field*, and it is fitted again for every patient.

The idea comes from computer vision, where a neural field is fitted to photographs of a scene in order to show the scene from new directions. An X-ray image follows a different physical law, and the difference decides what the method can recover. In a photograph a near object hides a far one, so that a single image already contains information about depth. In an X-ray image nothing is hidden, and the depth is missing. Without examples from other patients, a fit to two coronary images therefore depends on preferences that are built into the method.

**Running example.** The series follows one invented narrowing in the left anterior descending artery on the front of the heart (see Lecture 1). The open channel of the artery, its lumen, is 3.0 mm wide and narrows to 1.2 mm over a length of 10 mm. Two views in directions 62 degrees apart show it. In this lecture another healthy vessel of the same tree, 3.0 mm wide, crosses the narrowing in one of the two images. The question is what a field that is fitted to the images can say about the two vessels.

**Outline.** The background describes the fit and its assumptions. §1 derives the rule for X-ray images from the rule for photographs and calculates one ray through two vessels with both. §2 explains why the network needs an encoding of the position, and how fine this encoding has to be for a narrowing. §3 examines two methods for two coronary views and compares them with trained networks. §4 separates a still background from moving vessels, and §5 applies this to the beating heart.

**To remember.** For every fitted field, separate two sources of the result: what the images of this patient determine, and what the method prefers where they do not.

## Background: a field fitted to one patient

**In short.** A neural field is a network that returns the attenuation at a given point. Its parameters are adjusted until the images computed from it agree with the measured images of one patient. No true 3D shape is needed. The fit assumes that the position of the source and the detector is known for every view, and that all images used together show the same shape.

Readers who have fitted a neural radiance field to photographs know the procedure of the first part. The second part names the assumptions, which are more difficult to satisfy with coronary images than with photographs.

### Function, projection, and correction

The field is a function $\mu_\theta(\mathbf x)$ with the adjustable parameters $\theta$. It takes a point $\mathbf x$ in space and returns the attenuation coefficient at this point, the quantity that the images measure along each ray (see Lecture 1). One step of the fit has four parts.

1.  A ray from the source to a pixel of a measured image is chosen, and points are placed along it.
2.  The network returns the attenuation at each point.
3.  The values are combined into the pixel that the detector would show.
4.  The difference between the computed and the measured pixel is squared, and all parameters are changed a little so that it decreases.

These steps are repeated for many rays from all views. Afterwards the field can be queried at the centres of a voxel grid, which gives a volume. The method NAF (2022), an early example for CT, follows this scheme and minimises the squared difference between measured and computed images [Zha et al. 2022, Section 2.3 Model optimization and output].

The procedure is the iteration of Lecture 2 with another unknown. There the values of the voxels were adjusted, and here the parameters of a network are. The data term has the same purpose. One detail differs: by their printed formulas, some methods, NAF among them, compare the brightness of the pixels and not its logarithm (§1). Compared with Lecture 4, the word “training” has a different meaning. A trained network learns from many patients and needs true shapes, whereas a field is fitted to the images of one patient and needs none. What it learned from this patient is of no use for the next one. In return, the images are used in every step, so a disagreement with them can always be corrected.

A small remaining difference is therefore the normal result of a fit. It shows that the field explains the images, and with two views many different fields do.

**To remember.** Do not judge a fitted field by its agreement with the images that were used for the fit. Ask for a comparison with a true shape, or with a view that was left out.

### Assumptions of the fit

The main methods of this lecture take three things as given.

**The geometry is known.** The computed image is correct only if the source and the detector are where the method assumes them to be. The authors of NeRF-CA, a method for moving coronary arteries (§5), state that they assumed a perfect geometry, and that errors of a real C-arm could reduce the performance [Maas et al. 2024, VI Discussion and Conclusion]. Errors of the geometry that pull the two rays of a point apart leave a visible disagreement with the images. Others leave the images in agreement and shift the vessel in depth (see Lecture 2 §3). A fit cannot reveal the second kind, because it only sees the images.

**All images show the same shape.** One function has one value at each point. If the heart has moved between two views, no single function fits both. A flexible network then tends to reduce the disagreement by adding structures that do not exist. §4 and §5 describe fields that also depend on time.

**A pixel is a sum along its ray.** This holds for one energy and without scatter (see Lecture 1 §4). The fit attributes every deviation from this rule, such as scatter or noise, to the anatomy.

**To remember.** List the assumptions of a fit before reading its result. If the geometry, the common shape, or the sum along the ray is wrong, the field absorbs the error as anatomy.

## 1. From photographs to X-ray images

**In short.** In a photograph, the light of a far object is weakened by everything in front of it, so the order of the objects along a ray changes the image. In an X-ray image, the contributions along the ray are added, and the order has no effect. For the narrowing and a second vessel on one ray, exchanging the two halves the brightness of the narrowing in a photograph, whereas the X-ray signal stays at 0.93. A field for X-ray images is therefore simpler than one for photographs, but a single view tells it nothing about depth.

A neural field becomes useful only together with a rule that turns its values into an image. The rule for photographs is known from the *neural radiance field*, or NeRF (2020), on which most methods of this lecture build. This section starts from it and changes it step by step into the rule for X-ray images.

### Light that reaches a camera

NeRF describes a scene by two quantities at each point: a colour, and a density that states how likely a ray is to end there [Mildenhall et al. 2020, Section 4 Volume Rendering with Radiance Fields]. Consider a ray that is divided into short pieces, numbered from the camera outwards. Piece $i$ has the length $\delta_i$, the density $\sigma_i$, and the colour $c_i$. Its *optical depth* $\sigma_i\delta_i$ measures how much light it stops: the share $e^{-\sigma_i\delta_i}$ passes. The brightness of the pixel is

$$
C = \sum_i T_i\,\bigl(1 - e^{-\sigma_i\delta_i}\bigr)\,c_i, \qquad T_i = \exp\!\Big(-\sum_{j<i}\sigma_j\delta_j\Big).
$$

Each piece contributes its colour, multiplied by two factors. The factor in brackets grows with the density of the piece itself. The factor $T_i$ is the share of the light that passes all pieces between this one and the camera. A piece behind dense material therefore contributes little, although its own colour and density are the same.

The factor $T_i$ makes a photograph informative about depth. If a red object covers a blue one, the red one is nearer. This requires that the two objects differ in colour. If both looked the same, their order would not change the pixel. A single pixel also does not reveal the order, because a fainter object in front can give the same brightness. The information comes from the comparison with neighbouring pixels and other photographs, and the rule makes it available to the fit.

**To remember.** In a photograph, the contribution of a point depends on everything in front of it. This is why photographs of objects with different colours contain information about their order.

### Attenuation along an X-ray

Three changes lead from this rule to an X-ray image. First, the attenuation of tissue does not depend on the direction from which it is seen, so the field needs the position alone [Cai et al. 2023, Section 3.1 Overall Framework]. Second, tissue does not emit light, so all colours $c_i$ are zero. Third, the only light comes from the X-ray source at the far end of the ray, with the intensity $I_0$, which the methods assume to be the same for all directions [Maas et al. 2024, IV-B Neural Radiance Field for X-ray].

With zero colours the whole sum above vanishes. What reaches the detector is the light of the source that has passed all pieces. Writing $\mu_i$ for the attenuation coefficient of piece $i$ in place of the density, we obtain

$$
I = I_0\exp\!\Big(-\sum_i\mu_i\delta_i\Big), \qquad y = -\ln\frac{I}{I_0} = \sum_i\mu_i\delta_i .
$$

This is the law of Beer and Lambert from Lecture 1 §4. NAF uses the same formula for its computed images [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Attenuation synthesis’]. The *signal* $y$, the logarithm of the image, is a plain sum of what lies on the ray.

**One ray through two vessels.** The narrowing, 1.2 mm wide, and the healthy vessel, 3.0 mm wide, lie on the same ray, with nothing else on it. For the contrast agent we take the attenuation of the example in Lecture 1, which gives the narrowing a signal of 0.27 and the healthy vessel one of 0.66.

For the comparison we imagine the same two vessels in a photograph. The narrowing shines with brightness 1, the healthy vessel is dark, and their optical depths are the same two numbers. If the narrowing lies in front, the pixel has a brightness of 0.24, the share of its light that a body of this optical depth contributes. If the dark vessel lies in front, only 52% of this light passes it, and the brightness is 0.12. The exchange has halved the brightness of the pixel.

In the X-ray image the signal is 0.27 + 0.66 = 0.93 in the first order and 0.66 + 0.27 = 0.93 in the second. The exchange has changed nothing.

> **Calculation.** One ray through the narrowing and a healthy vessel: Signals, from Lecture 1: narrowing 2.21 per cm × 0.12 cm = 0.27, healthy vessel 2.21 per cm × 0.30 cm = 0.66; Photograph, bright narrowing in front: 1 − exp(−0.27) = 0.24; Photograph, bright narrowing behind: exp(−0.66) × (1 − exp(−0.27)) = 0.52 × 0.24 = 0.12; X-ray image, first order: 0.27 + 0.66 = 0.93; X-ray image, second order: 0.66 + 0.27 = 0.93

Figure 1 shows both orders side by side.

**Figure 1.** Exchanging two vessels on a ray changes a photograph and leaves an X-ray image unchanged. In the photograph the narrowing shines and the healthy vessel is dark. *Try:* change the optical depth of the healthy vessel. The lower bar of the photograph changes and the upper one does not, whereas the two bars of the X-ray image stay equal. *Simplified:* one ray, one photon energy, and nothing on the ray except the two vessels. A photograph of vessels with these optical depths is imagined for the comparison.

**To remember.** Calculate one ray in both orders if you are unsure what an imaging rule contains. A sum does not change when its terms are exchanged, so an X-ray image cannot show which of two vessels lies in front.

### Consequences for the fit

The first consequence is favourable. The signal $y$ is linear in the attenuation. If the attenuation is doubled everywhere, the signal doubles, and the signals of all pixels together form the linear system $y = Ax$ of Lecture 1. NeRF does not have this property, because every factor $T_i$ depends on all densities in front. The field for X-ray images takes over the well-understood linear rule, and the unknown volume $x$ is replaced by a network. By their printed formulas, NAF and NeRF-CA compute their error from the intensity $I$ [Maas et al. 2024, IV-C Static and Dynamic Scene Decomposition] and not from $y$. This gives more weight to the bright pixels, in which little was absorbed, and the fit is then no longer linear in the attenuation. It does not change what a view determines, because each $I$ belongs to exactly one $y$.

The second consequence is a loss. In a single view, any arrangement along the ray with the same sum gives the same pixel.

The signal of 0.93 does not even show that there are two vessels. A single vessel of 4.2 mm would produce it as well, and so would a faint haze that extends along the whole ray. A field that is fitted to this view alone may choose any of them, and its error is zero in every case.

> **Calculation.** One vessel with the same signal: 0.93 ÷ 2.21 per cm = 0.42 cm, or 4.2 mm

A second view removes many of these possibilities, because its rays cross those of the first. It leaves others, among them the false crossings of two vessels (see Lecture 2 §4). A neural field does not change this count. It is a different way of writing down the volume, and it contains no additional measurement. Every statement about depth comes from another view or from a preference of the method. The next section describes a preference that every network has, even if nobody has chosen it.

**To remember.** A neural field adds no measurement. If a result from one or two views shows depth that the crossing of the rays does not determine, look for the preference that supplied it.

#### Other uses of radiance fields (research level)

Not every field that is applied to X-ray images reconstructs the attenuation of a patient. **MedNeRF** (2022) is a generative model. It adapts generative radiance fields, a combination of NeRF with adversarial training [Corona-Figueroa et al. 2022, I INTRODUCTION], and produces new projections of a chest or a knee from a few X-ray images or a single one [Corona-Figueroa et al. 2022, I INTRODUCTION]. The images from which it learns are simulated radiographs [Corona-Figueroa et al. 2022, II-C MedNeRF], and it learns from many of them what a chest or a knee usually looks like. In the terms of Lecture 4 it is a trained network whose output is a field.

The difference matters for the interpretation. From a single image, the calculation of this section leaves the depth open. A model that nevertheless shows the object from other directions has taken the depth from its training images. Its projections can be plausible, and its authors evaluate them as rendered images [Corona-Figueroa et al. 2022, III-B 2D DRR Rendering]. They are not a measurement of this patient.

**To remember.** Ask of every field whether it was fitted to the images of the patient alone or also learned from other images. Only the first kind is limited by this section, and only the second can fill in anatomy.

## 2. Position encodings

**In short.** A plain network that receives only the coordinates of a point learns smooth changes first and fine details late or not at all. A narrowing is such a detail. A blurred narrowing gives an unreliable width: with one fixed threshold it can look too narrow or interrupted, and at half of its own peak it looks too wide. Therefore the coordinates are first translated into many numbers, either by waves of different lengths or by the values stored in grids of different fineness. The finest wave or grid cell has to be smaller than the narrowing. For two coronary views, one test that exchanged the encoding alone favours the grids, within a limited number of steps.

The rule of the previous section describes how a field becomes an image. It does not say which fields the network can represent. In principle a network can approximate any function. In practice it reaches some functions much sooner than others, and the fit stops after a limited time.

### Smooth functions first

Experiments and theory show that networks are biased towards functions of low frequency [Mildenhall et al. 2020, Section 5.1 Positional encoding], that is, towards functions that change slowly in space. For a multilayer perceptron, the plain type of network used here, a study of 2020 reports that it does not learn high frequencies, in theory and in practice [Tancik et al. 2020, Abstract]. This tendency is called *spectral bias*. If the network receives nothing but three coordinates, two points that are 1 mm apart are nearly the same input, and it returns nearly the same attenuation for both.

For soft tissue this may be acceptable. A coronary artery is the opposite case: a thin tube with a sharp border, in which the diameter falls from 3.0 to 1.2 mm within a few millimetres. A smooth fit can reproduce the total signal of the vessel and still spread it over a wider region. How the narrowing then appears depends on how its width is read. With one fixed threshold for the whole vessel, as in the test of NeCA++ in §3, the low values of the blurred narrowing can fall below the threshold, and the vessel looks narrower than it is or even interrupted. Measured at half of its own peak value, the same blurred narrowing looks wider than it is.

The remedy is to change the input. Before the network, a fixed or adjustable rule turns the coordinates into a longer list of numbers in which neighbouring points differ clearly. This rule is called the *position encoding*.

**To remember.** A blurred vessel does not have to come from the images. First ask whether the encoding of the field allows it to change over a distance as short as the narrowing.

### Waves and grids

Two kinds of encoding are in use, and both contain a range of scales.

**Waves.** The encoding of NeRF passes each coordinate through sines and cosines. The longest wave spans the whole field, and each next one is half as long [Mildenhall et al. 2020, Section 5.1 Positional encoding]. NeRF uses ten such waves for the position [Mildenhall et al. 2020, Section 5.1 Positional encoding]. The network combines them, much as a sound is composed of tones. Every parameter of the network acts on the whole space, so a change at one vessel also disturbs distant places and has to be corrected there.

**Grids.** The space is covered by several grids of increasing fineness. At each grid point a few adjustable numbers are stored. For a point $\mathbf x$, the numbers at the surrounding grid points are averaged with weights that depend on the distance, and a small network turns the result into an attenuation. A change at one vessel only affects the cells there. The fine grids would need a large memory, so their numbers are kept in a table of limited size in which several grid points share one entry. The usual form is the *multiresolution hash encoding* of 2022 (Müller et al. 2022). The part for the Research depth explains why the sharing does little harm.

How fine must the encoding be for the narrowing? Assume a field of 100 mm on each side. Among the waves, the seventh is the first whose half wave is shorter than the width of 1.2 mm. In a grid, 64 cells on each side give a cell of 1.6 mm, which is wider than the narrowing, and 128 cells give one of 0.8 mm. The healthy part of the vessel, 3.0 mm wide, needs a less fine grid. A field can therefore show the vessel and miss the narrowing (Figure 2).

> **Calculation.** Wavelengths of the ten patterns: Assumed field: 100 mm on each side. The longest wave has the length of the field, and each next one is half as long; First: 100 mm, sixth: 100 ÷ 32 = 3.1 mm, seventh: 100 ÷ 64 = 1.6 mm, tenth: 100 ÷ 512 = 0.2 mm; Half a wave: 1.6 mm for the sixth, 0.8 mm for the seventh; The narrowing is 1.2 mm wide, so the seventh is the first whose half wave is shorter

> **Calculation.** Width of a grid cell in a field of 100 mm: 16 cells on each side: 100 ÷ 16 = 6.3 mm; 64 cells on each side: 100 ÷ 64 = 1.6 mm; 128 cells on each side: 100 ÷ 128 = 0.8 mm; 256 cells on each side: 100 ÷ 256 = 0.4 mm

**Figure 2.** A grid can describe the narrowing reliably only if its cells are smaller than the narrowing. The outline is the vessel of the running example, 3.0 mm wide and 1.2 mm at the narrowing. The colour shows the best description of this vessel that the chosen grid allows. With 32 cells, the blurred narrowing looks too narrow at one fixed threshold and too wide at half of its own peak. *Try:* choose 256 cells. *Simplified:* two dimensions in place of three, one grid alone in place of a combination of several, and an assumed field of 100 mm.

The boundary is not sharp. A grid with cells slightly wider than the narrowing can still describe it well if the vessel lies favourably between the grid points. We placed the vessel of the figure in 36 ways relative to the grid, at twelve positions in each of three directions, and read its width with a fixed threshold at half of the true value. With 64 cells on each side, the width at the narrowing came out between 0.7 and 1.6 mm. With 128 cells it was between 1.1 and 1.4 mm, and with 256 cells between 1.1 and 1.3 mm. The true width is 1.2 mm. In a further test with 64 cells and 100 random placements, the narrowing disappeared once. The model is two-dimensional and knows the true shape, so we expect a field that is fitted to images to do worse.

A fine grid is also not sufficient. It allows the field to contain the narrowing. Whether the field finds it depends on the images.

**To remember.** Convert the finest wave or grid cell of a method into millimetres and compare it with the smallest diameter you need. If the cell is as wide as the narrowing, the measured width depends on where the vessel happens to lie in the grid.

### Evidence for the choice of the encoding

NAF introduced the hash encoding for X-ray images. It was tested on simulated images of four regions of the body, with 50 views over 180 degrees [Zha et al. 2022, Section 3.1 Experimental settings, ‘Data’], and on a silicone model of an aorta on a real C-arm [Zha et al. 2022, Section 3.1 Experimental settings, ‘Data’]. In all five cases it agreed better with the reference than an earlier field with waves, and it was about three times faster [Zha et al. 2022, Section 3.2 Results, ‘Time’]. This does not show that the encoding is the reason. The two networks also differ in size, four layers against six, and 32 channels against 256 [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Attenuation coefficient prediction’]. With two changes at once, neither can be credited alone.

A cleaner test comes from NeCA (2024), which reconstructs coronary arteries from two simulated views (§3). Its authors replaced the hash encoding by waves and kept the same geometry [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions]. With waves, the method reconstructed no vessel in any case within 5,000 steps [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions]. The limit on the steps belongs to the result. NeRF-CA (§5) uses waves and does reconstruct coronary arteries, but it runs for 5.5 hours [Maas et al. 2024, V-E Ablation Studies]. This time cannot be attributed to the waves, because the method also fits a background and ten phases of the heartbeat. The test of NeCA therefore supports grids as the faster choice for two views of a still tree. It does not show that waves cannot describe a coronary artery.

**To remember.** Before you credit an encoding with an improvement, look for a test that exchanges the encoding and nothing else. Note also after how many steps the fits were stopped.

#### Hash tables and factorised grids (research level)

**Shared entries.** In the hash encoding every grid point is assigned to an entry of a table by a fixed scrambling function. Coarse grids have fewer points than the table has entries, so each point has its own [Müller et al. 2022, 3. Multiresolution Hash Encoding]. In fine grids several distant points share an entry, and nothing in the method detects this [Müller et al. 2022, 3. Multiresolution Hash Encoding]. A typical table has $2^{14}$ to $2^{24}$ entries. With $2^{19}$, the points of a grid with 64 cells on each side all have their own entry, while about 32 points share one at 256 cells.

> **Calculation.** Grid points and entries of a hash table: Table: 2¹⁹ = 524,288 entries; 64 cells on each side: 65³ = 274,625 points, each with its own entry; 128 cells on each side: 129³ = 2,146,689 points, about 4 for each entry; 256 cells on each side: 257³ = 16,974,593 points, about 32 for each entry

Two properties limit the damage. Points that collide in one grid are unlikely to collide in all grids at once [Müller et al. 2022, 3. Multiresolution Hash Encoding, ‘Implicit hash collision resolution’], so the network can tell them apart. And if points with different importance share an entry, the more important one determines its value [Müller et al. 2022, 3. Multiresolution Hash Encoding, ‘Implicit hash collision resolution’]. A coronary tree fills a small part of the volume, so most of the points that share an entry with a vessel lie in empty space or in uniform tissue. This argument suits angiograms, but we found no study that measured the effect of collisions on coronary arteries. For surfaces of other objects, the authors of the encoding report a visible roughness that they attribute to collisions [Müller et al. 2022, Figure 7]. A rough wall would matter for a diameter.

**Factorised grids.** TensoRF (2022) stores a grid as a sum of products of planes and lines in place of all its points (Chen et al. 2022). NerT-CA (§5) uses this form for the still background, with 48 grid points on each side and three products for each axis. By our count this takes 21,168 numbers in place of 110,592. The saving is a preference at the same time. A sum of a few products can describe smooth and extended structures, and it describes thin oblique vessels badly. In this method that is intended, because the vessels should not enter the background.

> **Calculation.** Numbers in the factorised grid of NerT-CA: 3 axes × 3 products × (48 + 48²) = 21,168; Full grid: 48³ = 110,592, or 5.2 times as many

**To remember.** Treat every compressed encoding as a preference. Ask which structures it describes with few numbers and whether a thin, oblique vessel is one of them.

## 3. Two coronary views

**In short.** Two methods fit a field to two simulated images of a still coronary tree. The first, NeCA, is nearly perfect with views at 90 degrees and much worse at the angles that are usual in the clinic. The second, NeCA++, adds two preferences and remains good down to 28 degrees, by the tests of its own authors. Whether fitted fields or trained networks overlap better with the true volume depends on the method and its preferences. At the narrowest angle of one study, the trained network had the better mean score for connection in all three collections, but it was scored on few trees.

With two views, most of the volume is not determined, and a field has only its built-in preferences to fill it. This section examines how far these preferences reach for a coronary tree without background and without motion, which is the easiest version of the problem.

### Two methods and their preferences

**NeCA** (2024) uses a hash encoding, a network of eight layers [Wang et al. 2024 (NeCA), 2.2. Proposed Model, ‘2.2.3. Residual MLP’], and the squared error of the two images. It receives images that contain only the artery. All background is absent, and the attenuation of the artery is the same everywhere, with the value 1 [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions]. Its last layer is a sigmoid, which restricts the field to values between 0 and 1. The preferences are therefore few: an attenuation that is never negative and never above that of the vessel, and whatever the encoding makes easy.

**NeCA++** (preprint, 2026) keeps this structure and adds three elements (Meng et al. 2026). A first stage with coarse grids finds the region that contains vessels [Meng et al. 2026, Section 2.2 Multi-stage Optimisation of Hash Encoding], and a second stage works only there with finer grids. A second term penalises values between 0 and 1, so that every point becomes clearly vessel or clearly background. A third term penalises changes of the attenuation along the direction of the rays. The authors introduce it because the images cannot enforce the correct shape along the beam [Meng et al. 2026, Section 2.3 Vessel-specific Structural Regularisation]. This is the loss of §1: the images say nothing about the distribution along a ray, and the added term says what to prefer there.

Which element helps was tested by removing one at a time and averaging over three collections of cases. For the widest of the three narrower settings, the overlap with the true volume, measured by the Dice score (see Lecture 3), falls from 0.94 to 0.50 without the term along the rays [Meng et al. 2026, Table 2]. This is even lower than the 0.59 of plain NeCA. Without the preference for clear values it falls only to 0.93. The two stages mainly shorten the fit, from 632 to 58 seconds [Meng et al. 2026, Section 3.3 Ablation Study]. The gain therefore depends mainly on one preference about the direction in which the images are blind. The other two elements were removed one at a time and never together, so this preference was not tested by itself.

**To remember.** Look for the test in which each added preference is removed. It shows how much of the result depends on this preference and not on the images alone.

### Scores at four angles

The authors of NeCA++ compared the methods with views at four angles, which they chose following clinical protocols, together with a right angle [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Datasets and Angle Configuration’]. By our calculation from the stated directions, the angles are 90, 63, 48, and 28 degrees for the right coronary artery and 90, 73, 48, and 31 degrees for the left one. The images are simulated from artery trees of three collections. Two of them, ImageCAS and ASOCA, come from CT scans of patients (see Lecture 3), and the third is artificial. The table gives the mean Dice scores for the first, ImageCAS, with 40 cases.

> **Calculation.** Angles between the two views: Beam directions as in Lecture 1 §3, for the right coronary artery; LAO 40, CAU 20 and CRA 30: arccos 0.452 = 63 degrees; LAO 40 and CRA 30: arccos 0.663 = 48 degrees; LAO 40 and LAO 20, CRA 20: arccos 0.883 = 28 degrees; Left coronary artery: 73, 48, and 31 degrees

| Method | How it obtains the 3D shape               |  90° | 63° or 73° |  48° | 28° or 31° |
|:-------|:------------------------------------------|-----:|-----------:|-----:|-----------:|
| NeCA   | fitted to the patient                     | 0.97 |       0.57 | 0.69 |       0.57 |
| NeCA++ | fitted, with added preferences            | 0.91 |       0.92 | 0.84 |       0.78 |
| DeepCA | trained on other patients (see Lecture 4) | 0.58 |       0.59 | 0.59 |       0.63 |

DeepCA was run on right arteries only, so for this method the second column means 63 degrees and the last one 28 degrees. The paper contains a third fitted field, NerT-CA, a method for moving arteries and at least three views (§5). With two views of a still tree it reached Dice scores of only 0.45 to 0.58 on ImageCAS [Meng et al. 2026, Table 1], and it was hardly better at 90 degrees than at 63 or 73.

NeCA falls from 0.97 at 90 degrees to between 0.57 and 0.69 at the narrower angles [Meng et al. 2026, Table 1]. NeCA++ falls much less. A result with views at 90 degrees thus says little about the clinic, where such pairs are generally not taken [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions], as the authors of NeCA state themselves.

The cause of the fall is not known. The authors of NeCA attribute the better result at 90 degrees to more coverage and less overlap in the images [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions], but report no test of this. It is also tempting to explain the fall by geometry, since the depth error of a point grows as the angle shrinks (see Lecture 2 §2). The numbers contradict this explanation. If the angle alone decided, NeCA would be better at 63 or 73 degrees than at 48. It is worse, and in all three collections. The table mixes left and right arteries in some rows, but the third collection contains right arteries only and shows the same order. One possibility is that the pair at 90 degrees lies along the axes of the voxel grid, which might suit the method. Nobody has tested this in the papers read here.

Three conditions limit the comparison. The authors of NeCA++ ran all methods themselves, and their choice of settings may favour their own. All images are simulated, without background, motion, or errors of the geometry. DeepCA was scored on a quarter of the right arteries only [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’], whereas the fitted fields were scored on all cases.

A fourth condition concerns the size of the voxels.

The volumes have 80 voxels on each side [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’]. If they cover 100 mm, which lies within the 90 to 105 mm that DeepCA states for its volumes (see Lecture 4 §6), a voxel measures 1.25 mm, and the narrowing of 1.2 mm is about one voxel wide. The error of 0.15 mm, which can move a pressure ratio across the treatment threshold (see Lecture 1), is about a tenth of a voxel. A Dice score on this grid cannot show whether the narrowing has the right diameter.

> **Calculation.** Size of a voxel on the grid of NeCA++: Assumed field: 100 mm on each side, because the paper does not state it; 100 ÷ 80 = 1.25 mm, and the narrowing is 1.2 ÷ 1.25 = 0.96 voxels wide; An error of 0.15 mm is 0.15 ÷ 1.25 = 0.12 voxels

The authors point out themselves that the coarse grid may have improved the scores [Meng et al. 2026, Section 3.2 Results]. When its results were enlarged and compared with true volumes of 256 voxels on each side, NeCA++ reached 0.71 on ImageCAS and 0.78 on a second collection [Meng et al. 2026, Section 3.2 Results]. The angle for these two values is not stated.

The other two collections

Two more collections were scored at the same settings: ASOCA, with 40 cases, and 100 artificial right arteries [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Datasets and Angle Configuration’]. The table gives the Dice scores [Meng et al. 2026, Table 1].

| Collection | Method |   90° | 63° or 73° |   48° | 28° or 31° |
|:-----------|:-------|------:|-----------:|------:|-----------:|
| ASOCA      | NeCA   | 0.995 |      0.618 | 0.773 |      0.698 |
| ASOCA      | NeCA++ | 0.992 |      0.986 | 0.941 |      0.932 |
| ASOCA      | DeepCA | 0.736 |      0.734 | 0.762 |      0.756 |
| Artificial | NeCA   | 0.990 |      0.582 | 0.735 |      0.642 |
| Artificial | NeCA++ | 0.993 |      0.930 | 0.914 |      0.880 |
| Artificial | DeepCA | 0.560 |      0.660 | 0.755 |      0.718 |

NeCA is lowest at the second setting in both collections. DeepCA has no consistent dependence on the angle.

**To remember.** Check whether an unexpected order of scores returns in other collections. Here it does, so chance in one collection is an unlikely explanation.

**To remember.** A fall of a score with the angle is an observation and not an explanation. Before you accept a cause, check whether it predicts the order of all values.

### Fitted field or trained network

A trained network brings knowledge about arteries in general, and a fitted field agrees closely with the images of the patient. One would expect the network to keep the tree connected and the field to place the vessels more accurately. The usual pair of measures separates the two properties. The Dice score measures the overlap of the volumes. The centreline Dice score (clDice) measures how much of the centrelines is covered, and it reacts to missing or false pieces of the tree (see Lecture 3).

The paper on NeCA supports the expectation. It compares the method with a trained U-Net that completes a back projection, on 67 right coronary arteries and 79 LADs [Wang et al. 2024 (NeCA), 2.1. Dataset], with two simulated views at angles that imitate those of the clinic [Wang et al. 2024 (NeCA), 2.1. Dataset]. The table with these angles was missing in the text that we read. For the right arteries NeCA had the better Dice score by 6%, and the U-Net the better clDice by 10% [Wang et al. 2024 (NeCA), 3.1. Quantitative Results, ‘Performance over Six Metrics’], both as relative differences. For the LAD the differences were 13% and again 10% [Wang et al. 2024 (NeCA), 3.1. Quantitative Results, ‘Performance over Six Metrics’]. The two values for clDice are identical in the paper, which may be an error (§9). The pictures do not fully agree with this measure: among five LADs shown, the U-Net missed branches and lost the connection [Wang et al. 2024 (NeCA), 3.2. Qualitative Results, ‘3D Reconstruction Results’] in some places. The results of NeCA were scored after very small loose pieces had been removed [Wang et al. 2024 (NeCA), 2.5. Evaluation Metrics].

The paper on NeCA++ does not support the first half of the expectation. Away from 90 degrees there are nine comparisons between plain NeCA and the trained DeepCA, from three collections and three angles. NeCA had the better Dice score in two of them and the better clDice in none. The advantage of the field in overlap, reported in the first paper, therefore does not return. NerT-CA had a better Dice score than DeepCA in one of twelve comparisons. With the added preferences the picture changes again. NeCA++ had the better Dice score in all twelve comparisons. DeepCA had the better mean clDice in six of the twelve, among them all three at the narrowest angle. On ImageCAS at 28 or 31 degrees, for example, clDice was 0.90 for DeepCA [Meng et al. 2026, Table 1] and 0.75 for NeCA++ [Meng et al. 2026, Table 1].

> **Calculation.** Counts over three collections and four settings: NeCA++ against DeepCA: higher Dice in 12 of 12; DeepCA against NeCA++: higher clDice in 6 of 12, at the smallest angle in 3 of 3; NeCA against DeepCA without the setting of 90 degrees: higher Dice in 2 of 9, higher clDice in 0 of 9; NerT-CA against DeepCA: higher Dice in 1 of 12, higher clDice in 0 of 12; Right trees on which DeepCA was scored: a quarter of at most 40 is at most 10 for ImageCAS and for ASOCA, and a quarter of 100 is 25 for the artificial collection

Taken together, the two papers allow a limited conclusion. Overlap does not separate the two approaches, since its winner changes with the preferences of the field and with the compared network. The mean score for connection points in one direction. It favours the trained network in the paper on NeCA, at angles that we do not know, and in the paper on NeCA++ at the narrowest angle, there against all three fitted fields and in all three collections.

The result of the second paper rests on few trees. ImageCAS and ASOCA have 40 cases each, with left and right arteries, and DeepCA was scored on a quarter of the right ones, which is at most ten trees for each collection. For the artificial collection it is at most 25. NeCA++ was scored on all cases, including the left arteries with their other angles, so only the artificial collection compares arteries of the same kind. DeepCA had also been adapted to the other three quarters of the data and had therefore seen trees from the same sources. Finally, the papers on NeCA and NeCA++ name the same [Wang et al. 2024 (NeCA), Funding] grant number [Meng et al. 2026, Section 4 Conclusion, ‘Acknowledgements’], so they may not be two independent tests.

The direction agrees with the principle: a branch that is not visible as a separate vessel in either view can be completed only by knowledge about arteries. Such a completion may be typical and still be wrong for the patient, and neither measure shows this for a single branch.

The cost for each patient differs as well, because a field is fitted again every time. The Research part of Lecture 4 §2 compares the times for CT of the knee, and Lecture 6 §7 compares the times of several fits.

**To remember.** If you need a connected tree from narrow angles, consider a trained network, provided that it was trained on similar cases, and check its branches in the images. Consider a fitted field if no such cases are available, and ask which preferences were added. In both cases, count the trees on which a comparison rests.

### Places that the images leave open

Lecture 4 closed with an open question: where did the images determine the result, and where did the training cases? A fitted field has no training cases, so the question becomes simpler. Where did the images determine the result, and where did the preferences?

One test follows from the fit itself. It can be repeated from other random starting values, or with another weight for an added preference. Places where all fits agree are supported by the images or by a preference that all fits share. Places where they differ are open. The test finds only part of the open places, because every network prefers smooth functions and every repetition has this preference in common.

Suppose that ten fits to the two views show the narrowing with diameters between 1.1 and 1.3 mm. This agreement would not prove the diameter. If all ten fits use grid cells of 1.6 mm, they share the same limit. The spread becomes informative only if the encoding could have shown a different diameter.

We found no study in the papers read here that carried out this test for coronary fields. Lecture 7 §6 discusses methods that produce several solutions on purpose, and how their disagreement can be checked.

**To remember.** Repeat a fit with other starting values and other weights. Disagreement marks places that the images leave open, whereas agreement may only show a common preference.

#### The two added terms (research level)

For values $\sigma$ of the field between 0 and 1 at $N$ points (not the density of §1), the preference for clear values is

$$
L_{\text{bin}} = \frac1N\sum_i \sigma_i\,(1-\sigma_i).
$$

It is zero for 0 and 1 and largest at 0.5. Its derivative with respect to $\sigma_i$ is proportional to $1-2\sigma_i$. A value below 0.5 is therefore pushed towards 0 and a value above it towards 1. The term strengthens the present state and does not know which side is correct. This explains why it made the result worse when it was used without the term along the rays [Meng et al. 2026, Section 3.3 Ablation Study]: it also makes false structures definite.

The term along the rays is printed as the sum of the derivatives of $\sigma$ in the direction of each ray, without absolute values or squares [Meng et al. 2026, Section 2.3 Vessel-specific Structural Regularisation]. Read literally, such a sum would be almost zero for every field, because the rises and the falls along a ray cancel, and only the difference between its two ends remains. We therefore assume that the program uses the size of the derivatives, as the total variation of Lecture 2 §7 does. The preprint does not say so.

With the size of the derivatives, the term favours few changes along each ray, that is, one compact piece over several scattered ones. For a single vessel this is reasonable. If two vessels lie behind each other, it may favour merging them, and we found no test of this case.

**To remember.** Ask of every added term in which direction it pushes a wrong value. A term that only makes values definite makes errors definite as well.

## 4. Still background and moving vessels

**In short.** An X-ray image of the heart adds the ribs, the spine, and the lungs to the contrast-filled arteries. Methods for real images therefore describe the attenuation as a sum of a still part and a moving part. The images determine only the sum, so a further rule has to decide which part receives what. A gate, a learned number at each point, directs the correction to one part. It was developed and tested for arteries of the brain, on images from which the bones had been subtracted. The methods for coronary arteries use other rules.

The methods of §3 received images of the artery alone. In a coronary angiogram the artery lies in front of the spine or the ribs, and its signal is often smaller than theirs. Subtraction of an image without contrast agent, which removes the background in the brain, suits vessels that do not move much [Maas et al. 2024, III-B Neural Radiance Fields], and the coronary arteries do (see Lecture 1 §4). The separation then has to take place inside the reconstruction.

### A sum of two parts

The idea uses a visible difference: the coronary arteries move with every heartbeat, whereas the ribs and the spine hardly do. The field is written as

$$
\mu(\mathbf x, t) = \mu_{\text{still}}(\mathbf x) + \mu_{\text{moving}}(\mathbf x, t),
$$

where only the second part depends on the time $t$. Both parts are networks, and they are fitted together to all images. In the ideal result the first part contains the bones and the second the arteries, and the second alone can be shown to the cardiologist.

The formula does not lead to this result by itself. A rib can be stored in the still part. It can equally be stored in the moving part, as a structure that happens to be the same at all times. Every mixture of the two gives the same sum, and thus the same images. The data term cannot distinguish them.

Fitting makes the ambiguity worse. If a pixel is wrong, the correction is passed to both parts in equal shares, because each enters the sum with the factor 1. The authors of a method for the brain, called VPAL, describe the consequence: points of the still background constantly change the moving part [Liu et al. 2024a, Section 3.2 Vessel Probability Guided Attenuation Learning, ‘3.2.1 Naive Solution’]. In their case the bones were already gone. The method is fitted to subtracted images, in which bones and muscles have been removed [Liu et al. 2024a, Section 3.1 DSA Imaging and Reconstruction, ‘3.1.1 DSA Imaging Process’], and we take the still background to be what the subtraction left. The transfer to coronary angiograms is ours: we expect the same effect to be stronger there, because the moving part could take up the ribs and the spine.

**To remember.** A sum of two parts is not yet a separation. Ask which additional rule decides where a structure is stored, because the images do not decide it.

### A gate for the errors

VPAL replaces the plain sum by a weighted one. A third small network returns a number $p(\mathbf x)$ between 0 and 1 for each point, which the authors call the vessel probability. The attenuation becomes

$$
\mu(\mathbf x, t) = \bigl(1-p(\mathbf x)\bigr)\,\mu_{\text{still}}(\mathbf x) + p(\mathbf x)\,\mu_{\text{moving}}(\mathbf x, t).
$$

The number acts as a gate. If a point is wrong, the share $1-p$ of the correction goes to the still part and the share $p$ to the moving part [Liu et al. 2024a, Section 3.2 Vessel Probability Guided Attenuation Learning, ‘3.2.2 Vessel Probability Fie…]. Where $p$ is near 0, an error corrects almost only the still part. Where it is near 1, it corrects almost only the moving part.

The gate itself is learned from the same images, so it needs a preference too. The method adds the mean of $p$ as a penalty, which drives it towards zero [Liu et al. 2024a, Section 3.3 Model Optimization, ‘3.3.3 Vessel Probability Regularization’]. A point counts as background unless the change over time demands otherwise. In a test of its authors on 15 patients with 40 views, the mean distance between the reconstructed and the reference surface was 3.0 mm with the plain sum and 1.4 mm with the gate [Liu et al. 2024a, Table 8]. The plain sum varied much more between the patients, with a standard deviation of 2.5 mm against 0.2 mm, so a few poor cases may have raised its mean.

This result comes from subtracted images of the brain, so it does not show that the gate can separate bones. A second assumption does not hold for the heart either. The gate depends on the position and not on the time. In the brain that is natural, because the vessels stay in place and only the contrast agent moves [Liu et al. 2024a, Section 3.2 Vessel Probability Guided Attenuation Learning, ‘3.2.2 Vessel Probability Fie…]. A coronary artery changes its place.

Assume that the healthy vessel, 3.0 mm wide, moves sideways by 9.6 mm during a heartbeat, the mean movement measured at one point of the LAD (see Lecture 1 §7). It crosses a strip of 12.6 mm, more than four times its own width. A gate without time has to be open in the whole strip, although most of the strip is background at any moment (Figure 3).

> **Calculation.** Region that the moving vessel crosses: Assumed: the vessel of 3.0 mm moves sideways by 9.6 mm along a straight line; 9.6 + 3.0 = 12.6 mm, or 4.2 times its width

**Figure 3.** The gate decides which part of the field learns from an error. The upper drawing shows an invented attenuation along a line across the chest, with a rib that is still and a coronary vessel that moves. The bars below show where each part is corrected, with the plain sum and with the gate. *Try:* move the vessel through the heartbeat. The open part of the gate stays as wide as the whole path of the vessel. *Simplified:* one dimension, invented heights, and an ideal gate that is exactly 0 or 1. The rib is our transfer to the heart. The gate comes from a method for subtracted images of the brain, and its authors tested it neither with bones nor on coronary arteries.

The authors of VPAL regard coronary images as outside the scope of their method, because of the few views and the motion of the heart [Liu et al. 2024a, Section 5.1 Clinical Validation and Evaluation Limitations]. We use the gate here because it shows the principle most clearly.

**To remember.** A gate directs each correction to one part of the field. Before you rely on it in coronary images, check whether it was tested with bones in the image and whether it can follow a vessel that changes its place.

### Rules in the coronary methods

The methods for coronary arteries keep the plain sum and add other rules. **NeRF-CA** (2024) uses three of them (Maas et al. 2024). The first states that a point belongs to the still or to the moving part, and never to both [Maas et al. 2024, IV-D Dynamic Reconstruction Components], and it penalises mixtures. The second favours a moving part in which only few points attenuate [Maas et al. 2024, IV-D Dynamic Reconstruction Components]. The third changes the choice of the rays. Pixels whose brightness varies strongly during the film [Maas et al. 2024, IV-D Dynamic Reconstruction Components] are used more often, since the artery covers only few pixels and would otherwise be missed. This third rule had a large effect. With four simulated views of one of the two digital phantoms (§5), the score was near zero without it [Maas et al. 2024, V-E Ablation Studies]. For the other phantom the gain was slight [Maas et al. 2024, V-E Ablation Studies].

**NerT-CA** (2025, preprint, from the same group) objects that a strict choice between the parts can lead to missing vessels [Maas et al. 2025, Section 2.2 Low-rank and Sparse Decomposition]. It permits both parts at the same point and makes them different in kind. The still part is a factorised grid that describes smooth, extended structures well and thin, oblique vessels badly (§2). The moving part is a network that is expected to be empty in most places, and a penalty removes attenuation close to the X-ray source. A thin artery fits badly into the first and should therefore appear in the second.

All these rules equate motion with vessel. The authors of NeRF-CA note that the heart and the ribs move too [Maas et al. 2024, IV-D Dynamic Reconstruction Components]. The edge of the heart then has the same claim to the moving part as the artery, and only the preference for few and thin structures keeps it out.

**To remember.** Examine the moving part alone. Bones or the edge of the heart in it show that the rule failed, and gaps in an artery show that a piece was stored in the still part.

## 5. The beating heart

**In short.** A field can receive the phase of the heartbeat as an additional input, so that one fit uses all images of all views. Two methods do this with three to nine views. On two digital phantoms the newer one reached Dice scores of 0.75 to 0.90 and took about 40 minutes. The scores compare projected images and not 3D shapes, the phantoms do not breathe, and their heartbeat is the same in all views. The results show that the principle works, and nothing yet about patients.

A film from one direction shows many images, but only one or a few for each moment of the heartbeat. Lecture 2 §3 discussed why images of different moments cannot simply be combined. A field that depends on time offers a way to use all of them, provided that the times of different films can be compared.

### Heart phase in place of time

The electrocardiogram assigns every image to a phase of the heartbeat (see Lecture 1 §7). NeRF-CA divides the heartbeat into equal parts, ten in its tests, and gives each part a learned list of numbers. The moving part of the field receives the position and the list of the present phase [Maas et al. 2024, IV-C Static and Dynamic Scene Decomposition]. All images with phase 3, from whatever direction, then inform the same shape. The use of the phase in place of the running time is what makes views that were taken one after the other comparable [Maas et al. 2024, IV-C Static and Dynamic Scene Decomposition].

The gain is distributed unevenly. In the clinic two to four views for each patient [Maas et al. 2024, II-A X-ray Coronary Angiography] are usual, by the account of the same authors. With four views and ten phases there are 40 images, if each film contributes one heartbeat. The still background is seen in all 40. The artery at one phase is seen in four of them. For the artery the problem therefore remains a reconstruction from very few views. What connects the phases is only that one network describes them all, and the lists of the phases are learned separately. The paper names no rule that makes neighbouring phases similar.

> **Calculation.** Images for each part of the field: 4 views × 10 heart phases = 40 images; Still part: seen in all 40 images, from 4 directions; Moving part at one heart phase: seen in 4 images

Two conditions have to hold. The heart must have the same shape at the same phase in every beat, and nothing else may move. Breathing violates the second condition, and it is usually not recorded [Maas et al. 2024, II-A X-ray Coronary Angiography]. In the measurements cited in Lecture 1 it moved a point of the LAD by more than 5 mm, several times the width of our narrowing.

**To remember.** Count the images that show the artery at one phase, and not all images of the films. This number decides how well the moving part is determined.

### Results on two digital phantoms

NeRF-CA and NerT-CA were tested on the same two objects, both a left coronary artery at ten phases (Maas et al. 2024) (Maas et al. 2025). XCAT is a mathematical model of the body with a detailed tree. MAGIX is a series of CT images of one person, with coarser voxels and a tree without fine branches [Maas et al. 2024, V-A Datasets]. In both, the arteries were given a uniform attenuation, and the X-ray images were computed. We therefore call both digital phantoms. The angiograms imitate a machine with one arm, and the fields were fitted to three, four, or nine views.

| Object              | Method  | 3 views | 4 views | 9 views |
|:--------------------|:--------|--------:|--------:|--------:|
| XCAT, detailed tree | NeRF-CA |    0.41 |    0.76 |    0.74 |
| XCAT, detailed tree | NerT-CA |    0.75 |    0.84 |    0.87 |
| MAGIX, coarse tree  | NeRF-CA |    0.82 |    0.81 |    0.90 |
| MAGIX, coarse tree  | NerT-CA |    0.88 |    0.90 |    0.90 |

NerT-CA reached the same or a higher Dice score in every column [Maas et al. 2025, Section 4 Results and Discussion], with the largest difference for three views of the detailed tree. In PSNR, a score for the whole image, NeRF-CA was better in two of the six settings. NerT-CA also needed 37 minutes in place of about six hours [Maas et al. 2025, Section 4 Results and Discussion]. The authors of NerT-CA ran both methods.

SAX-NeRF, a method for still objects and many views, scored 0.00 throughout. The authors give as the reason that the background disturbed the reconstruction [Maas et al. 2025, Section 4 Results and Discussion]. The way of scoring may also contribute to this value. For the methods without a separation, the score was computed from the whole attenuation, and for NeRF-CA and NerT-CA from the moving part alone [Maas et al. 2025, Section 3 Experimental Setup], so bones can count as false vessels in the former, and in the latter only if they were stored in the moving part. Two other methods without a separation, which describe the volume by Gaussians (see Lecture 6), reached up to 0.49 [Maas et al. 2025, Table 1] with nine views of the detailed object. The Dice scores show that these methods did not isolate the vessels, and not how well they describe the whole volume.

Four limits belong to these numbers.

- There are only two objects, so the scores say nothing about the variation between patients.
- The Dice scores were computed on projected images from four other directions [Maas et al. 2025, Section 3 Experimental Setup] and not in 3D. A branch at the wrong depth along such a direction does not lower the score of that image.
- The phantoms contain no breathing, no uneven contrast agent, and no differences of the heartbeat between the views [Maas et al. 2024, V-A Datasets]. The authors excluded them on purpose, to study the few views and the motion of the heart alone.
- For the test with three views, the view with the most overlap was left out [Maas et al. 2025, Section 3 Experimental Setup]. In the clinic nobody can guarantee three favourable views.

One detail of the first study deserves attention. On the coarse object, a simpler version of NeRF-CA, which fits every phase separately as a still object [Maas et al. 2024, V-D Comparison to Existing Methods], was slightly better than the full method [Maas et al. 2024, V-E Ablation Studies]. On the detailed object it failed [Maas et al. 2024, V-D Comparison to Existing Methods] with four and nine views, whereas with many views all versions performed well [Maas et al. 2024, V-E Ablation Studies]. The simpler version lacks several things at once: the separation, the common fit of all phases, the added terms for the moving part, and the preference for pixels that vary strongly. This comparison alone therefore does not show which of them helped on the detailed object. The separate test in §4 shows only that, with four views, the full method depends strongly on the choice of the pixels. Two objects also cannot show which of them resembles a patient more closely.

The only results with real angiograms of patients in this lecture concern the brain, where the vessels stay in place.

Results with patients: arteries of the brain

In the brain, the C-arm can rotate around the patient while the contrast agent flows, and the bones can be subtracted. A film then contains many views of a vessel tree that does not move. What changes is the filling of the vessels. Two methods fit a field to a small part of such a film.

**TiAVox** (preprint, 2023) was fitted to the images of eight patients [Zhou et al. 2023, Section 3.1 Data and experiment setting]. Each film has 133 views. With 30 of them, the images computed for other directions agreed better with the measured ones than those of NAF, with a PSNR of 31.2 against 26.8 decibels [Zhou et al. 2023, Table 2]. This is a comparison of images. The authors made no comparison of numbers in 3D for the patients, because their result and the reference did not align precisely [Zhou et al. 2023, Section 3.1 Data and experiment setting].

**VPAL** (2024), the method with the gate, was tested on 30 patients from two hospitals [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’]. With 30 views, the mean distance between its vessel surface and the reference was 1.3 mm in the 15 patients of the first hospital, against 2.0 mm for TiAVox [Liu et al. 2024a, Table 4].

The reference needs care. It is the reconstruction by the scanner from all 133 views, which the authors call not fully accurate [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’]. It is shifted against the reconstructions, and its intensity is about four times as high [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.4 Evaluation Metrics’], by the authors’ own account. They therefore moved each surface onto the reference before they measured the distance. An error of position common to the whole tree is removed by this step and does not appear in the result.

**To remember.** Do not transfer these results to the coronary arteries. They rest on 30 or more views of vessels that stay in place, and the distances were measured after an alignment with an imperfect reference.

**To remember.** Read these scores as evidence that a field with heart phases can work under ideal conditions. Before a use in patients, ask for tests with breathing, with real C-arm geometry, and with a comparison in 3D.

## 6. Summary

**In short.** A neural field is a function fitted to the images of one patient. For X-ray images its rule is a plain sum, which is easy to fit and blind along the ray. With two coronary views the added preferences decide much of the result, and all coronary scores of this lecture come from simulated images.

- **A fit needs no training cases.** It uses the measured images in every step. It assumes a known geometry, one common shape, and a pixel that is a sum along its ray.
- **The order along a ray is lost.** In a photograph, exchanging the narrowing and a dark vessel halves the brightness of the narrowing. The X-ray signal is 0.93 in both orders.
- **The encoding limits the detail.** For a narrowing of 1.2 mm in a field of 100 mm, 64 grid cells on each side are too coarse for a reliable width, and 128 give cells smaller than the narrowing. A strongly blurred narrowing can look too narrow or interrupted with one fixed threshold, and it looks too wide at half of its own peak. One clean test favours grids over waves for two coronary views, within 5,000 steps.
- **A result at 90 degrees does not carry over to narrower angles.** NeCA falls from a Dice score of 0.97 to between 0.57 and 0.69 at narrower angles. The cause is not known. NeCA++ stays between 0.78 and 0.92 on the same cases, mainly through a preference along the rays.
- **Overlap does not separate fitted fields from trained networks.** The better one changes with the added preferences and with the compared network. At the narrowest angle of one study the trained network had the better mean score for connection in all three collections. In two of them it was scored on at most ten trees.
- **Still background and moving vessels** are fitted as a sum. The images do not determine the two parts, so each method adds a rule. The gate was tested only on subtracted images of the brain, without bones and without movement of the vessels.
- **The beating heart** can be fitted with the phase of the heartbeat as an input. The evidence consists of two digital phantoms without breathing, scored on projected images.

**To remember.** Before you trust a fitted field, ask for four facts: the angle between the views, the size of the smallest cell in millimetres, the added preferences, and whether the test contained motion, background, and errors of the geometry.

## 7. Open questions

**In short.** It is open why the fields fail at narrow angles, how they behave with real angiograms and an inexact geometry, whether they can measure a diameter, and how they could show which places the images leave open.

**The reason for the fall.** The explanation by the authors of NeCA, less coverage and more overlap, has not been tested, and NeCA is worse at 63 or 73 degrees than at 48 in all three collections. A test with the same trees and many directions, including pairs at 90 degrees that do not lie along the axes of the grid, would show whether the angle, the direction, or the overlap in the images is decisive.

**Real angiograms of the heart.** We found no fitted neural field that was compared with a true 3D shape on real coronary angiograms. Such a test needs a reference from another source, and the breathing, the uneven contrast agent, and the background would all be present at once.

**An inexact geometry.** The methods assume that the position of the C-arm is known. The geometry could be fitted together with the field. With two views, some errors of the geometry leave no trace in the images, so it has to be tested what such a joint fit can correct.

**Diameters.** The published scores describe whole trees on coarse grids. The error of the narrowest diameter, on a grid fine enough to contain it, is not reported in the papers on coronary fields read here.

**A map of open places.** Repeated fits could show where the images do not determine the result. It is unknown how much of the uncertainty they miss because all repetitions share the same preferences.

**To remember.** Most of these questions can be tested with simulated images before patients are needed. A new study with the direction of the views, the geometry, or the diameter as its variable would add more than another comparison of average scores.

## 8. Check yourself

**In short.** The questions ask you to explain, to estimate, to find a fault, and to decide. Questions 1, 2, and 9 can be answered from the short summaries alone.

**Explain**

1.  Why does a photograph show which of two objects is nearer, while an X-ray image does not?
2.  A field is fitted to one patient. What does it use in place of training cases, and what does it have to assume?
3.  Why does a plain network without a position encoding give an unreliable width at a narrowing?

**Estimate**

4.  Two vessels lie on one ray, one 1.6 mm and one 2.9 mm wide. Use the attenuation of §1, 2.21 per cm. How bright is the smaller, shining vessel in a photograph if it lies in front, and if it lies behind the dark larger one? What is the X-ray signal? Which single vessel would give the same signal?
5.  A method uses a grid with 128 cells on each side for a field of 100 mm. Can it describe a lumen of 0.6 mm reliably? How many cells would be needed for a cell of 0.15 mm?
6.  A vessel of 3.0 mm in the right coronary artery moves sideways by 26.3 mm in a heartbeat. How wide is the strip in which a gate without time has to be open?

**Diagnose**

7.  A field reproduces both images almost perfectly, and its narrowing lies at the wrong depth. How is this possible?
8.  A new encoding improves the scores. The new network also has fewer layers and is trained for twice as many steps. What can be concluded about the encoding?
9.  A method for moving coronary arteries reports a Dice score of 0.9. The score was computed on projected images of one digital phantom. Which three conclusions are not permitted?

**Decide**

10. You have two views, 30 degrees apart, and no collection of 3D trees from similar patients. Which approach do you choose, and which checks do you add?

**For the Research depth**

11. A hash table has $2^{19}$ entries. About how many points share an entry in a grid with 512 cells on each side? Why does this harm a coronary tree less than the number suggests?
12. A generative model returns side views of a chest from a single radiograph. Why is this no reconstruction in the sense of §1?
13. The preference for clear values makes a result worse when it is used alone. Explain this with its derivative.

Answers

The answers follow the order of the questions, with the section in which each is treated.

1.  In a photograph the near object blocks the light of the far one, so its contribution depends on what lies in front. If the two objects differ in colour, the image shows their order. In an X-ray image the contributions are added, and a sum does not depend on the order (§1).
2.  It uses the measured images in every step, together with preferences that are built into the network and the added terms. It assumes a known geometry, one common shape for all images, and a pixel that is a sum along its ray (Background).
3.  Such a network learns slow changes first. The narrow place is spread over a wider region with lower values. Measured at half of its own peak it looks too wide, and with a fixed threshold it can look too narrow or interrupted (§2).
4.  The optical depths are 0.35 and 0.64. In front: $1-e^{-0.35}=0.30$. Behind: 0.53 × 0.30 = 0.16. The X-ray signal is 0.99 in both orders, like that of a single vessel of 4.5 mm (§1).
5.  The cell is 0.8 mm wide and therefore wider than the lumen, so the described width depends on the position of the vessel in the grid. A cell of 0.15 mm needs 100 ÷ 0.15, or about 667 cells on each side (§2).
6.  26.3 + 3.0 = 29.3 mm, almost ten times the width of the vessel (§4).
7.  The images do not determine the depth completely. A false crossing, or an error of the geometry that shifts both rays consistently, leaves the images in agreement (Background, §1).
8.  Nothing for certain, because three things changed at once. A test is needed that exchanges the encoding alone, with the same network and the same number of steps (§2).
9.  That the 3D shape is correct to this degree, that the method works with breathing and real contrast agent, and that other patients would give similar scores (§5).
10. A fitted field, because a trained network lacks suitable cases. Add a preference along the rays, since the angle is narrow, and state it with the result. Repeat the fit with other starting values and weights, compare it with a third view if the examination contains one, and look for loose or merged branches (§3).
11. 513³ ÷ 524,288, or about 258. Most of these points lie in empty space or uniform tissue, where the corrections are small, and points that collide in one grid seldom collide in all (§2, Research).
12. The image does not determine the depth. The model took it from its training images, so the side views show a typical chest and not a measurement of this one (§1, Research).
13. The derivative is proportional to 1 − 2σ. It pushes a value above 0.5 to 1 and a value below 0.5 to 0, whether or not the value was correct. False structures become definite (§3, Research).

**To remember.** If questions 4 and 7 were difficult, return to the main calculation in §1. The loss of the order along the ray is behind most of the limits in this lecture.

**To remember.** Questions 8 and 9 concern skills that are useful for every new paper on this subject: finding what changed between two methods, and finding what a score did not measure.

## 9. Limits of the evidence

**In short.** No coronary result of this lecture comes from real angiograms. The coronary images are simulated, partly from CT scans of patients, the methods were tested by their own authors, and the most recent comparisons are preprints. The results with real angiograms concern the brain.

Five limits concern the whole lecture.

- **Simulated images.** NeCA and NeCA++ were tested on images of the artery alone. NeRF-CA and NerT-CA had a background, but only two objects.
- **Authors who test their own methods.** This holds for every comparison between methods in this lecture.
- **Two papers for one conclusion.** The comparison of fitted fields and trained networks rests on NeCA and NeCA++, which come to different results for the overlap. The first uses a U-Net and the second DeepCA. The angles of the first are not known to us, and the two papers name the same grant number (§3), so they may not be independent tests.
- **Numbers that could not be checked.** The paper on NeCA gives the same advantage of 9.57% in clDice for the right arteries and for the LAD. This may be a coincidence or an error of copying. The tables with the scores were missing in the text that we read.
- **Our own calculations.** The signals assume one energy and a chosen amount of iodine. The sizes in millimetres assume a field of 100 mm, which the papers on fitted fields do not state.

The evidence for each method

The table lists the studies on which the statements of this lecture rest, with their data and their reference.

| Study                                 | Kind                                                      | Test cases                                              | Compared with                                    |
|:--------------------------------------|:----------------------------------------------------------|:--------------------------------------------------------|:-------------------------------------------------|
| NAF (Zha et al. 2022)                 | CT, 50 views                                              | four simulated organs and one silicone aorta on a C-arm | CT volume, and the reconstruction by the scanner |
| NeCA (Wang et al. 2024 (NeCA))        | coronary, two views, artery alone                         | 67 right arteries and 79 LADs, simulated images         | true tree                                        |
| NeCA++ (Meng et al. 2026)             | coronary, two views, artery alone, preprint               | 40, 40, and 100 cases, simulated images                 | true tree                                        |
| NeRF-CA (Maas et al. 2024)            | coronary, 4 to 70 views, moving, with background          | two digital phantoms                                    | true images from other directions                |
| NerT-CA (Maas et al. 2025)            | coronary, 3 to 9 views, moving, with background, preprint | the same two phantoms                                   | true images from other directions                |
| TiAVox (Zhou et al. 2023)             | brain, 4 to 50 views, preprint                            | 8 patients                                              | measured images from other directions            |
| VPAL (Liu et al. 2024a)               | brain, subtracted images, 30 to 60 views                  | 30 patients, two hospitals                              | reconstruction by the scanner, after alignment   |
| MedNeRF (Corona-Figueroa et al. 2022) | chest and knee, generative model                          | simulated radiographs                                   | true images                                      |

**To remember.** No line of this table combines real coronary angiograms with a true 3D shape. The trees of NeCA and those of two collections of NeCA++ come from CT scans of patients, but their X-ray images were computed. A statement about accuracy with real angiograms needs evidence that these papers do not contain.

**To remember.** Use the scores of this lecture to compare ideas under equal conditions. Do not use them as the accuracy to expect in a patient.

## Further reading

- **Mildenhall et al. (2020), NeRF** (Mildenhall et al. 2020). The original paper. Its sections on rendering and on the position encoding are the basis of §1 and §2.
- **Zha et al. (2022), NAF** (Zha et al. 2022). A short and clear description of a field with a hash encoding for X-ray images.
- **Müller et al. (2022)** (Müller et al. 2022). The hash encoding, with a careful discussion of shared entries.
- **The paper on NeCA (2024)** (Wang et al. 2024 (NeCA)). Two coronary views, with an open discussion of the angles and of the comparison with a trained network.
- **Meng et al. (2026), NeCA++** (Meng et al. 2026). Read the test in which single elements are removed first.
- **Maas et al. (2024), NeRF-CA** (Maas et al. 2024). The best description of what makes coronary images difficult, including the limits of the authors’ own test.

Papers read and notes

The list names what was read beyond the works above and what it contributed.

- Tancik et al. (2020), why plain networks miss fine details (Tancik et al. 2020).
- Cai et al. (2023), SAX-NeRF, a field for X-ray images with many views (Cai et al. 2023).
- Chen et al. (2022), TensoRF, factorised grids (Chen et al. 2022).
- Maas et al. (2025), NerT-CA (Maas et al. 2025).
- Liu et al. (2024), VPAL, and Zhou et al. (2023), TiAVox, arteries of the brain (Liu et al. 2024a) (Zhou et al. 2023).
- Corona-Figueroa et al. (2022), MedNeRF (Corona-Figueroa et al. 2022).

**Read in full:** NAF, NeCA, NeCA++, NeRF-CA, and NerT-CA. Of the other papers, the passages behind the claims were read.

**A fault in one paper.** The preprint on NeCA++ prints its term along the rays without absolute values. The Research part of §3 explains why we do not take this formula literally.

**To remember.** Start with the papers on NeCA++ and NeRF-CA. The first shows what added preferences do with two views, and the second names what is still missing for real angiograms.

**To remember.** When you read a new paper on fitted fields, compare its test conditions with the table of §9 first. The conditions differ more between these papers than the methods do.

## References

- Cai et al. 2023. Structure-Aware Sparse-View X-ray 3D Reconstruction. https://arxiv.org/abs/2311.10959
- Chen et al. 2022. TensoRF: Tensorial Radiance Fields. https://arxiv.org/abs/2203.09517
- Corona-Figueroa et al. 2022. MedNeRF: Medical Neural Radiance Fields for Reconstructing 3D-aware CT-Projections from a Single X-ray. https://arxiv.org/abs/2202.01020
- Liu et al. 2024a. 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images via Vessel Probability Guided Attenuation Learning. https://arxiv.org/abs/2405.10705
- Maas et al. 2024. NeRF-CA: Dynamic Reconstruction of X-ray Coronary Angiography with Extremely Sparse-views. https://arxiv.org/abs/2408.16355
- Maas et al. 2025. NerT-CA: Efficient Dynamic Reconstruction from Sparse-view X-ray Coronary Angiography. https://arxiv.org/abs/2507.19328
- Meng et al. 2026. Multi-Stage NeRF for Efficient 3D Coronary Artery Reconstruction from Two Narrow-Angle Angiographic Projections. https://arxiv.org/abs/2609.15550
- Mildenhall et al. 2020. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. https://arxiv.org/abs/2003.08934
- Müller et al. 2022. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. https://arxiv.org/abs/2201.05989
- Tancik et al. 2020. Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains. https://arxiv.org/abs/2006.10739
- Wang et al. 2024 (NeCA). NeCA: 3D Coronary Artery Tree Reconstruction from Two 2D Projections via Neural Implicit Representation. https://doi.org/10.3390/bioengineering11121227
- Zha et al. 2022. NAF: Neural Attenuation Fields for Sparse-View CBCT Reconstruction. https://arxiv.org/abs/2209.14540
- Zhou et al. 2023. TiAVox: Time-aware Attenuation Voxels for Sparse-view 4D DSA Reconstruction. https://arxiv.org/abs/2309.02318
