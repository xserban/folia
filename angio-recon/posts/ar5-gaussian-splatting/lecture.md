# Gaussian splatting for X-ray images

Source: https://xserban.github.io/folia/angio-recon/posts/ar5-gaussian-splatting/ · Version 0.19 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Fu et al. 2024, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a vessel is described by many small blobs of attenuation, how such blobs have to be projected into an X-ray image, why good images do not prove a good volume, and what these methods have achieved for coronary arteries. This lecture builds on Lectures 1 to 3 and 5.*

## Introduction

The coronary arteries fill about 0.1% of the volume of a cardiac CT scan [Fu et al. 2024, Section 1 Introduction]. A neural field nevertheless has to be queried along the whole length of every ray, and most of the points it is asked about are empty (see Lecture 5). *Gaussian splatting* avoids this by describing the attenuation as a sum of small, soft blobs, each with its own position, size, orientation, and strength. The blobs are called *kernels*. They are placed only where something attenuates the beam, and an X-ray image is computed by projecting each of them onto the detector and adding the results. As with a neural field, everything is fitted to the images of one patient.

The method was developed for photographs, in which an object hides what lies behind it. In an X-ray image nothing is hidden, and the values along a ray are added (see Lecture 5 §1). It is therefore not enough to apply the program for photographs to X-ray images. This lecture explains which quantity has to change, shows that a model without this change can reproduce the images well while its volume is wrong, and examines what the corrected methods have achieved for coronary arteries.

**Running example.** The series follows one invented narrowing in the left anterior descending artery on the front of the heart (see Lecture 1). Its lumen, the open channel, is 3.0 mm wide and narrows to 1.2 mm over a length of 10 mm. Two views in directions 62 degrees apart show it. The source lies 765 mm from the centre of rotation, at which we place the narrowing, and 990 mm from the detector. A narrowest diameter that is measured 0.15 mm too large is enough to move the calculated pressure ratio across the threshold for treatment. In this lecture the narrowing is described by kernels, and we ask how strongly they appear in each view and which diameter can be read from them.

**Outline.** The background explains a kernel and its use for photographs. §1 turns it into a description of attenuation and shows how the diameter of a vessel is read from kernels. §2 contains the main calculation, the strength of a projected kernel, and the measurement that shows what happens if it is ignored. §3 estimates a smaller error that comes from the diverging beam. §4 explains how the kernels are fitted, and why their starting positions matter. §5 examines the case of two coronary views, and §6 vessels that fill with contrast agent and move with the heart. §7 compares kernels with the neural fields of Lecture 5.

**To remember.** Ask of every method with kernels what the strength of a kernel stands for: an attenuation in space, which is the same for all views, or a brightness in the image, which is not.

## Background: kernels and splats

**In short.** A kernel is a soft, elongated blob with a centre, three sizes, an orientation, and a strength. For photographs, thousands of such blobs are projected onto the image and drawn over one another in the order of their depth. All their properties are adjusted until the computed images agree with the real ones. Empty space costs no computation, because no blob lies there.

A volume can be stored in different ways. A voxel grid stores a value for every small cube, and a neural field stores a function in the parameters of a network. The representation of this lecture is a list of objects. It is *explicit*: each entry can be inspected, moved, copied, or deleted.

### A Gaussian kernel

A kernel has the shape of a normal distribution in three dimensions. Its value is largest at the centre and decreases smoothly in every direction. The points with the same value form an ellipsoid [Kerbl et al. 2023, 4. Differentiable 3D Gaussian Splatting]. Four properties describe it:

- the centre $\mathbf p$, a point in space
- three scales, the standard deviations along the three axes of the ellipsoid
- a rotation, stored as a quaternion, which gives the directions of these axes
- a strength, whose meaning depends on the method

The scales and the rotation are usually combined into the covariance matrix $\boldsymbol\Sigma$. A kernel with three equal scales is a ball. If one scale is larger than the two others, it has the shape of a cigar and can represent a short piece of a vessel.

**To remember.** Check whether a stated size of a kernel is a standard deviation or a diameter. We show in §1 that the two differ by a factor of about 2.5 for a vessel.

### Splats in a photograph

*3D Gaussian splatting* (2023) describes a photographed scene by many kernels, each with a colour and an *opacity*, the share of the light that it stops (Kerbl et al. 2023). The projection of a kernel onto the image is again a soft spot, an ellipse with blurred edges, and is called a *splat*. To compute a pixel, the program sorts the splats by depth [Kerbl et al. 2023, 2.3. Point-Based Rendering and Radiance Fields] and draws them over one another, so that a splat in front covers those behind it. The difference between the computed and the real image is then used to change all properties of all kernels by gradient descent, as in the fit of a neural field.

The advantage over a field is speed. A field is evaluated at many points along each ray. Splats are projected once for each image, and a pixel involves only the splats that cover it. Regions without kernels need no computation.

Two parts of this procedure are specific to photographs: the covering of one splat by another, and an opacity that belongs to the splat in the image. The next two sections replace them.

**To remember.** The gain in speed comes from the empty space that is never visited. Expect it to be large for a thin vessel tree and smaller for an object that fills the volume.

## 1. Kernels and summation

**In short.** In an X-ray image the contributions of all kernels on a ray are added. The strength of a kernel is then the attenuation at its centre, a physical property of the contrast agent at this place. A row of such kernels describes a vessel. Because a kernel has no sharp edge, the diameter of this vessel depends on the level at which its surface is drawn: in our model with one kernel across the vessel, the narrowing of the example becomes 0.17 mm wider between the levels of 50 and 40%.

A list of blobs becomes a reconstruction only when the sum of the blobs is the attenuation in the body. This section defines the sum and then asks a question that matters for the diameter, namely where the wall of a vessel lies if all its parts are soft.

### Attenuation as a sum

The attenuation coefficient at a point $\mathbf x$ is written as the sum of the values of all kernels at this point,

$$
\mu(\mathbf x) = \sum_{i} \rho_i\,\exp\!\big(-\tfrac12(\mathbf x-\mathbf p_i)^\top\boldsymbol\Sigma_i^{-1}(\mathbf x-\mathbf p_i)\big),
$$

where $\mathbf p_i$ is the centre and $\boldsymbol\Sigma_i$ the covariance matrix of kernel $i$. The factor $\rho_i$ is the attenuation at its centre, called the *central attenuation* here. The exponential function is 1 at the centre and decreases outwards. The signal of a pixel is computed from the brightness by a logarithm and equals the sum of the attenuation along the ray (see Lecture 1 §4). The sum along the ray and the sum over the kernels can be exchanged, so each kernel can be integrated alone [Zha et al. 2024, Section 4.2 Training radiative Gaussians, ‘4.2.1 X-ray rasterization’], and the image is a plain sum of splats [Zha et al. 2024, Section 4.2 Training radiative Gaussians, ‘Projection and composition’]. No order of depth is needed. For the same reason, an X-ray image does not show which of two kernels lies in front, as Lecture 5 §1 calculates for two vessels.

Colour disappears as well, because the attenuation does not depend on the direction of view [Cai et al. 2024, Section 3.1 Radiative Gaussian Point Cloud Model]. One number for each kernel remains. It has a physical meaning that an opacity does not have. An opacity controls which splat is visible [Cai et al. 2024, Section 3.3 Radiative Gaussian Volume Querying] in one image, and values of this kind cannot simply be read as a volume. TOGS (2024), a method for the arteries of the brain, keeps the opacities of photographic splatting. It produces images from new directions, but no volume directly [Liu et al. 2024c, Section 4.1 Experimental Settings], according to the authors of a competing method.

**To remember.** Prefer methods that sum attenuations if a volume is needed. A method with opacities may compute good images, and its numbers still cannot be read as attenuations.

### A vessel as a row of kernels

A vessel can be described by a row of overlapping kernels along its course. Along the row their sum is almost constant. Across the vessel it has the bell shape of a single kernel, whereas the contrast agent in a real lumen has the same concentration up to the wall. The kernel must therefore be given a width, and one choice is natural for X-ray images. The central ray should have the same signal as in the real vessel.

A ray through the centre of a kernel collects as much attenuation as a uniform piece of a certain length. We call this length the *path length* of the kernel. For a normal distribution it is

$$
\ell = \sqrt{2\pi}\;s \approx 2.5\,s,
$$

where $s$ is the standard deviation in the direction of the ray.

In the narrowing the lumen is 1.2 mm wide, so the kernels need a path length of 1.2 mm across the vessel. Their standard deviation is 0.48 mm. If one of them alone is to represent the whole narrowing of 10 mm, its standard deviation along the vessel is 4.0 mm. Whoever entered 1.2 mm as the standard deviation would describe a vessel with a path length of 3.0 mm, the width of the healthy artery.

> **Calculation.** Standard deviations of the kernel: Path through the centre = 2.507 × standard deviation, from √(2π) = 2.507; Across: 1.2 ÷ 2.507 = 0.48 mm; Along: 10 ÷ 2.507 = 4.0 mm

The signal is now right, but the wall is lost. A surface has to be drawn at some level of the attenuation. At 45% of the central attenuation the narrowing appears 1.21 mm wide, close to the truth. At 30% it is 1.49 mm wide and at 60% only 0.97 mm. A change from 50 to 40% widens it by 0.17 mm, more than the 0.15 mm that can change the decision.

> **Calculation.** Width of a Gaussian profile at three levels: Standard deviation 1.2 ÷ 2.507 = 0.48 mm; Width at the share c of the central value = 2 × standard deviation × √(2 ln(1 ÷ c)); 30%: 2 × 0.479 × 1.552 = 1.49 mm; 45%: 2 × 0.479 × 1.264 = 1.21 mm; 60%: 2 × 0.479 × 1.011 = 0.97 mm

> **Calculation.** Change of the width between two levels: 50%: 1.13 mm, 40%: 1.30 mm; Difference: 0.17 mm

Figure 1 shows the row of kernels and the three surfaces.

**Figure 1.** The diameter of a vessel made of kernels depends on the level at which its surface is drawn. Above: the attenuation of a row of kernels, the true wall, and the surface at the chosen level. Below: the attenuation across the narrowing, with the width at this level. *Try:* choose another level and compare the surface with the true wall. *Simplified:* our own model and not a reconstruction, with one kernel across the vessel, a narrowing of constant width, and kernels whose central attenuation is exactly right.

This is our own model of a vessel and not a reconstruction. It rests on two choices, one kernel across the vessel and a width that gives the central ray the right signal. The level of 45% is close to the truth only because of the second choice. A fit to an image adjusts the kernel to the whole width of the vessel and not to the central ray alone. We therefore repeated the calculation with a kernel that agrees as closely as possible with the signal across a round lumen of 1.2 mm, by least squares, that is, with the smallest sum of squared differences. This kernel is narrower, with a standard deviation of 0.36 mm, and its central attenuation is 1.5 times the true one. It has the right width at 24% and appears only 0.90 mm wide at 45%. A change from 50 to 40% then moves the diameter by 0.13 mm. The two choices thus give 0.17 and 0.13 mm, one slightly above and one slightly below the 0.15 mm that matters. The level at which the diameter is right moves from 46 to 24%, and in a patient nobody knows it in advance. This holds for every volume with soft edges, including that of a neural field.

> **Calculation.** A kernel fitted to the whole profile: Signal of a round lumen at the distance x from its axis: 2 × √(0.6² − x²) mm × attenuation; Best Gaussian profile by least squares: standard deviation 0.357 mm, central attenuation 1.48 times the true one; Width at 50, 45, and 40% of the centre: 0.84, 0.90, and 0.97 mm; Change from 50 to 40%: 0.13 mm; Level with the right width: exp(−0.5 × (0.6 ÷ 0.357)²) = 24%, and for the first kernel exp(−0.5 × (0.6 ÷ 0.48)²) = 46%

Lecture 5 §2 seems to contradict this, because a narrowing blurred by a coarse grid looks too wide at half of its own peak. There the grid spreads the same signal over a wider region, and its peak falls to 59% of the true attenuation in the figure with 32 cells on each side. Here the first kernel keeps the full attenuation at its centre, so the same signal has to fit into a narrower shape. The fitted kernel has an even higher centre and is narrower still.

> **Calculation.** The two models compared: Signal through the narrowing, for the grid and the kernel with the right central ray: attenuation 1 × 1.2 mm; Grid of 32 cells in Lecture 5: peak 0.59, width at half of the peak 2.6 mm; Kernel with the right central ray: peak 1, width at half of the peak 1.13 mm; Kernel fitted to the whole profile: peak 1.48, width at half of the peak 0.84 mm

The first choice matters as well, since several finer kernels can form a steeper edge. With standard deviations of 0.1 mm at the wall, the same change of the level moves the diameter by only about 0.05 mm. Whether the images support such fine kernels is another question, since a pixel covers 0.215 mm at the vessel (see Lecture 1 §5).

> **Calculation.** The same change for finer kernels: A straight edge that is built from kernels with a standard deviation of 0.1 mm falls like a cumulative normal distribution; Between the levels 50% and 40% it moves by 0.253 standard deviations; Both edges: 2 × 0.253 × 0.1 = 0.05 mm

The *degree* of the narrowing is less sensitive. If the healthy part and the narrowing are both described by one kernel across and have the same central attenuation, both diameters change by the same factor, and their ratio stays the same at every level.

**To remember.** State the level at which a surface was drawn whenever a diameter is read from kernels, and repeat the measurement at a second level. If the two diameters differ by more than the accuracy that the decision needs, the reconstruction does not determine the diameter.

## 2. Strength of a projected kernel

**In short.** A ray that runs along an elongated kernel collects more attenuation than a ray that crosses it. The kernel of our narrowing is 8.3 times as strong seen end-on as seen from the side, and in the two views of the example the strengths differ by a factor of 1.15. Splatting for photographs gives a splat the same strength in every view. In a test on simulated CT data, X-ray splatting with this fault reached 40 dB for the images and only 14 dB for the volume with 25 views. With the correction it reached 46 and 35 dB. No vessel was among the objects.

Replacing the covering of splats by a sum is the visible part of the change from photographs to X-ray images. A second difference is easily overlooked, because the computed images hardly reveal it. It concerns the strength with which a kernel appears in each view.

### Path length through a kernel

The attenuation at the centre of a kernel is one number. The signal that the kernel produces in the image is this number multiplied by the path length of §1, and the path length depends on the direction of the ray. For a kernel in the shape of a cigar, let $w$ be the path length across it, $L$ the path length along it, and $\theta$ the angle between its long axis and the ray. Then

$$
y = \rho\,\ell(\theta), \qquad \frac{1}{\ell(\theta)^2} = \frac{\cos^2\theta}{L^2} + \frac{\sin^2\theta}{w^2} .
$$

At 90 degrees the ray crosses the kernel and $\ell = w$. At 0 degrees it runs along the kernel and $\ell = L$.

We take the single kernel that represents the narrowing, with $w$ = 1.2 mm and $L$ = 10 mm. Its central attenuation is that of the contrast agent in Lecture 1, 2.21 per cm for 100 mg of iodine per millilitre and one photon energy.

1.  **From the side,** the path is 1.2 mm, and the signal is 0.27, as for the real narrowing in Lecture 1.
2.  **End-on,** the path is 10 mm, and the signal is 2.21.

The same kernel is 8.3 times as strong in the second case. Suppose now that a program learns the strength 0.27 from the side and uses it for the end-on view as well. The end-on image then implies an attenuation of only 0.27 per cm, 12% of the true value. No single attenuation agrees with both views.

> **Calculation.** Signal of the kernel from two directions: From the side: 2.21 per cm × 0.12 cm = 0.27; End-on: 2.21 per cm × 1.0 cm = 2.21; Ratio: 10 ÷ 1.2 = 8.3

> **Calculation.** Attenuation that the end-on view implies: Strength learned from the side: 0.27; Divided by the path of 1.0 cm: 0.27 per cm; Share of the true value: 0.27 ÷ 2.21 = 12%

The remedy follows directly. The program stores the attenuation $\rho$ in space and multiplies it by the path length for each view. All views then inform the same number.

**Figure 2.** A fixed strength is right in one view only. The drawing shows the kernel of the narrowing in the beam. The upper curve is the true signal at its centre for every angle, and the flat line is a strength that was learned from the side. The bar shows which attenuation the image then implies. The dots mark the two views of the example. *Try:* turn the kernel from end-on (0 degrees) to the side view (90 degrees). *Simplified:* one kernel for the whole narrowing, and rays that are parallel within the kernel.

**To remember.** Multiply the central attenuation by the path length to estimate the strength of a kernel in a view. For a direction along the vessel the path is its length, and for a direction across it the width.

### Dependence on shape and views

The factor of 8.3 is the extreme case. Figure 2 shows that it decreases quickly when the ray leaves the axis: at 30 degrees the path is 2.3 mm, at 60 degrees 1.4 mm. A view exactly along a vessel is also of little use for judging it, because the vessel is then foreshortened to a spot (see Lecture 1 §2).

In view 1 the beam forms an angle of 58 degrees with the narrowing, and in view 2 one of 78 degrees. The paths are 1.41 and 1.23 mm, and the strengths differ by a factor of only 1.15. The error is much smaller than end-on, and its effect on the diameter depends on the way in which a volume is computed from the strengths. In the least favourable case, the strength of view 2 is read with the path of view 1, and the implied attenuation is 13% too low. A surface at a fixed attenuation, 45% of the true central value, then gives a diameter of 1.10 mm in place of 1.21 mm. The difference of 0.11 mm is close to the 0.15 mm that matters for the decision. If, however, a strength halfway between the two is fitted and divided by the mean of the two paths, the rule used in the test below, the attenuation of this single kernel is right again. Only the images deviate, by about 7%. With this rule, the fixed strength alone is therefore a small fault for two views across a vessel. The reason to correct it is that a fit can contain elongated kernels in any direction.

> **Calculation.** Path lengths in the two views of the example: Path = 1 ÷ √(cos² ÷ 10² + sin² ÷ 1.2²), with the angle between narrowing and beam; View 1, cosine 0.529: 1 ÷ √(0.0028 + 0.5001) = 1.41 mm; View 2, cosine 0.207: 1 ÷ √(0.0004 + 0.6647) = 1.23 mm; Ratio: 1.41 ÷ 1.23 = 1.15

> **Calculation.** From the attenuation to the diameter: Surface at 45% of the true attenuation: 1.21 mm; With 87% of the attenuation the same surface lies at 45 ÷ 87 = 52% of the centre: 1.10 mm; Difference: 0.11 mm

> **Calculation.** One strength between the two views: Mean path: (1.410 + 1.226) ÷ 2 = 1.318 mm; Fitted strength = true attenuation × 1.318 mm, divided by the mean path = true attenuation; Image of view 1: 1.318 ÷ 1.410, or 6.5% too weak; Image of view 2: 1.318 ÷ 1.226, or 7.5% too strong

The factor also depends on the kernels and not on the vessel. If the narrowing is described by many round kernels in place of one long one, each has the same path length in all views, and a fixed strength causes no contradiction. The long path along the vessel then arises correctly from the sum over all kernels in the row. In a real fit the shapes are adjusted to the images, so nobody can rely on round kernels. The calculation shows what to look for: elongated kernels, and views that see them from very different directions.

**To remember.** Expect this error where kernels are elongated and the views include directions along them. For round kernels it disappears, and for two views across a vessel it is small.

### Good images and a wrong volume

The authors of R2-Gaussian (2024) described the missing factor and called it an integration bias [Zha et al. 2024, Section 4.2 Training radiative Gaussians, ‘Integration bias’]. They measured its effect with two versions of their program. Both add the splats. The first keeps the fixed strength of photographic splatting, and the second computes the strength for every view. The data are images simulated from CT volumes of 15 objects, among them human organs, animals, plants, and manufactured objects [Zha et al. 2024, Appendix B Details of dataset, ‘Synthetic data’], with views from a full circle.

The scores are given as PSNR, a logarithmic measure of the squared error (see Lecture 3 §2). Ten decibels more mean a squared error that is ten times smaller.

| Views |             Images, fixed strength | Images, corrected |             Volume, fixed strength | Volume, corrected |
|:------|-----------------------------------:|------------------:|-----------------------------------:|------------------:|
| 75    |                            50.0 dB |           50.5 dB |                            23.4 dB |           38.9 dB |
| 50    |                            47.3 dB |           49.7 dB |                            21.2 dB |           38.0 dB |
| 25    | 39.8 dB [Zha et al. 2024, Table 2] |           46.3 dB | 14.1 dB [Zha et al. 2024, Table 2] |           35.2 dB |

The row for 75 views is the clearest. The images of the two versions are almost equally good, with 0.6 dB between them, whereas the volumes differ by 15.5 dB. With 25 views the volumes differ most, by 21.1 dB. On average over the three rows the correction gained 3.15 dB for the images and 17.77 dB for the volume [Zha et al. 2024, Section 5.3 Ablation study, ‘Integration bias’]. In plainer and only rough terms, since the scores are averages over 15 objects, with 25 views the typical error of the volume was about 20% of the largest value without the correction and 2% with it, while the error of the images was 1% or less in both cases.

> **Calculation.** Differences in the table of R2-Gaussian: 75 views: images 50.54 − 49.97 = 0.57 dB, volume 38.86 − 23.40 = 15.46 dB; 50 views: images 49.70 − 47.26 = 2.44 dB, volume 37.98 − 21.24 = 16.74 dB; 25 views: images 46.28 − 39.84 = 6.44 dB, volume 35.17 − 14.07 = 21.10 dB; Means: 3.15 dB and 17.77 dB

> **Calculation.** From decibels to an error: Error as a share of the largest value = 10 to the power −PSNR ÷ 20; Volume at 25 views: 14.07 dB = 20% and 35.17 dB = 1.7%; Images at 25 views: 39.84 dB = 1.0% and 46.28 dB = 0.5%

Four conditions belong to these numbers.

- **The volume of the faulty version needed a rule.** A strength in the image has to be turned into an attenuation before a volume exists. The authors divided the strength of each kernel by the mean of its factors over the training views [Zha et al. 2024, Section 5.3 Ablation study, ‘Integration bias’]. Another rule would give other values, although none can remove a contradiction between the views.
- **No vessel was tested.** The effect on a coronary tree with two views is not known. We found no information on how elongated the kernels were.
- **The test of the images is not described.** The text does not say whether their score was computed for the views used in the fit or for new ones.
- **The authors tested their own correction.** We found no independent repetition in the papers read for this lecture.

The result nevertheless demonstrates a principle that holds for every method of this series. Agreement with the images tests the images alone. A model with enough freedom can reproduce them with a volume that is wrong, and a score computed from the images does not show it. Lecture 3 §2 therefore separates the two kinds of scores.

**To remember.** Do not accept the quality of computed images as evidence for a volume. Ask for a score of the volume against a known shape, and ask whether the strength of the kernels is computed for each view.

#### General directions and the factor in the literature (research level)

For a kernel with any covariance matrix $\boldsymbol\Sigma$ and a ray with the unit direction $\mathbf d$, the path length through the centre is

$$
\ell(\mathbf d) = \sqrt{\frac{2\pi}{\mathbf d^\top\boldsymbol\Sigma^{-1}\mathbf d}} .
$$

The formula follows from a single step. Along the ray $\mathbf p + t\,\mathbf d$, the exponent of the kernel is $-\tfrac12\,a\,t^2$ with $a = \mathbf d^\top\boldsymbol\Sigma^{-1}\mathbf d$. The kernel along the ray is therefore a normal distribution in $t$ with the standard deviation $1/\sqrt a$, and its integral is $\sqrt{2\pi/a}$. For a ray that misses the centre, the same value is multiplied by a factor that decreases with the distance between ray and centre, measured in standard deviations. With $\boldsymbol\Sigma$ for a cigar, the formula becomes the one with $w$, $L$, and $\theta$ above.

R2-Gaussian writes the factor in another form,

$$
\hat\rho_i = \sqrt{\frac{2\pi\,|\tilde{\boldsymbol\Sigma}_i|}{|\hat{\boldsymbol\Sigma}_i|}}\;\rho_i ,
$$

where $\tilde{\boldsymbol\Sigma}_i$ is the covariance matrix after a change to coordinates in which the third axis follows the ray, and $\hat{\boldsymbol\Sigma}_i$ is what remains when the third row and column are dropped [Zha et al. 2024, Section 4.2 Training radiative Gaussians, ‘Projection and composition’]. The two forms are equal. The ratio of the two determinants is the inverse of the lower right entry of $\tilde{\boldsymbol\Sigma}_i^{-1}$, and in these coordinates this entry is $\mathbf d^\top\boldsymbol\Sigma_i^{-1}\mathbf d$. The authors write $\mu_i$ for the factor, a letter that this series uses for the attenuation.

**To remember.** Identify the factor in a paper by its unit. A length that depends on the covariance matrix and on the view is the path length, whatever its name.

## 3. Perspective error of a kernel

**In short.** The rays of an X-ray source diverge, so the projection of a kernel is not exactly a Gaussian spot. The usual programs ignore this within each kernel. The error is roughly the standard deviation of the kernel along the beam divided by its distance from the source. For the kernel of the narrowing this is 0.5% at most, far below the noise of a pixel. It reaches several per cent only for kernels that are centimetres long.

The path length of §2 was calculated for rays that are parallel within the kernel. In reality all rays start at one point. The end of a kernel that lies nearer to the source is magnified more than the other end, and the splat is slightly distorted. Programs for splatting replace the exact projection by a linear approximation around the centre of each kernel, an affine transformation [Zha et al. 2024, Section 4.2 Training radiative Gaussians, ‘Transformation’]. The reason is that a Gaussian remains one under such a transformation, but not under perspective [Huang et al. 2024, Section 1 Introduction].

The size of the error can be estimated from the magnification. It is proportional to one divided by the distance from the source, so within one standard deviation of the kernel it changes by about this standard deviation divided by the distance.

The kernel of the narrowing has a standard deviation of 4.0 mm along the vessel, and its centre lies 765 mm from the source. The magnification changes by at most 0.5% within one standard deviation. An exact calculation confirms the size: for every orientation, and up to 100 mm beside the central ray, the splat deviates from the exact signal by at most 0.4% of its peak. This is at most 0.005 in the signal, whereas the noise of a single pixel at a low dose is about 0.07 (see Lecture 1 §5).

> **Calculation.** Perspective error of the kernel of the narrowing: Standard deviation along the beam: at most 4.0 mm; 4.0 ÷ 765 = 0.5%

For kernels of the size of a vessel, the approximation is therefore a small problem compared with noise, motion, and an inexact geometry. Two reservations remain. The error is systematic, so it does not average out over many pixels as noise does. The estimate also concerns a single kernel, and we found no study that isolates its effect on a reconstructed vessel. The authors of Exact-GS (2026), a method for CT that avoids the approximation, judge it differently. They state that it inevitably causes artefacts and contradictions between projections [Yang et al. 2026 (Exact-GS, abstract), Abstract]. Only the abstract of this paper was available to us, and it contains no numbers.

Longer kernels, and ways to avoid the error

Methods for whole-body CT use kernels of very different sizes, because a single large kernel can fill a uniform region. The table compares the simple estimate with the exact calculation, for kernels with a standard deviation of 0.48 mm across. The largest value over all orientations is given, up to 100 mm beside the central ray.

| Standard deviation along the kernel | Estimate | Exact calculation |
|:------------------------------------|---------:|------------------:|
| 4.0 mm                              |     0.5% |              0.4% |
| 20 mm                               |     2.6% |              2.2% |
| 50 mm                               |     6.5% |              5.7% |

Two ways lead to a smaller error. The first keeps the kernels small. 4DRGS, for example, limits each scale to between 0.1 and 10 times the size of a voxel [Liu et al. 2024c, Section 4.1 Experimental Settings]. The second avoids the approximation. The integral of a Gaussian along any straight line has an exact formula, which is given in the Research part of §2, and it can be evaluated for the true ray of every pixel. Exact-GS is announced as the first method that does this without giving up the speed of splatting [Yang et al. 2026 (Exact-GS, abstract), Abstract]. How much a reconstruction gains could not be checked from the abstract.

**To remember.** Use the quotient of standard deviation and distance as an upper estimate. In the three cases of the table it lies slightly above the exact value.

**To remember.** Divide the standard deviation of a kernel along the beam by its distance from the source to estimate the perspective error. Compare the result with the other errors of the case before you choose a more expensive method.

## 4. Start, growth, and pruning

**In short.** A kernel is changed only by the rays that cross it. If it lies more than a few standard deviations beside the vessel, the images hardly influence it, so a narrow kernel has to start near the vessel. During the fit, kernels are copied where detail is missing and deleted where they contribute nothing. With few views, thin needles can appear that fit one image and are wrong in the others. In one CT study, kernels were better than one neural field for views from a full circle, but not for views from a short arc.

The previous sections described how given kernels are projected. A fit has to find them. It computes the images, compares them with the measured ones, and changes all properties of all kernels a little, as for a neural field. The difference lies in what such a step can reach.

### Learning from the rays that cross a kernel

In a neural field, all points share the parameters of one network, and every ray changes all of them. A kernel has its own parameters, and a ray changes them only if the kernel contributes to this ray.

Take a kernel with the width of the narrowing, a standard deviation of 0.48 mm. At a distance of 0.5 mm from its axis it still has 58% of its central value, at 1 mm 11%, and at 2 mm 0.02%. If it starts 2 mm beside the artery, the rays through the artery receive almost nothing from it. An error of these rays therefore hardly moves it. The rays that do cross it report that nothing should be there, and the fit makes it weaker. The kernel disappears, although an artery that it could describe lies 2 mm away.

> **Calculation.** Value of a kernel beside its centre: Standard deviation 0.48 mm; 0.5 mm away: exp(−0.5 × (0.5 ÷ 0.48)²) = 58%; 1 mm away: 11%; 2 mm away: 0.02%

This calculation holds for a kernel that is already narrow. A kernel that starts wider reaches further, and a program starts with many of them, so a rough start can be sufficient. R2-Gaussian computes a rough volume by filtered back projection [Zha et al. 2024, Section 4.1 Representing objects with radiative Gaussians, ‘Initialization’] (see Lecture 2 §6), removes the empty parts, and places kernels at random points of the rest. For 50 views, this start improved the volume by 0.9 dB compared with randomly generated kernels [Zha et al. 2024, Section 5.3 Ablation study, ‘Component analysis’]. The start from the volume also supplied the first attenuations of the kernels, so the gain may not come from the positions alone. With two views such a volume consists mainly of streaks. The authors of 3DGR-CAR, the coronary method of §5, observed that the noise of the starting points increases sharply when the number of views decreases [Fu et al. 2024, Section 1 Introduction].

**To remember.** Compare the distance between a starting point and the vessel with the width of the kernel. Beyond two or three standard deviations, the images give almost no signal in which direction the kernel should move, and a wider kernel or a better start is needed.

### Growth, removal, and needles

The number of kernels is not fixed. The program copies a kernel if detail is missing at its place [Kerbl et al. 2023, Figure 4], splits a large one that covers fine detail, and removes those that are almost transparent [Kerbl et al. 2023, 5.2. Adaptive Control of Gaussians]. For attenuations one step needs a correction. If a kernel is copied, the sum at this place doubles. R2-Gaussian therefore gives half of the attenuation to each of the two [Zha et al. 2024, Section 4.2 Training radiative Gaussians, ‘4.2.3 Optimization’].

Few views cause a further problem. A kernel can become very long and thin along the rays of one view. In this view it corrects a single bright spot, and in the others it is a needle that belongs to no structure. The authors of R2-Gaussian report such needles especially with 25 views [Zha et al. 2024, Appendix E More discussion of limitation, ‘Needle-like artifacts’]. Such needles are also the elongated kernels for which the strength of §2 matters most.

One remedy limits the scales of a kernel from below and above. In 4DRGS, tested on arteries of the brain in 15 patients with 30 views, the mean distance between the reconstructed surface and a reference was 1.72 ± 0.29 mm with the limits and 2.06 ± 0.41 mm without them [Liu et al. 2024c, Table 3]. The authors call the loss without the limits minor [Liu et al. 2024c, Section 4.3 Ablation Study]. The difference is of the size of the spread between patients. An average distance also says little about a few needles, which are better seen in a picture of the volume.

**To remember.** Limit the size of the kernels if there are few views, and look at the volume from directions that were not used. A needle is hidden in the view that produced it.

### Views over a short arc

The local adjustment has a second consequence. Where no ray passes, or where all rays come from similar directions, nothing corrects a kernel. A network with common parameters continues its smooth function into such regions, for better or worse.

R2-Gaussian was compared with NAF, a neural field that stores its details in grids (see Lecture 5 §2), in both situations. The objects were those of §2. With 25 views from a full circle, the kernels had the better volume, with 35.2 against 33.9 dB [Zha et al. 2024, Table 1]. On three real objects with 25 views, however, another field, IntraTomo, was ahead of the kernels in the same paper, with 35.9 against 34.8 dB [Zha et al. 2024, Table 1]. The true volumes of these objects are not known, and the reference was a reconstruction from all 721 views [Zha et al. 2024, Section 5.1 Experimental settings, ‘Dataset’]. With 100 views from an arc of 90 degrees, the order of the kernels and NAF was reversed in this measure, with 29.2 against 29.9 dB [Zha et al. 2024, Table 4]. The SSIM, a measure of local similarity, was practically equal, with 0.886 for the kernels and 0.884 for the field. The authors explain the loss by the local character of the kernels [Zha et al. 2024, Appendix E More discussion of limitation, ‘Extrapolation ability’]. They did not test the explanation separately.

Coronary angiography belongs to the second situation, and with far fewer views. Two views in directions 62 degrees apart leave large parts of the volume without a second ray. The differences between 0.7 and 1.3 dB come from other objects, so they do not predict a result for vessels. They show that the lead of kernels in CT with many views must not be carried over to few views from a limited range.

**To remember.** Ask over which range of directions a method was tested, and not only with how many views. An advantage that was measured on a full circle can vanish on a short arc.

## 5. Two coronary views

**In short.** With two views a back projection gives only a rough start for the kernels, and other knowledge can improve it. In 3DGR-CAR this knowledge comes from a network trained on many coronary trees. It added 6 points of Dice to the 64% that were reached from the back projection. The full method reached a Dice score of 70% on 20 simulated cases without motion and with views at 90 degrees. A second source is a CT scan of the same patient, which has been tried for arteries of the brain. No method with kernels was compared with a true 3D shape in coronary patients in the papers read here.

Lectures 1 to 3 describe why two views leave the position along each ray open wherever branches cross or cannot be matched. Kernels do not change this. They offer a convenient place for additional knowledge, a *prior*, namely their starting positions. The two methods of this section differ in where this knowledge comes from.

### A learned start

3DGR-CAR (2024) begins with a network that estimates the depth of each vessel pixel from a single view [Fu et al. 2024, Section 2 Methods]. It was trained on 960 coronary trees from CT. The estimated points become the centres of the first kernels, which are then fitted to the two images of the patient. The score is the Dice score, the overlap of the reconstructed and the true tree, where 100% is perfect agreement.

| Method, two views                           |             Dice score, 20 test cases |
|:--------------------------------------------|--------------------------------------:|
| Filtered back projection                    | 31.4 ± 3.3% [Fu et al. 2024, Table 1] |
| NeRP, a neural field                        | 30.6 ± 5.9% [Fu et al. 2024, Table 1] |
| Kernels that start from the back projection | 63.8 ± 9.7% [Fu et al. 2024, Table 2] |
| Kernels with the learned start (3DGR-CAR)   | 70.0 ± 6.0% [Fu et al. 2024, Table 1] |

On 20 cases from a second collection, the full method reached 73.1 ± 6.3% [Fu et al. 2024, Table 1].

The learned start added 6.2 points, which lies at the lower end of the spread between the cases, 6.0 to 9.7 points. The step from the back projection to the fitted kernels is much larger, 32.5 points. It should not be credited to the kernels alone, because this step also contains the iterative fit to the images, which back projection does not have. The neural field was fitted as well and stayed at the level of the back projection, but only one field was tested, by the authors of the kernel method.

> **Calculation.** Steps from back projection to the full method: Kernels fitted from a back projection: 63.84 − 31.36 = 32.5 points; Learned start in place of the back projection: 70.03 − 63.84 = 6.2 points

Four conditions limit what the 70% means for a patient:

- **Simulated images without motion.** The images were computed from CT [Fu et al. 2024, Section 3.1 Setup]. They show one still tree, and the geometry is known exactly.
- **An ideal angle.** The two views are 90 degrees apart [Fu et al. 2024, Section 3.2 Comparison with Existing Methods], the angle at which the error in depth is smallest (see Lecture 2 §2).
- **A masked score.** The paper calls its Dice score “masked” [Fu et al. 2024, Section 3.1 Setup], and we found no description of the mask. If it excludes places without a vessel, false structures there do not lower the score.
- **Another projection.** Each voxel is first computed from the kernels in a region around it [Fu et al. 2024, Section 2.1 3D Gaussians Representation Reconstruction], and the images are then projected from this volume. This is not splatting in the strict sense of §2. The result therefore says little about methods that project each kernel.

A later paper by other authors rebuilt the parts that were missing in the published program, trained it again, and measured a Dice score of only 37% for 75 right coronary arteries [Ren et al. 2026, Table 2] and 35% for 75 left ones [Ren et al. 2026, Table 3], on images simulated from the same collection of CT scans, with its own choice of cases. The views were chosen from seven directions that follow clinical practice [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction, ‘Dataset and targe…], and the text gives no angle between the two that were used. The authors compared it with their own method and state that the run was not meant to reproduce the published results [Ren et al. 2026, A.3 Implementation Details and Ablation Studies, ‘A.3.3 Comparison-Method Adaptation, Eva…]. Lecture 3 discusses such repetitions and why neither number settles the matter (see Lecture 3 §8).

For our narrowing the grid is a further limit. In the later paper the method produced voxels of about 0.92 mm [Ren et al. 2026, A.3 Implementation Details and Ablation Studies, ‘A.3.3 Comparison-Method Adaptation, Eva…]. The narrowing of 1.2 mm is then 1.3 voxels wide, and the error of 0.15 mm that matters is a sixth of a voxel. A Dice score on such a grid says nothing about the narrowest diameter.

> **Calculation.** Size of a voxel in the rerun: Voxels of 0.92 mm on a grid of 128 on each side; Narrowing: 1.2 ÷ 0.92 = 1.3 voxels; An error of 0.15 mm: 0.15 ÷ 0.92 = 0.16 voxels

**To remember.** Read the 70% as evidence that fitted kernels can recover much of a tree under ideal conditions. It is not an accuracy for patients, and it contains no statement about diameters.

### A CT scan of the same patient

A network learns the typical shape of many trees. If a CT scan of the patient exists, the starting positions can come from the patient. Jehkul and colleagues (2026) studied this for the arteries of the brain (Jehkul et al. 2026). A CT scan shows the larger vessels in three dimensions but misses the finest ones, which the angiogram shows. The method places kernels on the vessel surfaces from CT and holds them near this surface with an added term. Further kernels start where the rays of both views meet, and they can move freely to vessels that the CT does not show [Jehkul et al. 2026, Section 2.3 Model Optimization and Output].

The test used 10 CT scans [Jehkul et al. 2026, Section 3 Experiments] with simulated images. The smaller vessels were deleted from the given shape and had to be recovered. With two views, the mean distance between the recovered and the true surface (the Chamfer distance), measured on the deleted vessels only, was 2.10 ± 0.35 mm [Jehkul et al. 2026, Section 3 Experiments]. The strongest compared method, DenoiseNet, is a trained network that cleans up a volume [Jehkul et al. 2026, Section 3 Experiments], and the paper does not say whether it also received the CT of the patient. It reached 2.30 ± 0.48 mm [Jehkul et al. 2026, Section 3 Experiments]. The difference of 0.20 mm is smaller than the spread between the cases, so this number does not separate the two. The largest distance differed more, with 4.53 ± 0.50 against 6.30 ± 1.82 mm. Two methods with kernels but without the CT had mean distances of more than 8 mm. This comparison changes the prior and the program at once. The authors also ran their own program without the CT. With it, the distance was smaller by 1.7 to 9.1 mm [Jehkul et al. 2026, Section 3 Experiments], depending on which vessels had been deleted from the CT shape. For three patients the paper shows pictures only [Jehkul et al. 2026, Section 3 Experiments].

The idea has one condition. The CT must be brought into the coordinates of the C-arm, the X-ray machine that takes the angiogram, in the paper by aligning the vessels from CT with the images [Jehkul et al. 2026, Section 2.1 Problem Formulation]. An error of this alignment moves all starting positions together. For the brain, which is enclosed by the skull, one rigid alignment may be sufficient. A coronary artery moves with every heartbeat and every breath (see Lecture 1 §7), and the CT shows another moment of both. Whether the idea works for the heart was not tested in the papers read here. Lecture 8 §6 treats the alignment of coronary arteries.

**To remember.** Consider a CT scan of the patient as a source for the missing depth if its alignment with the angiogram has been measured. An unverified alignment turns this knowledge into a systematic error.

Kernels that a network predicts in one step

This box describes the alternative to a fit for each patient: a network that has seen many volumes and returns the kernels directly. X-GRM (2025) draws on 14,972 CT volumes [Liu et al. 2025, Section 4.1 Experimental setup, ‘Datasets’] of the chest, abdomen, pelvis, and teeth. The simulated images of a new case are turned into kernels in about a second. With 6 views, the volumes of 40 test cases scored 27.7 dB in 0.9 seconds [Liu et al. 2025, Table 3], against 22.9 dB in 8.5 minutes [Liu et al. 2025, Table 3] for R2-Gaussian, which was fitted to each case. The authors tested their own method, and the compared program had no training data.

One detail is of interest here. The kernels sit at the centres of a fixed voxel grid [Liu et al. 2025, Section 3.4 Voxel-based Gaussian Splatting, ‘Voxel-based Gaussian Splatting’], and a version with movable centres was 2.37 dB worse [Liu et al. 2025, Section 4.5 Ablation study]. A fixed grid gives up the advantage of explicit kernels for empty space. No vessel was tested. Lecture 4 treats networks that are trained on many patients.

**To remember.** Separate the two sources of a gain, the representation and the training data. This comparison changes both at once.

## 6. Contrast and motion in time

**In short.** During a rotational run the contrast agent arrives and leaves, and the heart beats. For a vessel that stays still, only the attenuation of each kernel has to change in time. Such a kernel must not be deleted because it is empty at one moment. For the heart the kernels also have to move. CardioGS does this and has been tested on one data set from a pig. With 15 views, no method came closer than 10 mm on average, and a method without motion had the smallest distance.

The previous sections assumed that all images show the same state. In a rotational run the C-arm turns around the patient for several seconds, and every view belongs to another moment. Two things change meanwhile, the amount of contrast agent and the position of the vessels. We take them one after the other, since the brain offers the case with the first alone.

### An attenuation that changes in time

Methods for the arteries of the brain assume that the vessels stay still [Liu et al. 2024c, Section 3.1 4D Radiative Gaussian Modeling, ‘DSA Scene Representation’]. A kernel then keeps its position and shape, and its attenuation becomes a function of time, for example the output of a small network. The images of all moments still determine one common shape.

This function interferes with the removal of kernels in §4. A kernel far down the vessel is almost invisible until the contrast agent arrives. A program that checks the attenuation at one early moment may delete it by mistake [Liu et al. 2024c, Section 3.2 Model Optimization, ‘Accumulated Attenuation Pruning’]. In the invented curve of Figure 3, the attenuation at 20% of the run is only about a hundred-thousandth of its peak, whereas the mean over the run is 21%.

> **Calculation.** Attenuation of a kernel during a run: Invented curve: the contrast agent peaks at 60% of the run, exp(−((t − 0.6) ÷ 0.12)²); At 20% of the run: exp(−(0.4 ÷ 0.12)²) = 1.5 ÷ 100,000 of the peak; Mean over the run: 21% of the peak

**Figure 3.** A check at a single moment deletes a kernel that the contrast agent has not yet reached. The curve is the attenuation of one kernel during a run, and the dashed line is the limit below which a kernel is deleted. The mean over the whole run lies above the limit. *Try:* move the moment of the check. *Simplified:* an invented curve and an invented limit of 10% of the peak.

4DRGS therefore uses the attenuation accumulated over the run. In the authors’ test on 15 patients this made a large difference: with a check at a single moment the mean distance to the reference was 5.46 ± 1.85 mm [Liu et al. 2024c, Table 3], and with the accumulated value 1.72 ± 0.29 mm. We expect the same fault in coronary arteries, at the ends of the vessels, which the contrast agent reaches last. This was not tested.

**To remember.** Average over the whole run before you delete a kernel. The kernels at risk are those that the contrast agent reaches late or for a short time.

Results with patients, from the arteries of the brain

The best evidence with patients for methods with kernels comes from the brain. This box shows one comparison and explains why only one of its differences is clear. 4DRGS (2024) reconstructed the vessels of 15 patients from 30 views of a rotational run (Liu et al. 2024c). The reference was the reconstruction by the scanner, which is itself not entirely accurate [Liu et al. 2024c, Section 4.1 Experimental Settings], according to the authors.

| Method, 15 patients | Representation             |             Mean distance to the reference |        Time |
|:--------------------|:---------------------------|-------------------------------------------:|------------:|
| R2-Gaussian         | kernels, no change in time |                             8.34 ± 1.93 mm | 11 min 55 s |
| TOGS                | kernels with opacities     |                             5.24 ± 1.36 mm |  8 min 46 s |
| VPAL                | neural field               | 1.79 ± 0.51 mm [Liu et al. 2024c, Table 2] |  2 h 36 min |
| 4DRGS               | kernels with attenuations  | 1.72 ± 0.29 mm [Liu et al. 2024c, Table 2] | 12 min 38 s |

The distances of the last two lines overlap almost completely, so they do not rank the field and the kernels. The time differs by a factor of 12, and this difference is clear. Three further conditions matter. The surface of the reference and those of the reconstructions were drawn at different attenuations [Liu et al. 2024c, Section 4.1 Experimental Settings], 0.025 and 0.008, and §1 shows that the choice of the level changes the diameter. The authors compared surfaces and not volumes because the calibration of the data was not known [Liu et al. 2024c, Section 4.1 Experimental Settings]. They give no reason for the two levels themselves. The surfaces were aligned with the reference before the measurement. The volume of TOGS had to be computed from its images, since the method has none of its own. The authors of 4DRGS made the comparison with their own method.

The authors expect their method to fail for the heart [Liu et al. 2024c, Section 5 Discussion and Conclusion], because of the small number of views or the motion. TOGS was tested by its authors on 8 patients and on 12 further patients [Zhang et al. 2024, V-F Discussion, ‘V-F 1 Analysis of the Method’s Robustness’] with other devices, but only with scores of images. Its first 8 patients come from a hospital in Wuhan. The text of 4DRGS does not name its hospital, so we could not check whether the two studies share patients.

**To remember.** Quote this study for the shorter computation. For the shape, it shows that kernels and a field came about equally close to the reference of the scanner, in arteries that were assumed to be still.

### Kernels that move with the heart

In a run around the heart the vessel moves while the contrast agent flows. A change of the brightness at a pixel can then have two causes: the vessel has moved, or its attenuation has changed. A model with both freedoms can explain one by the other [Liu et al. 2026 (CardioGS), Section 1 Introduction]. The authors of TOGS met a related difficulty in the brain. They ran two other programs whose kernels can move, although the vessels were still. With one of them parts of the vessels were missing, and the authors concluded that the additional motion may keep the fit from converging [Zhang et al. 2024, V-E Ablation study, ‘V-E 1 Modeling position offset experiment’].

CardioGS (2026) gives the two changes two clocks. The attenuation follows the time of the acquisition. The motion follows a *cardiac clock*, a function that the program learns from the images and that may run faster or slower during the run. An added term asks that the positions agree after one learned heartbeat [Liu et al. 2026 (CardioGS), Section 2.4 Quasi-Periodicity via Cycle Consistency on Control Nodes]. No electrocardiogram is needed.

The authors tested their method on one rotational data set from pigs, which we read as one run in one animal, with 402 images over 241 degrees [Liu et al. 2026 (CardioGS), Section 3.1 Experimental Setup]. The methods received 15, 30, or 60 of the images. The table shows the mean distance to the reference in millimetres, for this single case and after the surfaces had been aligned. TOGS, which was also run, had the largest distance at every number of views and is left out.

| Method, one pig                    | What changes in time                    |                                                                                                 15 views |                                                                                                30 views |                                                                                                60 views |
|:-----------------------------------|:----------------------------------------|---------------------------------------------------------------------------------------------------------:|--------------------------------------------------------------------------------------------------------:|--------------------------------------------------------------------------------------------------------:|
| R2-Gaussian                        | nothing                                 |                                                                                                    10.03 |                                                                                                    5.25 |                                                                                                    4.27 |
| 4DRGS                              | attenuation                             |                                                                                                    15.40 |                                                                                                    4.56 |                                                                                                    2.71 |
| CardioGS without the cardiac clock | attenuation and position                |                                                                                                    10.93 |                                                                                                    3.58 |                                                                                                    2.28 |
| CardioGS                           | attenuation and position, cardiac clock | 11.26 [Liu et al. 2026 (CardioGS), Section 2.4 Quasi-Periodicity via Cycle Consistency on Control Nodes] | 3.17 [Liu et al. 2026 (CardioGS), Section 2.4 Quasi-Periodicity via Cycle Consistency on Control Nodes] | 2.42 [Liu et al. 2026 (CardioGS), Section 2.4 Quasi-Periodicity via Cycle Consistency on Control Nodes] |

Three observations follow from the table.

1.  **With 30 and 60 views,** both versions with moving kernels are closer to the reference than the methods without motion.
2.  **With 15 views,** all mean distances are 10 mm or more, several times the diameter of a coronary artery, so none of the methods recovered the shape. The method that ignores time and motion has the smallest distance. The authors attribute this to an average over the phases [Liu et al. 2026 (CardioGS), Section 3.2 Comparison with State-of-the-Art]. CardioGS has the best scores for images also at 15 views, another case in which images and shape disagree.
3.  **The cardiac clock,** tested together with the term for repetition, has no clear effect on the shape. It reduces the distance by 11% with 30 views and increases it by 3 and 6% with 15 and 60. [Calculation: Change of the distance when the clock is added: 15 views: 11.26 ÷ 10.93 = 1.03, or +3%; 30 views: 3.17 ÷ 3.58 = 0.89, or −11%; 60 views: 2.42 ÷ 2.28 = 1.06, or +6%] The paper calls the advantage consistent across all view counts [Liu et al. 2026 (CardioGS), Section 3.2 Comparison with State-of-the-Art], which holds for the scores of the images only.

The conditions weigh more than the ranking. With one data set and no spread, no difference in the table can be separated from chance. The images came from a C-arm of the company for which one of the authors works [Liu et al. 2026 (CardioGS), CardioGS: Deformation-Driven 4D Gaussian Splatting with Self-Supervised Cardiac Clock Lea…], and they are not public [Liu et al. 2026 (CardioGS), Section 3.1 Experimental Setup]. The reference is a reconstruction from all 402 images [Liu et al. 2026 (CardioGS), Section 3.1 Experimental Setup] by a method that treats the beating heart as still, so we expect the reference itself to be blurred by the motion. The paper does not state which moment of the moving model was compared with it.

A simple count explains the difficulty at 15 views. If the run contains six heartbeats, 15 views are 2.5 for each beat, and even 60 are only ten. The shape at one phase is then seen from a few directions only (see Lecture 1 §7). The model has to connect the phases by its assumption of a repeating motion.

> **Calculation.** Images for each heartbeat: Assumed: six heartbeats during the run; 15 views ÷ 6 = 2.5 images for each beat; 30 views ÷ 6 = 5 images for each beat; 60 views ÷ 6 = 10 images for each beat

**To remember.** Treat motion with kernels as a possibility that was demonstrated on one animal. For a decision about patients, ask for several cases, a reference of the same phase, and a comparison with the electrocardiogram.

#### Rhythms that are learned from the images (research level)

Both CardioGS and X2-Gaussian, a method for breathing in CT, estimate a rhythm without an external signal. They do this in different ways.

X2-Gaussian (2025) has a single number for the period [Yu et al. 2025, Section 4.3 Self-Supervised Respiratory Motion Learning, ‘Differentiable Cycle-Length Opt…], $\hat T$, which is fitted with the kernels. The added term compares the state at the time $t$ with the state one period earlier or later. If the period is right, both agree, and the term is small. If the term compared states several periods apart, a wrong period could satisfy it as well. The method therefore compares neighbouring cycles only. The authors report a mean error of the period of 5.2 milliseconds [Yu et al. 2025, Section 5.3 Ablation study, ‘Period Optimization’]. This number needs its condition. The images were simulated from CT scans, for this test from one of three collections [Yu et al. 2025, Table 3], which holds 5 of the 13 patients of the study. The breathing was set to 3 seconds [Yu et al. 2025, Section 5.1 Dataset and Implementation Details]. The fit also began at a period of 2.8 seconds [Yu et al. 2025, Section 5.1 Dataset and Implementation Details], close to the right value. The test shows that a regular rhythm can be recovered from 300 images if the first estimate is good. It does not show how the method responds to a real breath that varies.

CardioGS replaces the constant period by a function. A small network returns the frequency at every moment, within fixed limits, and the clock is the integral of this frequency, scaled to lie between 0 and 1. Since the frequency is never negative, the clock never runs backwards. The scale contains the number $C$ of heartbeats during the run, and one heartbeat corresponds to a step of about $1/C$ on the clock. The term for repetition is therefore also what gives the clock its meaning. Without it, the distance at 30 views increased by 0.95 mm [Liu et al. 2026 (CardioGS), Section 3.3 Ablation Studies] against the best setting, in the same single case.

Two doubts remain for both. A vessel that returns to a different position, because of breathing or an irregular heartbeat, violates the assumption, and the paper on CardioGS names severe arrhythmia [Liu et al. 2026 (CardioGS), Section 4 Conclusion] as a limit. We also found no comparison of its learned clock with an electrocardiogram. A better score of the images does not prove that the clock follows the heart.

**To remember.** Test a learned rhythm against a recorded one, and with cycles of unequal length. A regular simulated rhythm is the easiest case.

## 7. Fields and kernels compared

**In short.** Neural fields and kernels solve the same problem with the same images, and neither obtains depth that the images do not contain. Kernels were much faster than one field in the arteries of the brain. Against another field, NAF, they were faster in one test and slower in another. They can be inspected and edited, but narrow kernels have to start near the vessels. A field needs no start and continues smoothly where rays are missing. In CT, where vessels were not tested, each was ahead in some tests. No study read here compared them for coronary arteries under realistic conditions, so the choice has to rest on the properties of the case.

Lecture 5 and this lecture describe two ways to store the attenuation of one patient. The physics, the images, and the missing information are identical. The comparison below names for each difference the test behind it.

### Tested properties

| Question                                              | Neural field (see Lecture 5)                             | Kernels                                                           | Evidence                                                                                                                                                                                  |
|:------------------------------------------------------|:---------------------------------------------------------|:------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Where does the fit begin?                             | anywhere, no start is needed                             | at given positions near the vessels                               | 3DGR-CAR: 6.2 points of Dice from a learned start, 20 simulated coronary cases. Kernels that started from the back projection reached 64%                                                 |
| What happens where no ray passes?                     | the network continues smoothly                           | nothing corrects a kernel                                         | R2-Gaussian: ahead of the field NAF over a full circle and not over 90 degrees, 15 simulated objects, no vessel. The authors’ explanation was not tested                                  |
| How long does a fit take?                             | 2 h 36 min                                               | 12 min 38 s                                                       | 4DRGS and VPAL, 15 patients, brain                                                                                                                                                        |
| The same for another field, NAF                       | 31 min [Zha et al. 2024, Table 1]                        | 8 min 28 s                                                        | R2-Gaussian and NAF, 25 views, 15 simulated objects                                                                                                                                       |
|                                                       | 3.0 min [Liu et al. 2025, Table 3]                       | 8.5 min                                                           | the same two methods in the test of X-GRM, 6 to 10 views, 40 CT volumes with simulated images                                                                                             |
| How good is the volume with views from a full circle? | IntraTomo 34.7 dB, NAF 33.9 dB                           | 35.2 dB                                                           | R2-Gaussian, 25 views, 15 simulated objects                                                                                                                                               |
|                                                       | IntraTomo 35.9 dB, NAF 32.9 dB                           | 34.8 dB                                                           | the same test, 3 real objects, compared with a reconstruction from all views. With 75 views the best field had 38.6 dB and the kernels were ahead with 39.4 dB [Zha et al. 2024, Table 1] |
| How good is the volume with 6 views?                  | NAF 20.7 dB, SAX-NeRF 22.9 dB [Liu et al. 2025, Table 3] | 22.9 dB                                                           | X-GRM, 40 CT volumes with simulated images, run by the authors of a third method                                                                                                          |
| How close is the shape?                               | 1.79 ± 0.51 mm                                           | 1.72 ± 0.29 mm                                                    | 4DRGS and VPAL, 15 patients, brain, not distinguishable                                                                                                                                   |
| What does a stored number mean?                       | the attenuation at a queried point                       | an attenuation, if the path length is computed for each view (§2) | R2-Gaussian: 17.8 dB between the two versions, 15 simulated objects, no vessel                                                                                                            |
| Can the result be edited?                             | only by a new fit                                        | kernels can be moved or deleted                                   | property of the representation                                                                                                                                                            |

The rows on CT do not test vessels. IntraTomo and SAX-NeRF are further fields, and SAX-NeRF needed 49 minutes for each case in the test of X-GRM. In the test of R2-Gaussian, its own authors ran all methods. In the test of X-GRM, the authors compared fields and kernels with their own trained network, and with 6 views the best field and the kernels came out almost equal in this measure.

For two coronary views there are single results only, which cannot be placed in one list. In the test of 3DGR-CAR with 20 cases and views at 90 degrees, a field reached 31% and the kernels 70%. NeCA, another field, reached a mean Dice score of 0.97 on 40 cases with simulated images at the same angle of 90 degrees, but only 0.57 at 63 or 73 degrees. A further field with added preferences, NeCA++, had 0.92 there (see Lecture 5 §3 for both). The first test was done by the authors of the kernel method, the second by those of NeCA++, with other trees, other grids, and other rules for the score. The large difference between these fields shows that “a field” is not one method. The added terms and the rules of the test may decide more than the representation.

**To remember.** Do not derive a general ranking from these papers. The only clear difference with patients is the time against one field, VPAL, and it was measured in the brain.

### A choice for a sparse vessel tree

The representation should follow from the case. Four questions lead to a choice. The answers are our judgement, based on the properties above, and not the result of a study.

1.  **Is there a trustworthy start?** Kernels can directly use a CT scan that was aligned with the angiogram, or a centreline from matched views (see Lecture 2 §2). Without them, a back projection of the two images remains as a rough start. In the test of 3DGR-CAR, with simulated images and views at 90 degrees, kernels with this start reached 64%, against 31% for the one field that was tested, so the lack of a better start is by itself no reason to prefer a field.
2.  **Does time matter?** If the result is needed during the examination, a fit of hours is excluded. This excludes the field VPAL as it was run in the test on the brain. R2-Gaussian and the field NAF both needed minutes, and which one was faster depended on the test. For two coronary views, a later paper measured 61 seconds for 3DGR-CAR [Ren et al. 2026, Table 10] and quotes about 45 minutes for the field SDF-CAR [Ren et al. 2026, Section 4.1 Comparison model selection] from its own publication. The field NeCA++ needed 58 seconds for each case [Meng et al. 2026, Section 3.3 Ablation Study] in the test of its own authors, also for two simulated coronary views (see Lecture 5 §3). These times come from different computers and tests, so they show only that both kinds of method can finish in about a minute.
3.  **From which directions do the views come?** Over a short arc, the lead of the kernels over NAF was not confirmed. With two coronary views at narrower angles, the added preferences of NeCA++ made the difference among the fields (see Lecture 5 §3). For kernels we found one run with directions that follow clinical practice [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction, ‘Dataset and targe…], the later run of 3DGR-CAR with 37 and 35% (§5). It contained no field and does not state the angle between the views, so the two results cannot be compared.
4.  **Is a diameter needed?** Then neither has been shown to be sufficient. For kernels, limit their size, compute the strength for each view, and report the diameter at two levels (§1). For a field, check the size of its cells (see Lecture 5 §2).

For our narrowing there are two views, 62 degrees apart. Suppose that the patient has no CT scan. The centreline of Lecture 2, the line through the middle of the vessel, supplies a start, but we know of no kernel method that was scored at a stated angle near 62 degrees. If we choose kernels, we place them along this line, limit their sizes, and fit their widths to the images. The diameter must then be compared with the direct measurement in the images, which needs no volume. If the two differ by more than 0.15 mm, the volume should not be used for the pressure ratio.

**To remember.** Choose the added knowledge, such as a start or a preference along the rays, as carefully as the representation. With two views it supplies what the images leave open, and the images cannot check it completely.

### Missing tests

A comparison that could decide the question would contain at least the following elements. We found no study of kernels and fields that contains them together:

- the same coronary trees, grids, and scores for both, run by a group that developed neither
- views less than 90 degrees apart, with errors of the geometry
- motion between the views, uneven contrast agent, and a background
- the narrowest diameter in millimetres as a score, at a stated level
- patients with a 3D reference from another source, at the same phase of the heartbeat

**To remember.** Check a new comparison against this list before you use its ranking. Each missing element is a condition under which the order of the methods may change.

## 8. Summary

**In short.** Gaussian splatting describes attenuation by a sum of soft kernels and is fast because empty space costs nothing. For X-ray images the strength of each kernel has to be computed for each view. If this is ignored, good images can hide a wrong volume. For coronary arteries the evidence consists of simulations and one animal.

- **The images are sums.** The strength of a kernel is an attenuation in space. An opacity from splatting for photographs is not.
- **The strength in the image is the attenuation times the path length.** The single kernel of our narrowing is 8.3 times as strong end-on as from the side, and 1.15 times in view 1 compared with view 2. For round kernels the factor is 1. For the two views of the example the fault is small if the volume is computed with the mean path.
- **Images do not prove a volume.** With a fixed strength and 25 views, R2-Gaussian reached 39.8 dB for the images and 14.1 dB for the volume. With the correction it reached 46.3 and 35.2 dB. No vessel was among the 15 simulated objects.
- **The diameter depends on the level of the surface.** In our model with one kernel across the narrowing, a change from 50 to 40% widens it by 0.17 or 0.13 mm, depending on how the kernel was fitted. Finer kernels reduce the effect.
- **The perspective error is small for vessels.** It is at most about 0.5% for the kernel of the narrowing and grows with the standard deviation along the beam.
- **The start matters.** A kernel 2 mm beside the vessel learns almost nothing from its rays. In the one coronary test with two views, a learned start gained 6 points of Dice over a start from the back projection.
- **Two coronary views** gave a “masked” Dice score of 70% on 20 simulated, motionless cases at 90 degrees. A later run by others, with new training and its own choice of cases, gave 37% for right and 35% for left arteries.
- **A beating heart** was reconstructed with moving kernels from one data set of a pig. With 15 views, no method came closer to the reference than 10 mm on average, and a method that ignores both the motion and the contrast agent in time was the closest.
- **Kernels and fields.** Both came about equally close to the reference in the arteries of the brain in 15 patients, and the kernels were 12 times faster. Against another field, NAF, kernels were about 4 times faster in one test with simulated images and 3 times slower in another. A fair comparison for coronary arteries is missing.

**To remember.** Before you trust a reconstruction from kernels, ask for four facts: how the strength is computed for each view, where the kernels started, at which level the surface was drawn, and whether the score concerns the volume or the images.

## 9. Open questions

**In short.** It is open how large the error of a fixed strength is for a coronary tree, how kernels behave at the angles of the clinic, whether kernels can measure a diameter, whether the CT of a patient can serve as a start for a beating heart, and how a learned heartbeat compares with a recorded one.

**The fixed strength in a vessel tree.** The effect was measured for organs and objects with 25 to 75 views. Elongated kernels along vessels would increase it, and two views across the vessel would reduce it. A simulation with known trees could show which influence dominates.

**Narrower angles.** A field lost much of its score when the two views were less than 90 degrees apart (see Lecture 5 §3). For kernels, the best score comes from views at 90 degrees, and a later run with clinical directions was much lower. Many conditions differed between the two runs, so the influence of the angle is not known.

**Diameters.** We found no error of the narrowest diameter for kernels in the papers read. Such a test should vary the level of the surface and the smallest allowed kernel, since both change the result.

**A start from the CT of a coronary patient.** The idea was tested for the brain with simulated images. For the heart, the alignment has to follow the heartbeat and the breathing. It is unknown how large its error may be before a start from CT is worse than a learned one.

**The learned clock.** The heartbeat is learned from the images, and an electrocardiogram could be recorded at the same time. A comparison of the two would be simple and should also cover irregular beats.

**A map of open places.** The methods read here return one set of kernels and no uncertainty. Fits from several starts could show where the images leave the result open, but only as far as the starts differ in the right way.

**To remember.** The first three questions need only simulated trees and existing programs. Their answers would tell more about the use of kernels for coronary arteries than a further score of images.

## 10. Check yourself

**In short.** The questions ask you to explain, to estimate, to find a fault, and to decide. Questions 1, 8, and 10 can be answered from the short summaries alone.

**Explain**

1.  Why does the same kernel appear stronger when it is seen end-on than when it is seen from the side?
2.  Why does an opacity from splatting for photographs not give a volume of attenuations?
3.  A narrow kernel, with the width of a narrowed artery, lies 2 mm beside this artery. Why do the images not pull it towards the artery?

**Estimate**

4.  A narrowing in another patient is 1.6 mm wide and 23 mm long, and is described by one kernel. How much stronger is the kernel end-on than from the side? In a second view, the beam and the narrowing form an angle of 60 degrees. Which attenuation does this view imply if the strength from the side is used, as a share of the true value?
5.  A method uses kernels with a standard deviation of 30 mm along the beam, at a distance of 765 mm from the source. How large is the perspective error?
6.  The lumen in question 4 is described by one kernel across its width. How wide does it appear if the surface is drawn at 50 or at 40% of the central attenuation?

**Diagnose**

7.  In a run of the coronary arteries, the ends of all vessels are missing in the reconstruction, although they are visible in the late images. Which step of the fit do you examine first?
8.  A paper on kernels reports 46 dB for images from new directions and concludes that the volume is accurate. What is missing?
9.  A method with moving kernels has a better score for the images and a larger distance to the reference than a method without motion. Give two possible explanations.

**Decide**

10. You read of a method with kernels that reaches a Dice score of 70% for two coronary views. Which conditions do you look up before you tell a cardiologist about it?
11. You have two views of a coronary tree, 40 degrees apart, and a reliable centreline. Do you choose a field or kernels, and what do you add?

**For the Research depth**

12. A kernel is a ball with the standard deviation $s$ in all directions. What does the general formula of §2 give for its path length, and what does this mean for a fixed strength?
13. X2-Gaussian finds the period of the breathing with an error of 5.2 milliseconds. Why is this no evidence for real patients?

Answers

The answers follow the order of the questions, with the section in which each is treated.

1.  The signal is the attenuation multiplied by the length of the path. End-on the ray runs along the whole kernel, and from the side it crosses only its width (§2).
2.  An opacity states how much one splat covers in one image. It is not an attenuation, and no path length connects it with one. Kernels with the same opacity can stand for different attenuations (§1).
3.  At this distance the kernel contributes almost nothing to the rays through the artery. An error of these rays hardly changes its position, while the empty rays that cross it make it weaker. A wider kernel would still reach the artery (§4).
4.  End-on it is 23 ÷ 1.6 = 14.4 times as strong. At 60 degrees the path is 1 ÷ √(0.25 ÷ 23² + 0.75 ÷ 1.6²) = 1.846 mm, so the implied attenuation is 1.6 ÷ 1.846 = 87% of the true value (§2).
5.  About 30 ÷ 765 = 3.9%. This is no longer small compared with the other errors (§3).
6.  The standard deviation is 1.6 ÷ 2.507 = 0.64 mm. The width is 1.50 mm at 50% and 1.73 mm at 40%, a difference of 0.23 mm (§1).
7.  The removal of kernels. If it uses the attenuation at an early moment, it deletes the kernels that the contrast agent has not reached. It should use the mean over the run (§6).
8.  A score of the volume against a known shape. The images can be good although the volume is wrong. One should also ask whether the strength is computed for each view (§2).
9.  The moving kernels may explain a change of the contrast agent by a motion, or a motion by the contrast agent, and still reproduce the images. The reference may also be an average over the heartbeat, which favours a method without motion (§6).
10. Simulated or real images, the angle between the views, motion, the number of cases, the meaning of “masked”, the size of the voxels, and whether others have repeated the result (§5).
11. Both can be defended. Kernels can use the centreline directly. Limit their size, compute the strength for each view, and add a preference that keeps them near the line. An argument for a field is that one with a preference along the rays was scored at such angles (see Lecture 5 §3). The angle is narrow, so the depth remains uncertain, and the diameter should be compared with the images (§7).
12. The covariance matrix is the unit matrix multiplied by the square of $s$, and the path length is √(2π) times $s$ for every direction. A fixed strength is then the attenuation times a constant and causes no contradiction between views (§2, Research).
13. The images were simulated with a breathing cycle of 3 seconds. A real rhythm varies, and the assumption that the state repeats after one period holds only approximately (§6, Research).

**To remember.** If questions 4 and 8 were difficult, return to §2. The path length and the difference between images and volume are the two ideas of this lecture that apply to every method that projects kernels.

**To remember.** Questions 8 to 10 can be asked of every new paper in this field, whatever its representation.

## 11. Limits of the evidence

**In short.** The main argument of this lecture rests on simulated CT of objects without vessels. The coronary evidence consists of simulated images and one data set from a pig. The results with patients concern the brain. Almost all methods were tested by their own authors.

Five limits concern the whole lecture.

- **No coronary patients.** We found no reconstruction with kernels that was compared with a true 3D shape in patients with coronary disease.
- **Authors who test their own methods.** This holds for almost every comparison in this lecture. Fields and kernels were also run by the authors of a third method, X-GRM, on volumes without a vessel test. The rerun of 3DGR-CAR was made by authors who compared it with a method of their own.
- **One paper for the main measurement.** The contrast between good images and a wrong volume comes from one table of one paper, for 15 objects, with a rule of the authors for the volume of the faulty version.
- **A source read as an abstract only.** We had no full text of Exact-GS, so its claims are reported without a check.
- **Our own calculations.** The widths in §1 come from a model with one kernel across the vessel and were not compared with a reconstruction. The calculations in §2 assume one kernel for the whole narrowing, one photon energy, and a chosen amount of iodine. More and rounder kernels make the factor of 8.3 smaller, down to 1. The amount of iodine changes the signals but not the ratios.

The evidence for each method

The table lists the studies on which the statements of this lecture rest, with their data and their reference.

| Study                                            | Kind                                                          | Test cases                                                  | Compared with                                                       |
|:-------------------------------------------------|:--------------------------------------------------------------|:------------------------------------------------------------|:--------------------------------------------------------------------|
| R2-Gaussian (Zha et al. 2024)                    | CT, 25 to 75 views from a full circle, 100 from a shorter arc | 15 objects with simulated images, 3 real objects, no vessel | CT volume, for the real objects a reconstruction from all 721 views |
| 3DGR-CAR (Fu et al. 2024)                        | coronary, 2 views, still                                      | 20 and 20 cases from two collections, simulated images      | true tree                                                           |
| Rerun of 3DGR-CAR (Ren et al. 2026)              | coronary, 2 views, preprint                                   | 75 right and 75 left arteries, simulated images             | true tree                                                           |
| CardioGS (Liu et al. 2026 (CardioGS))            | coronary, moving, 15 to 60 views                              | one data set from a pig                                     | reconstruction from all 402 images                                  |
| Jehkul et al. (Jehkul et al. 2026)               | brain, 2 and 3 views, with CT                                 | 10 cases with simulated images, 3 patients as pictures      | true surface                                                        |
| 4DRGS (Liu et al. 2024c)                         | brain, contrast in time, 30 views                             | 15 patients                                                 | reconstruction by the scanner, after alignment                      |
| TOGS (Zhang et al. 2024)                         | brain, contrast in time                                       | 8 patients and 12 further ones                              | measured images only                                                |
| X-GRM (Liu et al. 2025)                          | CT, trained network, 6 views                                  | 40 simulated cases, no vessel test                          | CT volume                                                           |
| X2-Gaussian (Yu et al. 2025)                     | CT with breathing                                             | 13 patients, simulated images                               | CT volume                                                           |
| Exact-GS (Yang et al. 2026 (Exact-GS, abstract)) | CT, abstract only                                             | not known to us                                             | not known to us                                                     |

**To remember.** No line of this table combines patients, coronary arteries, and a true 3D shape. The accuracy of kernels in coronary patients is unknown.

**To remember.** Use this evidence to judge ideas and to plan tests. It does not support a statement about the accuracy in a patient.

## Further reading

- **Kerbl et al. (2023), 3D Gaussian Splatting** (Kerbl et al. 2023). The original paper for photographs. Its sections on growth and removal are the basis of §4.
- **Zha et al. (2024), R2-Gaussian** (Zha et al. 2024). The path length, the table of §2, and the comparison over short arcs in the appendix.
- **Fu et al. (2024), 3DGR-CAR** (Fu et al. 2024). Two coronary views with a learned start.
- **Liu et al. (2024), 4DRGS** (Liu et al. 2024c). Contrast agent in time, with tests in which single elements are changed.
- **CardioGS (2026)** (Liu et al. 2026 (CardioGS)). Moving coronary arteries. Read its table together with the description of the reference.
- **Jehkul et al. (2026)** (Jehkul et al. 2026). A start from the CT of the same patient, for the brain.

Papers read and notes

The list names what was read beyond the works above and what it contributed.

- Cai et al. (2024), X-Gaussian, images from new directions without colour (Cai et al. 2024).
- Huang et al. (2024), the error of the linear approximation in photographs (Huang et al. 2024).
- Exact-GS (2026), exact projection of kernels, abstract only (Yang et al. 2026 (Exact-GS, abstract)).
- Liu et al. (2025), X-GRM, kernels from a trained network (Liu et al. 2025).
- Yu et al. (2025), X2-Gaussian, breathing in CT (Yu et al. 2025).
- Zhang et al. (2024), TOGS, and Liu et al. (2024), VPAL, arteries of the brain (Zhang et al. 2024) (Liu et al. 2024a).
- Ren et al. (2026), the rerun of 3DGR-CAR (Ren et al. 2026).

**A disagreement between text and table.** The text of CardioGS calls the advantage of its cardiac clock consistent across all numbers of views. In its table, the mean distance is larger with the clock at 15 and 60 views. We follow the table.

**To remember.** Start with R2-Gaussian and its appendix. It contains the main argument of this lecture and also the case in which its own method loses.

**To remember.** Read the description of the reference before the table of results. In the papers of this lecture the reference is a CT volume, a simulated tree, or a reconstruction with errors of its own, and the scores mean different things.

## References

- Cai et al. 2024. Radiative Gaussian Splatting for Efficient X-ray Novel View Synthesis. https://arxiv.org/abs/2403.04116
- Fu et al. 2024. 3DGR-CAR: Coronary artery reconstruction from ultra-sparse 2D X-ray views with a 3D Gaussians representation. https://arxiv.org/abs/2410.00404
- Huang et al. 2024. On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy. https://arxiv.org/abs/2402.00752
- Jehkul et al. 2026. 3D Cerebrovascular Shape Completion from Biplane Angiography and CTA Prior. https://papers.miccai.org/miccai-2026/paper/2705_paper.pdf
- Kerbl et al. 2023. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. https://arxiv.org/abs/2308.04079
- Liu et al. 2024a. 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images via Vessel Probability Guided Attenuation Learning. https://arxiv.org/abs/2405.10705
- Liu et al. 2024c. 4DRGS: 4D Radiative Gaussian Splatting for Efficient 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images. https://arxiv.org/abs/2412.12919
- Liu et al. 2025. X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography. https://arxiv.org/abs/2505.15235
- Liu et al. 2026 (CardioGS). CardioGS: Deformation-Driven 4D Gaussian Splatting with Self-Supervised Cardiac Clock Learning for Rotational DSA Reconstruction. https://papers.miccai.org/miccai-2026/paper/3507_paper.pdf
- Meng et al. 2026. Multi-Stage NeRF for Efficient 3D Coronary Artery Reconstruction from Two Narrow-Angle Angiographic Projections. https://arxiv.org/abs/2609.15550
- Ren et al. 2026. PPCAR-Net: Projection-Refined Parametric 3D Coronary Artery Reconstruction from Sparse X-ray Angiographic Views. https://arxiv.org/abs/2610.09383
- Yang et al. 2026 (Exact-GS, abstract). Exact-GS: Mathematically Rigorous and Accurate 3D Gaussian Splatting for 3D X-ray Reconstruction. https://cvpr.thecvf.com/virtual/2026/poster/36497
- Yu et al. 2025. X²-Gaussian: 4D Radiative Gaussian Splatting for Continuous-time Tomographic Reconstruction. https://arxiv.org/abs/2503.21779
- Zha et al. 2024. R²-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction. https://arxiv.org/abs/2405.20693
- Zhang et al. 2024. TOGS: Gaussian Splatting with Temporal Opacity Offset for Real-Time 4D DSA Rendering. https://arxiv.org/abs/2403.19586
