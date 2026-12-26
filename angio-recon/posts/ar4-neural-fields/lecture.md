# Neural attenuation fields

Source: https://xserban.github.io/folia/angio-recon/posts/ar4-neural-fields/ · Version 0.8 (2026-12-22) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zha et al. 2022, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on ar1 and ar2.*

## Introduction

A reconstruction method has to store the volume it estimates somewhere. Classical methods store it as a grid of voxels, and supervised networks (ar3) store what a typical volume looks like in weights trained on many patients. A neural field stores the volume of one patient as a function: a small network takes the coordinates of a point and returns the attenuation coefficient there. The network is fitted to the X-ray projections of that patient alone, by simulating the projections from the field and reducing the difference to the measured ones. No 3D ground truth and no training cohort enter. The attenuation field of NAF, the method this lecture is named after, requires no external CT scans but the X-ray projections of the interested object [Zha et al. 2022, Section 1 Introduction].

This lecture asks what such a representation buys in angiography and what it cannot fix. Two cases from the series run through it.

- **Coronary.** Two views of a coronary tree. A method built for this case notes that routine practice where only two projections with narrow angular separation are available [Meng et al. 2026, Abstract] is the setting that matters. We follow its four angular settings, from orthogonal views down to views 28° apart.
- **Cerebral.** Rotational digital subtraction angiography of the brain. In the cohort we follow, the DSA system recorded 133 mask-fill X-ray image pairs during the cerebral arterial phase over a 198 degrees rotational range [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’], and the methods see 30 to 60 of them [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’].

**Overview.** §1 starts from the volume rendering used for photographs and derives the X-ray line integral from it: the step from NeRF to an attenuation field. §2 builds the attenuation field and the encodings that make it fast and sharp. §3 takes the field to two coronary views and asks what the angle between them does. §4 lets the field change in time, for contrast flowing through static vessels and for a beating heart. §5 replaces the fit per patient by a network trained across patients. §6 summarises the trade-offs and gives defaults for a new study.

**Related lectures.** Beer–Lambert attenuation, the log-normalised projection, and the geometry of the C-arm are derived in ar1. Projectors and iterative reconstruction are in ar2, supervised lifting from two views (DeepCA among others) in ar3, Gaussian splats as an alternative representation in ar5, and the metrics and datasets in ar7.

## Background

The terms below are standard background, stated without a source read for this lecture. Terms with a dotted underline have a short definition on hover.

**Networks used here.** Most fields in this lecture use a small multilayer perceptron (MLP) that takes an encoded point. Two store explicit grids instead: the 4D voxel grid of TiAVox and the static part of NerT-CA (§2, §4). The last layer of an MLP sets the range of its output. A sigmoid gives a value between 0 and 1, as for an occupancy, a probability, or an attenuation scaled to a fixed range. A softplus or a ReLU gives a value that is never negative, as for an attenuation without an upper bound. Some methods replace the MLP along a ray by self-attention over the samples of that ray.

**Measures of quality.** Image methods report PSNR in decibels and SSIM. Vessel methods report overlap of binary masks: the Dice score and the centreline Dice, clDice, which favours connected branches. Surface methods report the Chamfer distance and the 95th-percentile Hausdorff distance (HD95) in millimetres. Some papers compute Dice on 2D images made by maximum intensity projection, which is not the same as a 3D overlap. §4 returns to this. Definitions and the pitfalls of each metric belong to ar7.

**Angiographic images.** In digital subtraction angiography (DSA) a mask run before contrast is subtracted from the fill run, so that mainly vessels remain. Coronary angiograms are usually not subtracted, because the heart moves between frames: ribs, spine, and the heart shadow stay in the image (ar1).

**The measured quantity.** ar1 derives the Beer–Lambert law: a ray that enters with intensity $I_0$ leaves with $I = I_0\exp\!\left(-\int \mu\,\mathrm ds\right)$, where $\mu(\mathbf x)$ is the linear attenuation coefficient, and the log-normalised projection $y = -\ln(I/I_0)$ is the line integral of $\mu$. Discretised over a volume $x$ it is linear, $y = A x$, with $A$ the forward projector of ar2. We use $\mu$ for attenuation throughout and $\sigma$ only for NeRF’s density and for occupancies between 0 and 1.

## 1. From volume rendering to the X-ray line integral

**In short.** A camera and an X-ray machine both form an image from rays, but they add up what lies on a ray in different ways. In a photograph, what is in front hides what is behind, so the picture depends on the order of things along the ray. An X-ray detector measures how much of the beam survives the whole path, and that depends only on the total amount of material, not on its order. NeRF, the method that made neural fields popular for photographs, renders with the first rule. Remove colour, remove the dependence on viewing direction, and put the X-ray source behind the volume, and NeRF’s rule turns into the X-ray rule. The price is that a single X-ray says nothing about where along a ray a vessel lies. Depth has to come from other views.

### Two slabs on one ray

Take a ray through two slabs of material. Slab A has optical depth 0.4 (the product of its density and its thickness) and glows with brightness 1. Slab B has optical depth 1.6 and does not glow. A camera at the A side sees light from A, dimmed by nothing in front of it, and nothing from B. Of the light that reaches the camera, the share contributed by A is its weight, $1 - e^{-0.4} = 0.330$. Behind A, slab B would get weight $e^{-0.4}(1 - e^{-1.6}) = 0.535$ if it glowed. Swap the slabs, so that B is in front: now B takes weight 0.798 and A, hidden behind it, only 0.067. The camera sees 0.330 in the first order and 0.067 in the second. The order decides the picture (ours).

An X-ray through the same slabs, from a source on one side to a detector on the other, keeps the fraction $e^{-(0.4 + 1.6)} = 0.135$ of its intensity in either order. Its log signal is $y = 2.0$, the total optical depth. Nothing in the measurement says which slab came first.

### Emission-absorption rendering in NeRF

NeRF represents a scene by a function whose input is a 3D location $\mathbf{x}=(x,y,z)$ and 2D viewing direction $(\theta,\phi)$, and whose output is an emitted color and volume density $\sigma$ [Mildenhall et al. 2020, Section 3 Neural Radiance Field Scene Representation]. The density can be interpreted as the differential probability of a ray terminating at an infinitesimal particle at location $\mathbf x$ [Mildenhall et al. 2020, Section 4 Volume Rendering with Radiance Fields]. The colour of a camera ray $\mathbf r(t) = \mathbf o + t\mathbf d$ is $$
C(\mathbf r) = \int_{t_n}^{t_f} T(t)\,\sigma(\mathbf r(t))\,\mathbf c(\mathbf r(t),\mathbf d)\,\mathrm dt,
\qquad T(t) = \exp\!\left(-\int_{t_n}^{t}\sigma(\mathbf r(s))\,\mathrm ds\right),
$$ where $T(t)$ is the probability that the ray travels from $t_{n}$ to $t$ without hitting any other particle [Mildenhall et al. 2020, Section 4 Volume Rendering with Radiance Fields]. Light emitted at depth $t$ counts in proportion to how much of it survives to the camera.

NeRF evaluates the integral at $N$ samples, drawn by a stratified sampling approach where we partition $[t_{n},t_{f}]$ into $N$ evenly-spaced bins [Mildenhall et al. 2020, Section 4 Volume Rendering with Radiance Fields], with $\delta_i$ the distance between neighbouring samples: $$
\hat C(\mathbf r) = \sum_{i=1}^{N} T_i\,\bigl(1 - e^{-\sigma_i\delta_i}\bigr)\,\mathbf c_i,
\qquad T_i = \exp\!\Bigl(-\sum_{j<i}\sigma_j\delta_j\Bigr).
$$ This is the quadrature rule discussed in the volume rendering review by Max [Mildenhall et al. 2020, Section 4 Volume Rendering with Radiance Fields], and it reduces to traditional alpha compositing with alpha values [Mildenhall et al. 2020, Section 4 Volume Rendering with Radiance Fields] $\alpha_i = 1 - e^{-\sigma_i\delta_i}$. The two-slab example is this sum with $N = 2$.

### Three changes that give the X-ray model

The X-ray image differs from the photograph in three ways.

1.  **No viewing direction.** NeRF already lets the density depend on position only. For X-rays the whole field does: in the words of one X-ray method, the radiodensity only depends on the point position [Cai et al. 2023, Section 3.1 Overall Framework]. The field becomes $\mu(\mathbf x)$, a single number per point.
2.  **No emission.** Tissue does not send light towards the detector, so $\mathbf c_i = 0$ for every sample. Scatter, which does add photons, is ignored here and treated in ar1.
3.  **The source behind the volume.** All light comes from the source at the far end of the ray with intensity $I_0$. NeRF-CA states the assumption: the X-ray source is assumed to emit a constant initial intensity $I_{0}$ independent of the viewing direction [Maas et al. 2024, IV-B Neural Radiance Field for X-ray].

Add to NeRF’s sum a background term, the light that passes all $N$ samples, $T_{N+1}\,I_0$ (ours: NeRF’s equation has no such term, and adding one is the usual way to composite over a background). With changes 1 and 2 the sum vanishes, and what reaches the detector is $$
\hat I(\mathbf r) = I_0\,T_{N+1} = I_0\exp\!\Bigl(-\sum_{i=1}^{N}\mu_i\,\delta_i\Bigr).
$$ This is the synthesis of NAF, which follows Beer’s law: the intensity of an X-ray traversing matter is reduced by the exponential integration of attenuation coefficients on its path [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Attenuation synthesis’]. The product that forms $T_{N+1}$ is the same in either direction along the ray, so it does not matter that the X-ray travels away from the source while the camera ray travels away from the eye. NeRF-CA describes the same step as the absorption-only model, assuming the Beer-Lambert law [Maas et al. 2024, IV-B Neural Radiance Field for X-ray].

Taking logarithms gives $y = -\ln(\hat I/I_0) = \sum_i \mu_i\delta_i$, the discrete line integral of ar1. Two consequences follow.

- **The model is linear in the field.** The log signal is a weighted sum of the $\mu_i$, so the projections of the whole volume are $y = Ax$ as in ar2. NeRF’s colour is not linear in $\sigma$: each weight $T_i\alpha_i$ depends on every sample in front. The attenuation field inherits the linear forward model and replaces only the voxel grid $x$ by a network.
- **The sum forgets the order.** Permuting the samples leaves $y$ unchanged. A vessel can sit anywhere along a ray and give the same pixel, as Figure 1 shows. A neural field does not change this: depth comes only from other views, through the geometry of ar1 and the priors of the field.

**Figure 1.** One ray of 40 samples with a faint background (optical depth 0.03 per sample) and one vessel sample (0.6). Upper strip: NeRF’s weight of each sample, $T_i\alpha_i$, if the vessel glows with brightness 1. Lower strip: the X-ray log signal, the running sum of optical depth. The readout compares the colour NeRF renders with the X-ray log signal. *Try:* move the vessel from the front of the ray (sample 0) to the back (sample 39). NeRF’s colour falls from 0.451 to 0.140 as more background lies in front. The X-ray signal stays 1.77. The ray, densities, and brightness are invented for illustration.

#### Model assumptions and other uses of radiance fields (research level)

All methods in this lecture use the monochromatic, scatter-free model above. Polychromatic spectra, beam hardening, scatter, and the iodine K-edge are treated in ar1. Where a paper’s simulated projections come from the same model it fits, as with projections of segmented volumes made by TIGRE, an open GPU toolbox for cone-beam projection (ar7), in §3, the model error is zero by construction. Their reported accuracy therefore does not test it.

The quadrature is exact when the field is constant within each interval. NeRF’s sampling bins are random within fixed limits, so over many iterations the network is queried at continuous positions. NAF adopts the same stratified sampling method [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Ray sampling’], and the discretised exponent $\sum_i\mu_i\delta_i$ of NAF matches the integral of NeRF-CA in the limit of fine sampling (Maas et al. 2024).

Not every field for X-rays reconstructs attenuation. MedNeRF learns to reconstruct CT projections from a few or even a single-view X-ray [Corona-Figueroa et al. 2022, Abstract] with a generative model of radiance fields, as it adapts Generative Radiance Fields (GRAF) [Corona-Figueroa et al. 2022, I INTRODUCTION]: it renders plausible new projections without claiming a measured volume. The rest of this lecture keeps to fields fitted to, or trained for, the attenuation itself.

## 2. Neural attenuation fields and their encodings

**In short.** A neural attenuation field fits a small network to the projections of one patient: pick rays, ask the network for the attenuation at points along each ray, simulate the pixel, compare it with the measured pixel, and adjust the network. Fed raw coordinates, such a network learns smooth shapes easily and sharp edges slowly. The remedy is to feed it a richer description of each point, an encoding. Fixed sine waves were the first choice. Learned grids at many resolutions, stored in hash tables, cut fitting from more than an hour to minutes, and factorising the grid into vectors and planes saves memory further. Vessels are thin and sharp, so the encoding matters more here than for soft tissue.

### The pipeline of NAF

NAF has four steps (Zha et al. 2022). Points are sampled along each ray, where we divide a ray into $N$ evenly spaced bins and uniformly sample one point at each bin [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Ray sampling’]. Their coordinates are encoded. A small MLP maps each encoded point to an attenuation, and the samples of a ray are combined by the Beer–Lambert sum of §1. The network and the encoding are then trained together: NAF is updated by minimizing the L2 loss between real and synthesized projections [Zha et al. 2022, Section 2.3 Model optimization and output], $$
\mathcal L(\theta) = \sum_{\mathbf r\in\mathcal B}\bigl\|I(\mathbf r) - \hat I_\theta(\mathbf r)\bigr\|^2 ,
$$ over a batch $\mathcal B$ of rays. After training, the network is queried at the centres of any voxel grid to output a volume. Nothing but the patient’s projections and the scanner geometry is used. NeRF itself works the same way, one network per scene: we optimize a separate neural continuous volume representation network for each scene [Mildenhall et al. 2020, Section 5.3 Implementation details].

### Spectral bias of raw coordinates

An MLP fed $(x, y, z)$ directly fits smooth functions first and fine detail late. NeRF cites the finding that deep networks are biased towards learning lower frequency functions [Mildenhall et al. 2020, Section 5.1 Positional encoding], and the analysis of Fourier features shows that a standard MLP fails to learn high frequencies both in theory and in practice [Tancik et al. 2020, Abstract]. A vessel 3 mm wide in a field of view of 20 cm is the kind of high-frequency detail such a network learns last. The remedy is an encoding $\gamma$, applied before the MLP, so that the field becomes $$
\mu(\mathbf x) = f_\theta\bigl(\gamma(\mathbf x)\bigr).
$$ The three encodings below differ only in $\gamma$. Each is written in this form.

### Three encodings

**Fourier features.** NeRF maps each coordinate $p$ to sines and cosines of doubling frequency, $$
\gamma(p) = \bigl(\sin 2^0\pi p,\ \cos 2^0\pi p,\ \dots,\ \sin 2^{L-1}\pi p,\ \cos 2^{L-1}\pi p\bigr),
$$ and we set $L=10$ for $\gamma(\mathbf{x})$ [Mildenhall et al. 2020, Section 5.1 Positional encoding]: 20 numbers per coordinate, 60 for a point (ours). Fourier features enable a multilayer perceptron (MLP) to learn high-frequency functions in low-dimensional problem domains [Tancik et al. 2020, Abstract]. The encoding is fixed, so the MLP has to do all the work: NeRF’s MLP has 8 fully-connected layers (using ReLU activations and 256 channels per layer) [Mildenhall et al. 2020, Section 3 Neural Radiance Field Scene Representation]. In medical imaging, NAF reports, the size of encoder output is set to 256 or greater [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Position encoding’].

**Multiresolution hash grid.** Instant-NGP stores learned feature vectors at the vertices of $L$ grids whose resolutions grow geometrically from $N_{\min}$ to $N_{\max}$ (Müller et al. 2022): $$
\gamma(\mathbf x) = \bigl[\,\mathrm{interp}\bigl(\Theta_l,\ N_l\mathbf x\bigr)\,\bigr]_{l=0}^{L-1},
\qquad N_l = \lfloor N_{\min}\, b^{\,l}\rfloor,\quad b = \exp\!\frac{\ln N_{\max} - \ln N_{\min}}{L-1}.
$$ At each level the point is scaled to the grid, the $2^3$ corners of its cell are looked up in a table $\Theta_l$ of at most $T_{\text{hash}}$ entries with $F$ features each, the corner features are interpolated trilinearly, and the levels are concatenated. With 16 levels from 16 to 512, $b = 1.26$ and the first levels are 16, 20, 25, 32, and 40 (ours). For coarse levels where a dense grid requires fewer than $T$ parameters [Müller et al. 2022, 3. Multiresolution Hash Encoding] (the paper’s $T$ is $T_{\text{hash}}$ here), each vertex has its own entry. Finer levels hash the vertex coordinates into the table, although there is no explicit collision handling [Müller et al. 2022, 3. Multiresolution Hash Encoding]: different vertices share an entry, and when training samples collide in this way, their gradients average [Müller et al. 2022, 3. Multiresolution Hash Encoding, ‘Implicit hash collision resolution’]. Coarse levels thus carry the global shape without collisions, and fine levels carry detail with collisions that rarely coincide at every level for the same pair of points [Müller et al. 2022, 3. Multiresolution Hash Encoding, ‘Implicit hash collision resolution’].

Take the static encoder of VPAL, the cerebral method of §4: 12 levels from resolution 8 to 476 with $b = 1.45$, $T_{\text{hash}} = 2^{19}$, and $F = 8$ [Liu et al. 2024a, Table 3]. The paper writes $H$ for the table size. A level is stored densely while $(N_l + 1)^3 \le 2^{19}$, that is up to $N_l = 79$, which covers the first seven levels, 8 to 74. At the finest level, $477^3$ vertices share $2^{19}$ entries, about 207 vertices per entry. The encoder holds at most $T_{\text{hash}}\,L\,F = 50.3$ million numbers (ours). Figure 2 shows the levels on a vessel.

**Vector-matrix factorisation.** TensoRF writes a $D\times D\times D$ grid as a sum of products of a vector along one axis and a matrix over the other two (Chen et al. 2022). NerT-CA, a coronary method of §4, uses it for its static field, without an MLP (Maas et al. 2025): $$
\mu(\mathbf x) = \sum_{r=1}^{R}\Bigl( v^{X}_r(x)\,M^{YZ}_r(y,z) + v^{Y}_r(y)\,M^{XZ}_r(x,z) + v^{Z}_r(z)\,M^{XY}_r(x,y) \Bigr),
$$ with each factor interpolated at the point. This reduces memory complexity from $\mathcal{O}(N^{3})$ to $\mathcal{O}(N^{2})$ , compared to dense grid representations [Chen et al. 2022, Section 3 CP and VM Decomposition]. NerT-CA chooses a grid size of $D=48$ and maximum rank $R=3$ [Maas et al. 2025, Section 3 Experimental Setup]: $3R(D + D^2) = 21{,}168$ numbers instead of $48^3 = 110{,}592$, a factor of 5.2 (ours). A small rank also makes the field smooth, which suits a static background (§4).

**Figure 2.** The hash grid of VPAL’s static encoder on a vessel. Left: one level of the grid drawn over a slice through a vessel, with the four corners whose features are interpolated for the marked point. Right: the number of grid vertices per level against the table size $2^{19}$ (log scale). *Try:* step through the levels. Up to level 7 (resolution 74) every vertex has its own entry. From level 8 (107) on, vertices outnumber entries, up to about 207 per entry at level 12 (476). The slice and the vessel are drawn in 2D for clarity. The counts are for the 3D grid.

### Effect of the hash encoding

NAF replaced the Fourier encoding by a hash grid. Its encoder produces much smaller outputs (32 in their setting) [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Position encoding’], the MLP shrinks to four fully connected layers, the first three 32 channels wide [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Attenuation coefficient prediction’], and the authors note that our network is $10\times$ smaller [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Attenuation coefficient prediction’] than that of IntraTomo3D, an example of frequency-encoding deep learning methods [Zha et al. 2022, Section 3.1 Experimental settings, ‘Baselines’]. Training took within 10-40 minutes [Zha et al. 2022, Section 1 Introduction], while IntraTomo3D requires more than one hour to train the network [Zha et al. 2022, Section 3.2 Results, ‘Time’]. NAF’s argument for a sparse encoding fits anatomy: attenuation coefficients remain approximately uniform inside one medium but vary between different media [Zha et al. 2022, Section 2.2 Neural attenuation fields, ‘Position encoding’].

The comparison below uses 50 projections with 3% noise in the range of 180° [Zha et al. 2022, Section 3.1 Experimental settings, ‘Data’], simulated with TIGRE [Zha et al. 2022, Section 3.1 Experimental settings, ‘Data’], an open GPU toolbox for cone-beam projection (ar7), from public CT volumes, plus one real acquisition, a silicon aortic phantom with GE C-arm Medical System [Zha et al. 2022, Section 3.1 Experimental settings, ‘Data’] with 50 of its projections used [Zha et al. 2022, Section 3.1 Experimental settings, ‘Data’]. The baselines are FDK, the filtered back-projection for cone beams, and SART, an iterative algebraic method (both ar2). The numbers are the paper’s own.

| Method                | Abdomen, PSNR/SSIM                   | Aortic phantom, PSNR/SSIM            |
|-----------------------|--------------------------------------|--------------------------------------|
| FDK                   | 22.39/.59 [Zha et al. 2022, Table 2] | 12.11/.21 [Zha et al. 2022, Table 2] |
| SART                  | 31.38/.92 [Zha et al. 2022, Table 2] | 27.31/.77 [Zha et al. 2022, Table 2] |
| IntraTomo3D (Fourier) | 30.43/.90 [Zha et al. 2022, Table 2] | 29.38/.82 [Zha et al. 2022, Table 2] |
| NAF (hash grid)       | 34.45/.95 [Zha et al. 2022, Table 2] | 30.34/.88 [Zha et al. 2022, Table 2] |

NAF and baselines at 50 views: simulated over 180° for the abdomen, from −103° to 93° [Zha et al. 2022, Section 3.1 Experimental settings, ‘Data’] on the C-arm for the aortic phantom.

The hash grid wins in both columns, but by less on the phantom than on the simulated abdomen, and the phantom is the only real acquisition. The frequency encoder can also fail outright. With two coronary projections of the right coronary artery (RCA) and left anterior descending (LAD) artery [Wang et al. 2024 (NeCA), 2.1. Dataset], the authors of NeCA replaced their hash encoder by a frequency encoder, and the model could not reconstruct any vessels for every case of the RCA and LAD datasets under 5000 iterations [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions].

#### Attention along the ray and other refinements (research level)

**Line-segment attention.** NAF’s MLP sees each sample alone. SAX-NeRF argues that the MLP model treats each sampled point on an X-ray equally [Cai et al. 2023, Section 3.2 Line Segment-based Transfomer] and replaces it by a transformer that captures internal structural dependencies by computing self-attention within each line segment of an X-ray [Cai et al. 2023, Section 3.2 Line Segment-based Transfomer], called line-segment-based multi-head self-attention (LS-MSA). With $N$ samples of $C$ features, $k$ heads, and $M$ segments, attention over the whole ray costs $2N^2C$. Within each segment SAX-NeRF attends across channels, not across samples: each head forms a $d_h\times d_h$ map from the $N/M$ samples of its segment, with $d_h = C/k$ [Cai et al. 2023, Section 3.2 Line Segment-based Transfomer]. Each of the $kM$ pairs of head and segment needs two matrix products, one to form the map and one to apply it, and together they cost $2kMd_{h}^{2}\frac{N}{M}=2Nk(\frac{C}{k})^{2}=\frac{2NC^{2}}{k}$ [Cai et al. 2023, Section 3.2 Line Segment-based Transfomer]. $M$ cancels, and $\mathcal{O}(\text{LS-MSA})$ is linear to $N$ [Cai et al. 2023, Section 3.2 Line Segment-based Transfomer]. The ratio of the two is $Nk/C$: with the 320 samples per ray of SAX-NeRF and, for illustration, $C = 64$ and $k = 4$, it is 20 (ours; the paper does not report $C$ and $k$). The paper reports only requiring 3.41% of vanilla Transformer’s computational complexity [Cai et al. 2023, Section 4.3 Ablation Study]. The best segment count was $M$ = 160 [Cai et al. 2023, Section 4.3 Ablation Study], which with 320 points along each X-ray [Cai et al. 2023, Section 4.1 Experimental Settings] means segments of two samples: each attention map is computed from two neighbouring samples, not from long stretches of the ray.

On a scene named “aneurism”, taken from a public visualisation collection [Cai et al. 2023, Section 4.1 Experimental Settings], the paper’s CT reconstruction table gives 37.73 dB for NAF and 41.46 dB for SAX-NeRF [Cai et al. 2023, Table 2], with 50 [Cai et al. 2023, Section 4.1 Experimental Settings] TIGRE projections over 180° [Cai et al. 2023, Section 4.1 Experimental Settings]. Several NAF entries in this table equal the values NAF reported for itself. NAF’s abdomen value, 34.45 dB [Cai et al. 2023, Table 2], is the one in the table above. Its chest value, 33.05 dB [Cai et al. 2023, Table 2], and the FDK chest value, 22.89 dB, are those of NAF’s own table [Zha et al. 2022, Table 2] (not shown above). Not every entry matches: FDK on the abdomen is 22.63 dB [Cai et al. 2023, Table 2] here and 22.39 dB [Zha et al. 2022, Table 2] in NAF’s table. The simulation settings are the same, but neither text says whether the NAF values were rerun or copied (Cai et al. 2023) (Zha et al. 2022).

**Other ways to make fields cheaper.** NeAT combines neural features with an adaptive explicit representation [Rückert et al. 2022, Abstract], which skips empty space [Rückert et al. 2022, Abstract]. NeRP starts the fit from a prior scan of the same patient: it embeds the internal information of the prior image into the weights of MLP [Shen et al. 2021, Different Approaches for Deep Learning-based Medical Image Reconstruction], so that no large-scale data is required to train the NeRP except for a prior image and sparsely sampled measurements [Shen et al. 2021, NeRP: Implicit Neural Representation Learning with Prior Embedding for Sparsely Sampled I…]. For angiography, a pre-interventional CT angiogram could play the role of the prior. None of the studies reviewed here tests this.

## 3. Two coronary views at clinical angles

**In short.** With two X-ray views, each vessel point lies somewhere on one ray from each view, and the point is where the two rays cross. Rays have a width, a pixel, so the crossing is a small cell. At right angles the cell is as long as it is wide. As the angle between the views narrows, the cell stretches along the rays, and two vessels can produce crossings where there is no vessel at all, so-called ghosts. A field fitted only to the two images then smears vessels along the rays. NeCA fitted a hash-grid field to two coronary views and worked well at right angles. NeCA++ added two penalties, one against changes along the rays and one against values that are neither vessel nor background, and kept much of the accuracy at clinical angles. All tests so far use projections simulated from CT segmentations.

### Intersection cell of two views

Two views give each vessel point two lines of sight. With pixels of width $w$ and an angle $\theta$ between the central rays, the region seen by one pixel of each view is a rhombus whose extent along either ray is $w/\sin\theta$ (ours). At 90° the extent is one pixel. In the four settings of NeCA++ for the right coronary artery (RCA), orthogonal (0,0)/(0,90); large (40,-20)/(0,30); medium (40,0)/(0,30); small (40,0)/(20,20) [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Datasets and Angle Configuration’] as (primary, secondary) angle pairs, the angles between the central rays are 90°, 63.1°, 48.4°, and 28.0° with the angle convention of ar1 (ours). The cell is then 1, 1.12, 1.34, and 2.13 pixels long (ours). For the left coronary settings, orthogonal (0,0)/(0,90); large (-30,0)/(40,30); medium (-30,0)/(0,40); small (-30,0)/(-40,30) [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Datasets and Angle Configuration’], the angles are 90°, 72.8°, 48.4°, and 31.5° (ours).

Length alone is not the main problem. Two vessel points that are separated in both images create four crossings, two of them ghosts that satisfy both images equally well (ar2 derives the triangulation error and the ghosts in general). The projection loss cannot tell them apart. NeCA++ says it fails to fix the 3D shape due to overlaying the information of voxels along the X-ray beam at a pixel [Meng et al. 2026, Section 2.3 Vessel-specific Structural Regularisation]. Figure 3 shows both effects.

**Figure 3.** Two vessel points seen by two views in one plane. Each view sees each point through a band one pixel wide, and the bands cross in cells. Filled cells contain a vessel. Outlined cells are ghosts, consistent with both images but empty. *Try:* switch from the orthogonal setting to the small one. The cells grow from 1 to 2.13 pixels along the rays, and the ghost cells slide far along the rays, in depth, while both pairs still explain the two images exactly. A field fitted to the images alone can place the vessels at either pair. The geometry is a 2D sketch with parallel rays. The four angles are those of the NeCA++ settings for the right coronary artery, under the angle convention of ar1.

### NeCA: a hash-grid field for two views

NeCA fits a field of the type of §2 to two simulated coronary projections: a hash grid [Wang et al. 2024 (NeCA), 2.2. Proposed Model, ‘2.2.2. Multiresolution Hash Encoding’], an eight-layer residual MLP [Wang et al. 2024 (NeCA), 2.2. Proposed Model, ‘2.2.3. Residual MLP’], a sigmoid output [Wang et al. 2024 (NeCA), 2.2. Proposed Model, ‘2.2.3. Residual MLP’] read as occupancy, and a differentiable cone-beam projector. The volumes are segmented coronary trees from coronary CT angiography (CCTA), and for each CCTA data point, we generate only two projections [Wang et al. 2024 (NeCA), 2.1. Dataset], with a uniform attenuation of 1 assumed for the coronary tree [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions]. There is no background: the simulated image contains only the tree. Orthogonal views did best: NeCA fitted to two orthogonal projections, NeCA (90°), performed consistently better than NeCA fitted to two clinical-angle projections [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions]. A fit took around one hour [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions].

### NeCA++: two penalties and an active region

NeCA++ keeps the occupancy field, $\sigma_\theta(\mathbf p) = \mathrm{sigmoid}(f_\theta(\gamma(\mathbf p)))$ with a hash encoding and network weights $\theta$ (from here on $\theta$ denotes the weights, not the angle between the views), and optimises network parameters specifically for each pair of 2D projections [Meng et al. 2026, Section 2.1 Implicit Field Representation and Reconstruction Network]. Its loss has three terms, each written over the $N$ voxel centres $\mathbf p$ of the volume and the beams $j$ of views $v$: $$
\mathcal L = \underbrace{\sum_{v}\|\hat Y_v - Y_v\|_2^2}_{L_{\text{proj}}}
+ \lambda_{\text{ray}}\underbrace{\frac1N\sum_v\sum_j\sum_k \frac{\partial\sigma_\theta(\mathbf p_k)}{\partial\hat{\mathbf r}_{vj}}}_{L_{\text{ray}}}
+ \lambda_{\text{bin}}\underbrace{\frac1N\sum_i \sigma_\theta(\mathbf p_i)\bigl(1-\sigma_\theta(\mathbf p_i)\bigr)}_{L_{\text{bin}}},
$$ where $\lambda_{\text{ray}}=7.5$ and $\lambda_{\text{bin}}=2$ are weighting factors experimentally selected [Meng et al. 2026, Section 2.3 Vessel-specific Structural Regularisation]. The projections $\hat Y_v$ are rendered using a differentiable cone-beam projector implemented with TIGRE [Meng et al. 2026, Section 2.1 Implicit Field Representation and Reconstruction Network], an open GPU toolbox for cone-beam projection (ar7).

- **The ray term** penalises change of occupancy along the direction of each beam, the direction in which §1 says the data are silent. It acts against the elongated smears of Figure 3.
- **The bimodal term** is largest at $\sigma = 0.5$ and zero at 0 and 1, so it pushes values away from the middle, while suppressing influence of ambiguous $\sigma_{\theta}$ , i.e. $\sigma_{\theta}\rightarrow 0.5$ , using a bimodal density penalty [Meng et al. 2026, Section 2.3 Vessel-specific Structural Regularisation]. Its gradient with respect to the network’s output before the sigmoid, the logit $z$, is $(1-2\sigma)\,\sigma(1-\sigma)$ (ours). At $\sigma = 0.3$ it is 0.084, at 0.1 it is 0.072, and at 0.5 it is zero. It is largest, 0.096 in magnitude, at $\sigma = 0.211$ and 0.789. So the penalty does not move a value that sits at 0.5 and moves values near it slowly: the projection and ray terms must first decide which side a voxel belongs to. The authors found that the penalty used alone degrades performance because it amplifies outliers under sparse supervision [Meng et al. 2026, Section 3.3 Ablation Study].
- **The active region** saves time. A first stage fits a coarse field with only the first hash levels. Then a $3\times 3\times 3$ morphological dilation is applied [Meng et al. 2026, Section 2.2 Multi-stage Optimisation of Hash Encoding] to its binarised result [Meng et al. 2026, Section 2.2 Multi-stage Optimisation of Hash Encoding], and the second stage optimises only inside this region while the number of active hash encoding levels increases monotonically from the lowest level to higher-resolution hash levels [Meng et al. 2026, Section 2.2 Multi-stage Optimisation of Hash Encoding]. This cut the time from 632 s to 58 s per case [Meng et al. 2026, Section 3.3 Ablation Study], a factor of 10.9 (ours).

### Results at four angles

NeCA++ evaluates on 40 ImageCAS cases, 40 ASOCA cases [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Datasets and Angle Configuration’], and 100 synthetic right coronary arteries [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Datasets and Angle Configuration’], where 2D X-ray projections are generated from 3D volumes using TIGRE [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Datasets and Angle Configuration’], at a grid of $80\times 80\times 80$ [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’]. The supervised DeepCA (ar3) was fine-tuned: 75% of the data are used for fine-tuning and the remaining 25% for testing [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’], on right coronary arteries only [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’], so its row covers a different, smaller set of test cases. All numbers are from the NeCA++ paper, which also ran the baselines.

| ImageCAS, Dice                | Orthogonal (90°)                  | Large (63°)                       | Medium (48°)                      | Small (28°)                       |
|-------------------------------|-----------------------------------|-----------------------------------|-----------------------------------|-----------------------------------|
| NeCA                          | 0.966 [Meng et al. 2026, Table 1] | 0.569 [Meng et al. 2026, Table 1] | 0.688 [Meng et al. 2026, Table 1] | 0.568 [Meng et al. 2026, Table 1] |
| NeCA++                        | 0.909 [Meng et al. 2026, Table 1] | 0.917 [Meng et al. 2026, Table 1] | 0.842 [Meng et al. 2026, Table 1] | 0.777 [Meng et al. 2026, Table 1] |
| NerT-CA (dynamic, §4)         | 0.582 [Meng et al. 2026, Table 1] | 0.581 [Meng et al. 2026, Table 1] | 0.537 [Meng et al. 2026, Table 1] | 0.451 [Meng et al. 2026, Table 1] |
| DeepCA (supervised, RCA only) | 0.582 [Meng et al. 2026, Table 1] | 0.593 [Meng et al. 2026, Table 1] | 0.593 [Meng et al. 2026, Table 1] | 0.628 [Meng et al. 2026, Table 1] |

Dice on ImageCAS by angular setting. The angles between central rays are ours, for the right coronary settings (Meng et al. 2026). DeepCA’s own paper reports, on its own simulated test set and geometry, an overlap with a 1 mm tolerance, Ot(1), of 64.21% [Wang et al. 2024 (DeepCA), Table 1], a measure that is equivalent to the Dice score when $d=0$ [Wang et al. 2024 (DeepCA), Section 4.3 Metrics] (ar3).

First, NeCA collapses as soon as the views leave 90°, which is the depth argument of Figure 3 at work. Second, NeCA++ loses less: from 0.909 to 0.777 on ImageCAS, and on ASOCA from 0.992 to 0.932 [Meng et al. 2026, Table 1]. Third, overlap is not connectivity: on ImageCAS at the small angle DeepCA’s clDice is 0.904 [Meng et al. 2026, Table 1] against 0.752 [Meng et al. 2026, Table 1] for NeCA++, although its Dice is lower. In this comparison the network trained on many trees kept branches better connected, and the field fitted to two images overlapped more of the vessels.

The ablation, averaged over the datasets, names the ray term as the main factor: $L_{\text{ray}}$ is the primary factor driving performance gains under small angular separations [Meng et al. 2026, Section 3.3 Ablation Study]. Without it, Dice at the large angle fell to 0.502 [Meng et al. 2026, Table 2], below NeCA’s 0.587 [Meng et al. 2026, Table 2], against 0.944 [Meng et al. 2026, Table 2] for the full method.

#### Resolution, simulation, and the form of the ray term (research level)

**Resolution.** The $80^3$ grid is coarse for coronary arteries, and the authors caution that the reported metrics may partly benefit from the coarser representation [Meng et al. 2026, Section 3.2 Results]. Upsampled and compared with $256^3$ ground truth, NeCA++ reached Dice scores of 0.71 on ImageCAS and 0.78 on ASOCA [Meng et al. 2026, Section 3.2 Results].

**Simulation.** The inputs are segmented trees projected with the same kind of projector the method fits, without background, motion, or noise from a real C-arm. NeCA’s authors state that the 3D coronary tree reconstruction based on real X-ray projections with contrast injected and different vessel conditions needs to be explored further [Wang et al. 2024 (NeCA), 4. Discussions and Conclusions]. A related coronary method, PIINN, works from computed tomography angiography (CCTA)–derived segmentations [AboArab et al. 2026 (abstract), Abstract], not from X-ray projections, and is outside this lecture.

**The ray term as printed.** The paper writes $L_{\text{ray}}$ as a signed sum of directional derivatives along each beam. If the derivatives are taken as differences between neighbouring samples, the signed sum along a beam telescopes to the difference of its end values, which is zero for a beam that starts and ends in empty space (ours). A working penalty must use magnitudes or squares. The text does not say which, and the code was not read for this lecture.

**Run time of NeCA.** NeCA’s own paper reports about an hour per case at its resolution, and the NeCA++ ablation lists 633 s [Meng et al. 2026, Table 2] for NeCA run at $80^3$ [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’] (Wang et al. 2024 (NeCA)). The two times are not for the same grid.

## 4. Fields that change in time

**In short.** Angiograms are taken while things change. In cerebral digital subtraction angiography (DSA) the vessels stay put but the contrast flows in and out. In coronary angiography the arteries also move with every heartbeat, in front of a background that moves as well, the heart and the ribs. A field that ignores time is fitted to images that disagree with each other. One answer stores a value for every place and every moment. Another splits the field into a part that never changes and a part that does, and lets the changing part be small. In the one comparison on real patients, VPAL’s gated split was more accurate than a grid that stores every moment. The split needs a rule for which part a point belongs to, otherwise each part can explain anything. The four methods below differ mainly in that rule. They have been tested on real cerebral DSA, and for beating coronaries only on digital phantoms.

### One form for four methods

All four write the attenuation as a function of position and time, built from a static part and a dynamic part. NeRF-CA and NerT-CA index time by a learned code $\tau_i$ for cardiac phase $i$, taken from the electrocardiogram (ECG) [Maas et al. 2025, Section 2.1 Neural and Tensorial Representations] (Maas et al. 2024). The DSA methods use the acquisition time $t$.

$$
\begin{aligned}
\text{TiAVox:}\quad & \mu(\mathbf x, t) = \mathrm{interp}_t\bigl(G(\mathbf x)\bigr), && G(\mathbf x)\in\mathbb R^{N_t}\ \text{per voxel},\\
\text{NeRF-CA:}\quad & \mu(\mathbf x, \tau_i) = \mu_s(\mathbf x) + \mu_d(\mathbf x, \tau_i), && \text{plus a penalty on mixed points},\\
\text{NerT-CA:}\quad & \mu(\mathbf x, \tau_i) = \mu_{\text{VM}}(\mathbf x) + \mu_d(\mathbf x, \tau_i), && \mu_{\text{VM}}\ \text{of low rank (§2)},\\
\text{VPAL:}\quad & \mu(\mathbf x, t) = \bigl(1 - p(\mathbf x)\bigr)\,\mu_s(\mathbf x) + p(\mathbf x)\,\mu_d(\mathbf x, t), && p(\mathbf x)\in(0,1).
\end{aligned}
$$

**TiAVox** does not split. It is a learnable 4D voxel grid, wherein each voxel denotes the attenuation coefficient pertinent to its corresponding position and time [Zhou et al. 2023, Section 2.1 The overall framework of TiAVox], and it is devoid of any neural network [Zhou et al. 2023, Section 2.3 Time-aware attenuation voxels]. Every voxel, background included, carries $N_t$ values, and points between them are found by temporal linear interpolation [Zhou et al. 2023, Figure 3].

**NeRF-CA** splits by a sum and adds a rule: a position in space should be occupied by the static or dynamic scene but never by both [Maas et al. 2024, IV-D Dynamic Reconstruction Components]. It penalises the binary entropy [Maas et al. 2024, IV-D Dynamic Reconstruction Components] of the ratio $w = \mu_d/(\mu_d + \mu_s)$, which is zero only when $w$ is 0 or 1. The phase code is tied to the heartbeat: we instead represent $\tau_{i}$ as a cardiac phase in the cycle [Maas et al. 2024, IV-C Static and Dynamic Scene Decomposition], so that views taken at different moments but the same phase share one shape.

**NerT-CA** replaces NeRF-CA’s static network by the factorised grid of §2 and drops the hard rule. Low-rank components are assumed to be stationary and low-frequency, whereas sparse components are assumed to be dynamic with minimal non-zero attenuation values [Maas et al. 2025, Section 2.2 Low-rank and Sparse Decomposition]. Its authors argue against the hard rule: given the sparsity of coronary structures, this can lead to missing vessels in reconstructions [Maas et al. 2025, Section 2.2 Low-rank and Sparse Decomposition].

**VPAL** adds a third field, a vessel probability $p(\mathbf x)$ that does not depend on time, because contrast agents only flow within anatomically static vessels during the DSA scanning process [Liu et al. 2024a, Section 3.2 Vessel Probability Guided Attenuation Learning, ‘3.2.2 Vessel Probability Fie…].

### Gradient routing between the parts

The four forms differ most in how an error at a point is shared between the two parts. With the plain sum, a change in either part changes $\mu$ by the same amount: $\partial\mu/\partial\mu_s = \partial\mu/\partial\mu_d = 1$. VPAL notes that the two then contribute equally [Liu et al. 2024a, Section 3.2 Vessel Probability Guided Attenuation Learning, ‘3.2.1 Naive Solution’], and that in the background these static points will always modify the dynamic attenuation field [Liu et al. 2024a, Section 3.2 Vessel Probability Guided Attenuation Learning, ‘3.2.1 Naive Solution’]. With the gate, $$
\frac{\partial\mu}{\partial\mu_s} = 1 - p,\qquad \frac{\partial\mu}{\partial\mu_d} = p,\qquad \frac{\partial\mu}{\partial p} = \mu_d - \mu_s .
$$ Where $p = 0.9$, nine tenths of the error reaches the dynamic field and one tenth the static one (ours). The probability itself grows where the dynamic field explains the data better than the static one. To stop $p$ from spreading everywhere, VPAL adds the mean of $p$ over random points [Liu et al. 2024a, Section 3.3 Model Optimization, ‘3.3.3 Vessel Probability Regularization’] as a penalty, to drive the vessel probability generally towards zero, appearing only in necessary locations [Liu et al. 2024a, Section 3.3 Model Optimization, ‘3.3.3 Vessel Probability Regularization’]. Without it, setting $p = 1$ everywhere would turn the model back into a single dynamic field. Figure 4 shows the routing on a toy profile.

**Figure 4.** A static and a dynamic field along one line through the head. A bone-like bump is static, and a vessel fills with contrast and washes out over time. Upper panel: the composite attenuation at the chosen time, split into its static (slate) and dynamic (magenta) contributions: $\mu_s$ and $\mu_d$ for the plain sum, $(1-p)\mu_s$ and $p\mu_d$ for the gate, so that with the gate the static band almost vanishes inside the vessel. Lower panel: the share of an error at each point that reaches each field. *Try:* switch between the plain sum and the gated form. With the sum both fields receive the whole error everywhere; with the gate the static field is updated outside the vessel and the dynamic field inside it. Then move the time: only the dynamic part changes. The profile, the bolus curve, and $p$ are invented for illustration.

### Cerebral DSA: TiAVox and VPAL

TiAVox was tested on eight patients [Zhou et al. 2023, Section 3.1 Data and experiment setting], and for each patient data, a total of 133 2D projection images were recorded [Zhou et al. 2023, Section 3.1 Data and experiment setting]. The reference is the scanner’s reconstruction from all 133 views by FDK, the filtered back-projection for cone beams (ar2), a 3D reconstruction (gold standard) [Zhou et al. 2023, Section 3.1 Data and experiment setting], but the 133-view FDK 3D results (the gold standard) and the reconstructed results do not align precisely [Zhou et al. 2023, Section 3.1 Data and experiment setting], so a 3D quantitative evaluation using the PSNR metric is unfeasible [Zhou et al. 2023, Section 3.3 Reconstruction from clinically collected images], and we can not access 4D DSA images [Zhou et al. 2023, Section 3.1 Data and experiment setting]. The clinical numbers are therefore for 2D views held out from training. At 30 training views the PSNR of held-out views was 31.23 for TiAVox [Zhou et al. 2023, Table 2], 26.79 for NAF [Zhou et al. 2023, Table 2], and 28.23 for DirectVoxGo [Zhou et al. 2023, Table 2], with training times of 4.9 min, more than 30 min, and 21.1 min.

VPAL is the larger study: 30 real-world patient cases acquired from two independent clinical centers [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’], with source-to-object and source-to-detector distances of 750 $\mathrm{mm}$ and 1200 $\mathrm{mm}$ [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’]. The reference is the scanner’s own reconstruction from all 133 views, and these volumes are not fully accurate and have imperfections [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’]. Voxel values could not be compared directly, so the authors adopt a more reliable surface mesh-based evaluation [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.4 Evaluation Metrics’], by the Chamfer distance and the 95th-percentile Hausdorff distance (HD95), and the dynamic methods are evaluated on the time-averaged reconstructions [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.4 Evaluation Metrics’]. At 30 views in the first centre:

| Method | Chamfer distance (mm)                    | HD95 (mm)                                 | PSNR of held-out views (dB)              |
|--------|------------------------------------------|-------------------------------------------|------------------------------------------|
| FDK    | 30.26 ± 4.95 [Liu et al. 2024a, Table 4] | 87.66 ± 11.02 [Liu et al. 2024a, Table 4] | –                                        |
| NAF    | 7.40 ± 2.65 [Liu et al. 2024a, Table 4]  | 31.85 ± 18.90 [Liu et al. 2024a, Table 4] | 28.37 ± 0.98 [Liu et al. 2024a, Table 4] |
| TiAVox | 1.99 ± 0.67 [Liu et al. 2024a, Table 4]  | 5.00 ± 3.34 [Liu et al. 2024a, Table 4]   | 32.24 ± 1.27 [Liu et al. 2024a, Table 4] |
| VPAL   | 1.30 ± 0.15 [Liu et al. 2024a, Table 4]  | 2.55 ± 0.90 [Liu et al. 2024a, Table 4]   | 33.71 ± 1.38 [Liu et al. 2024a, Table 4] |

30 views, Wuhan Union Hospital cases [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’], against the scanner’s 133-view reconstruction. All numbers are from the VPAL paper, which ran the baselines (Liu et al. 2024a). A rerun by the 4DRGS authors on their own 15 patient cases [Liu et al. 2024c, Section 4.1 Experimental Settings] gives VPAL a Chamfer distance of 1.79 mm [Liu et al. 2024c, Table 2] at 30 views (ar5).

The static NAF, fitted to images in which the contrast changes, is far behind both dynamic methods. In the ablation, run with 40 input views on the Wuhan Union Hospital (WUH) cases [Liu et al. 2024a, Section 4.4 Ablation Study], the plain sum gave a Chamfer distance of 3.04 mm [Liu et al. 2024a, Table 8], adding the probability field 1.37 mm [Liu et al. 2024a, Table 8], and the full method with coarse-to-fine training and temporal smoothing 1.28 mm [Liu et al. 2024a, Table 8]. Most of the gain comes from the gate. The cost is time, at 40 views: 2h2m for VPAL against 6m48s for TiAVox and 33m12s for NAF [Liu et al. 2024a, Table 7], so the authors position it for non-acute workflows including preoperative planning and hemodynamic analysis [Liu et al. 2024a, Section 4.3 Experimental Results, ‘4.3.4 Efficiency Analysis’].

### Beating coronaries: NeRF-CA and NerT-CA

Both coronary methods were tested on digital phantoms of coronary angiography (CA), the XCAT phantom and the MAGIX 4D CT angiogram, with realistic CA data of the left coronary artery (LCA) [Maas et al. 2025, Section 3 Experimental Setup] and ten frames per angiogram, one per cardiac phase [Maas et al. 2024, V-A Datasets]. The phantoms intentionally exclude complex characteristics of real clinical CA data, such as blood vessel contrast inhomogeneity, lack of cardiac synchronization among views, and respiratory motion [Maas et al. 2024, V-A Datasets], and contrast is simulated using higher attenuation values in segmented areas [Maas et al. 2024, V-A Datasets]. Unlike the projections of §3, these contain a background, and in it the heart and ribs also experience motion [Maas et al. 2024, IV-D Dynamic Reconstruction Components], and in MAGIX each scan also includes varying contrast in the background [Maas et al. 2024, V-A Datasets], because contrast reaches the whole body during a CT angiogram.

The Dice score (DSC) is not a 3D overlap: this DSC score is computed by thresholding the maximum intensity projection of the predicted attenuation values [Maas et al. 2025, Section 3 Experimental Setup], on held-out 2D views, averaged over 40 views (four validation views at each of ten time steps) [Maas et al. 2025, Section 3 Experimental Setup]. All numbers below are from the NerT-CA paper, which ran all methods.

| Phantom, views | NeRF-CA DSC                      | NerT-CA DSC                      | SAX-NeRF DSC (static)            |
|----------------|----------------------------------|----------------------------------|----------------------------------|
| XCAT, 3        | 0.41 [Maas et al. 2025, Table 1] | 0.75 [Maas et al. 2025, Table 1] | 0.00 [Maas et al. 2025, Table 1] |
| XCAT, 4        | 0.76 [Maas et al. 2025, Table 1] | 0.84 [Maas et al. 2025, Table 1] | 0.00 [Maas et al. 2025, Table 1] |
| MAGIX, 3       | 0.82 [Maas et al. 2025, Table 1] | 0.88 [Maas et al. 2025, Table 1] | 0.00 [Maas et al. 2025, Table 1] |
| MAGIX, 4       | 0.81 [Maas et al. 2025, Table 1] | 0.90 [Maas et al. 2025, Table 1] | 0.00 [Maas et al. 2025, Table 1] |

Masked vessel Dice on maximum intensity projections of held-out views (Maas et al. 2025).

The static baselines fail: the baselines yield degenerate reconstructions due to background distractions, except NeRF-CA [Maas et al. 2025, Section 4 Results and Discussion]. They were built for many views of a still object, not for three views of a moving one. NerT-CA’s gain in time is larger than its gain in Dice, both in training and in rendering, measured in frames per second (FPS): NeRF-CA requires 361 minutes for training and runs at $0.5$ FPS, while our method trains in 37 minutes and runs at $2$ FPS [Maas et al. 2025, Section 4 Results and Discussion], a factor of 9.8 in training (ours).

#### Sampling, occlusion, and regulariser ablations (research level)

The coronary methods add two more tools against the extreme sparsity of three or four views. NeRF-CA samples rays where pixels vary over the sequence: we calculate a sampling probability map based on the variance of each pixel value across the frames of one angiogram sequence [Maas et al. 2024, IV-D Dynamic Reconstruction Components]. And it penalises dynamic density near the source, because otherwise the fit can place structures in front of the camera that are correct for the training views but do not correctly generalize to new viewpoints [Maas et al. 2024, IV-E Sparse-view Reconstruction Components]. NerT-CA keeps this occlusion penalty: it penalizes density near the X-ray source to prevent floaters near the camera [Maas et al. 2025, Section 2.3 Low-rank and Sparse-view Regularizations].

NerT-CA’s ablation at three views shows that the regularisers matter on one phantom and hardly on the other. Without total variation and the occlusion penalty, XCAT’s Dice fell to 0.09 while MAGIX kept 0.84 [Maas et al. 2025, Table 2], against 0.75 and 0.88 [Maas et al. 2025, Table 2] with all of them, and the authors note that for the lower-resolution MAGIX dataset, improvements are smaller [Maas et al. 2025, Section 4 Results and Discussion]. PSNR does not track Dice in these tables: on MAGIX at three views NeRF-CA has the higher PSNR, 18.46 [Maas et al. 2025, Table 1] against 14.97 [Maas et al. 2025, Table 1].

Two further limits apply. First, the ECG phase code assumes that each phase has one shape in every view, and NeRF-CA states that it assumes synchronous motion with the ECG signal across viewpoints, which cannot be assumed in clinical data [Maas et al. 2024, VI Discussion and Conclusion]. Second, outside its design the method breaks down: run by NeCA++ on two static projections, NerT-CA exhibits discontinuities and spurious vessels under two inputs [Meng et al. 2026, Section 3.2 Results]. That test used no motion and no background, so it says more about two views than about the method’s dynamic model.

TiAVox’s simulated test is not a test of dynamics. For simulated images a temporal resolution of 1 [Zhou et al. 2023, Section 3.2 Implementation details] was used, and the authors acknowledge the absence of contrast agent effects in this scenario [Zhou et al. 2023, Section 3.1 Data and experiment setting]. Its high 3D score, 41.40 dB at 10 views [Zhou et al. 2023, Table 3], is therefore for a static volume projected with the model it fits. VPAL in turn states that single-plane and bi-plane acquisitions, common in coronary artery examinations, are beyond our scope [Liu et al. 2024a, Section 5.1 Clinical Validation and Evaluation Limitations].

## 5. Fields trained across patients

**In short.** Every method so far starts from scratch for each patient and needs minutes to hours. A feed-forward field is trained once on hundreds of CT scans with simulated projections. For a new patient it reads the projections with an image network, and for any point in space it looks up the image features where that point projects in each view and turns them into an attenuation. That takes seconds. The price is a training set, views taken like those of the training set, and the risk that a new patient looks unlike the training set. Neither feed-forward method in this lecture has been tested on angiograms.

### Querying projections at a point

DIF-Net keeps the coordinate query of a field but conditions it on the projections, so that the reconstruction problem can be reformulated as regressing the intensity value of an arbitrary point $p$ in the 3D space from $K$ projections [Lin et al. 2023, Section 2.1 Intensity Field]: $$
\mu(\mathbf x) = g\Bigl(\mathrm{fuse}\bigl(\pi(F_1, \varphi_1(\mathbf x)),\ \dots,\ \pi(F_K, \varphi_K(\mathbf x))\bigr)\Bigr).
$$ A 2D network turns each projection into a feature map $F_k$. The point is projected into view $k$ by the cone-beam geometry $\varphi_k$ (the projection matrix of ar1), and the projected coordinates are used for querying view-specific features [Lin et al. 2023, Section 2.2 DIF-Net: Deep Intensity Field Network] from $F_k$ by bilinear interpolation [Lin et al. 2023, Section 2.2 DIF-Net: Deep Intensity Field Network] $\pi$. The $K$ features are combined by a fusion function, written $\mathrm{fuse}$ here (the paper’s symbol is $\delta$, which this lecture keeps for the sample spacing of §1), that in general should be a set function and can be implemented with a pooling layer (e.g., max/avg pooling) [Lin et al. 2023, Section 2.2 DIF-Net: Deep Intensity Field Network]. In the experiments, however, the projection angles of the training and test samples are the same, uniformly sampled from 0∘ to 180∘ (half rotation) [Lin et al. 2023, Section 2.2 DIF-Net: Deep Intensity Field Network], so the full model treats the $K$ features as an ordered list [Lin et al. 2023, Section 2.2 DIF-Net: Deep Intensity Field Network] and fuses them with a 2-layer MLP [Lin et al. 2023, Section 2.2 DIF-Net: Deep Intensity Field Network]: each input slot belongs to one fixed viewing angle. An MLP $g$ returns the value. Training is supervised by CT: ground-truth intensity values [Lin et al. 2023, Section 2.3 Network Training] at random points are read from the true volume. The data are cone-beam CT (CBCT) scans of the knee, a knee CBCT dataset consisting of 614 CT scans. Of these, 464 are used for training [Lin et al. 2023, Section 3.1 Experimental Settings].

C2RV adds context across regions and views: it back-projects the feature maps into coarse volumes, of a low resolution $r\leq 16$ [Lin et al. 2024, Section 3.2 C 2 ^text2 RV Framework], and weights the views per point by attention. Its motivation is that data-driven methods such as DIF-Net may suffer from poor performance when the anatomy has complicated structures [Lin et al. 2024, Section 1 Introduction], and that self-supervised fields still need tens of views (i.e., 20-50) [Lin et al. 2024, Section 1 Introduction].

### Cost per case and cost of training

The DIF-Net paper times all methods on the same 10-view knee task at $256^3$ (DIF-Net itself runs on one GPU [Lin et al. 2023, Section 3.1 Experimental Settings], and the paper does not name the hardware of the other methods): 738 s for NAF [Lin et al. 2023, Table 2], 106 s for SART [Lin et al. 2023, Table 2] (SART, an iterative algebraic method of ar2), and 1.6 s for DIF-Net [Lin et al. 2023, Table 2]. Training DIF-Net for this setting took 18 hours [Lin et al. 2023, C. Others] on the same kind of GPU. Spread over $n$ cases, the time per case is $1.6 + 64{,}800/n$ seconds, and it falls below NAF’s 738 s after about 88 cases (ours, ignoring the cost of building the training set). Figure 5 places the methods of this lecture on one time axis.

**Figure 5.** Time per case of the methods in this lecture, on a log scale, each with the setting in which it was timed. Filled marks are fits per patient, and open marks are feed-forward networks, whose time per case includes their training time divided by the number of cases. *Try:* raise the number of cases. DIF-Net’s mark moves from above NAF to below it at about 88 cases. Times come from different papers, data, grids, and GPUs and are not comparable across rows except where the caption of a mark says they were measured together.

Accuracy differs as well, in this one setting. C2RV’s comparison on 888 chest CT scans [Lin et al. 2024, Section 4.1 Experimental Setting] of LUNA16 and the knee set, with viewing angles uniformly selected over 180° (half rotation) [Lin et al. 2024, Section 4.1 Experimental Setting], gives at six chest views 18.76 dB for NAF [Lin et al. 2024, Table 1], 25.55 dB for DIF-Net [Lin et al. 2024, Table 1], and 29.23 dB for C2RV [Lin et al. 2024, Table 1], all run by the C2RV authors. With six to ten views a fit per patient is at a disadvantage. C2RV places such fits at tens of views, 20 to 50 (above), and DIF-Net says that they do not perform well with extremely sparse views due to lack of prior knowledge [Lin et al. 2023, Section 1 Introduction]. The two-view fields of §3 rely on strong regularisers.

#### Acquisition geometry of trained networks (research level)

Two questions are easily mixed up here: whether a trained network accepts viewing angles other than those it was trained with, and how it copes when the angles it is told are wrong.

**Known changes of angle.** DIF-Net’s ordered fusion ties each input slot to one angle. With max pooling instead, which the authors call a general solution when the view angles are not consistent across training/test data [Lin et al. 2023, Section 3.2 Results], they trained one model with random 6 $\sim$ 10 views, random starting angles, and a fixed angle interval [Lin et al. 2023, B. Additional Experiments]. At ten views it gave 29.1, 29.2, and 29.1 dB [Lin et al. 2023, Table 6] for starting angles of 10°, 30°, and 50°. C2RV evaluated its six chest views with all angles shifted by a known offset [Lin et al. 2024, Section 5.2 Robustness Analysis] and lost nothing: 29.24 dB at +10° [Lin et al. 2024, Table 5] and 29.23 dB at +20° [Lin et al. 2024, Table 5], against 29.23 dB unshifted. Both tests keep evenly spaced views over a half rotation. A C-arm in a catheter laboratory is posed freely by the operator, and two or four views at irregular primary and secondary angles, as in §3, have not been tested with either network.

**Unobserved angle errors.** In C2RV’s second test the angles are perturbed by noise that the model is not told about, since the noise is unobservable [Lin et al. 2024, Section 5.2 Robustness Analysis]. Noise of ±1° cost 1.05 dB [Lin et al. 2024, Table 5] at six chest views. A fit per patient is not immune: VPAL, with uniform random perturbations to the projection angles for each training view [Liu et al. 2024a, Section 4.5 Robustness Analysis, ‘4.5.2 Geometric Angular Jitter’] of ±1° at 40 views, fell from 34.43 dB [Liu et al. 2024a, Table 13] to 33.24 dB [Liu et al. 2024a, Table 13], 1.19 dB (ours), and its Chamfer distance rose from 1.28 to 1.56 mm. In these two tests, on different data and view counts, an unobserved error of ±1° cost a trained network and a fit per patient about a decibel each.

**SSIM in the two tables.** The DIF-Net value of 29.33 dB at ten knee views in the C2RV table differs from DIF-Net’s own 29.3 dB [Lin et al. 2023, Table 2] only by rounding, while its SSIM there, 84.98 [Lin et al. 2024, Table 1] on a scale of 100, differs from DIF-Net’s own 0.92. The text does not explain the difference, which may come from a different SSIM implementation.

The VPAL authors propose combining the two families: a more clinically viable two-stage hybrid approach [Liu et al. 2024a, Section 5.4 Potential for Real-Time Inference], a feed-forward first guess refined per case against the measured images. None of the studies reviewed here has done this for angiography.

## 6. Summary and defaults

- **The model.** An attenuation field is NeRF without emission, without viewing direction, and with the source as the only light. Its log signal is the line integral of ar1, linear in the field and blind to the order along the ray (§1).
- **The encoding.** A multiresolution hash grid is the default for static fields: it cut fitting from more than an hour to minutes in NAF, and a frequency encoder failed outright on two coronary views in NeCA. A low-rank factorised grid suits a smooth background (§2).
- **Two coronary views.** Depth ambiguity grows as the views close in: the shared cell is 2.13 pixels long at 28° against 1 at 90°. A penalty on change along the rays was the main factor behind NeCA++’s accuracy at narrow angles. All results are on projections simulated from segmented CT, at $80^3$ (§3).
- **Change in time.** Split the field into a static and a dynamic part, and decide by a rule which part owns a point: a gate in VPAL, low rank against sparsity in NerT-CA. VPAL’s paper is the only study here with a 3D evaluation on real patients (30 cerebral DSA cases, against an imperfect scanner reference), and it ran NAF and TiAVox as baselines. The coronary methods are evaluated on phantoms, with a Dice computed on 2D projections (§4).
- **Per patient or trained.** Fits per patient take from about a minute (NeCA++, $80^3$) to about six hours (NeRF-CA, 361 min as timed by the NerT-CA authors), with VPAL at about two hours. Feed-forward fields take seconds but need hundreds of CT scans and views like those they were trained on, and have not been tested on angiograms (§5).

**Defaults for a new study.** Start from a hash-grid field with a coarse-to-fine schedule. Report the view count, the angle between views, the grid size, whether the projections are simulated by the same model that is fitted, and whether a Dice is 3D or computed on projections. Compare methods only within one paper’s runs, as the tables above do.

## 7. Open questions

- **Real coronary angiograms.** None of the studies reviewed here fits a neural field to real two-view coronary angiograms with background, breathing, and contrast that varies between views. NeCA, NeCA++, NeRF-CA, and NerT-CA all use simulated projections.
- **Topology at narrow angles.** At the smallest angle, the supervised DeepCA keeps a higher clDice than NeCA++ while NeCA++ keeps a higher Dice (§3). Whether a field fitted per case can be given a connectivity prior without a training cohort is not studied.
- **Pose errors.** The fields assume known geometry. TiAVox read the geometry from the patients’ DICOM files, but the distance from the patient to the source was missing, so the authors estimated half of the distance from the transmitter to the receiver [Zhou et al. 2023, Section 3.1 Data and experiment setting], and an unobserved angle error of ±1° costs about a decibel both in C2RV, a trained network, and in VPAL, a fit per patient (§5). How much a field can correct its own geometry (ar2) during the fit is open for angiography.
- **Speed for intervention.** Fits per patient need minutes to hours. The hybrid of a feed-forward first guess and a short refinement is proposed, not tested.
- **Uncertainty.** None of the methods reports which parts of a reconstruction the data leave undetermined, although §1 shows where they lie: along the rays (ar6 takes up uncertainty).

## 8. Check yourself

1.  A vessel is moved from the front to the back of one ray. Which changes: the colour NeRF renders for a glowing vessel, or the X-ray log signal?
2.  Which three changes turn NeRF’s quadrature into the synthesis $I_0\exp(-\sum_i\mu_i\delta_i)$?
3.  Two views of a pixel width $w$ meet at 28°. How long, along the rays, is the cell they share, compared with orthogonal views?
4.  VPAL’s static hash encoder has 12 levels from resolution 8 with growth factor 1.45 and a table of $2^{19}$ entries. How many levels are stored without hashing?
5.  In VPAL, $p(\mathbf x) = 0.9$ at a point. What share of the error at that point updates the static field? What would it be with a plain sum?
6.  Why does NeCA++’s bimodal penalty need the other loss terms to break the tie at $\sigma = 0.5$?
7.  In the DIF-Net paper, after how many 10-view knee cases is DIF-Net, training included, faster per case than NAF? What does the count leave out?
8.  NerT-CA reports a Dice of 0.75 on XCAT at three views. What exactly was compared?

Answers

1.  NeRF’s colour, which falls as more material lies in front (from 0.451 at the front to 0.140 at the back in Figure 1). The X-ray signal stays 1.77 (§1).
2.  No viewing direction, no emission, and the source as the only light behind the volume, so that only the transmittance remains (§1).
3.  $w/\sin 28° = 2.13\,w$, against $w$ at 90° (§3).
4.  Seven: resolutions 8, 11, 16, 24, 35, 51, and 74 satisfy $(N+1)^3 \le 2^{19}$, and level 107 does not (§2).
5.  One tenth, $1 - p = 0.1$. With a plain sum, all of it (§4).
6.  Its gradient with respect to the logit, $(1-2\sigma)\sigma(1-\sigma)$, is zero at $\sigma = 0.5$, so it cannot choose a side. The authors found it harmful alone (§3).
7.  About 88, from $1.6 + 64{,}800/n < 738$. It leaves out building the training set of CT scans, and it holds only for that geometry and anatomy (§5).
8.  Thresholded maximum intensity projections of the dynamic field on held-out 2D views of a digital phantom, against those of the ground truth: not a 3D overlap (§4).

## References

- AboArab et al. 2026 (abstract). Physics-Informed Implicit Neural Networks for 3D Coronary Artery Reconstruction. https://doi.org/10.1007/s10278-026-02523-9
- Cai et al. 2023. Structure-Aware Sparse-View X-ray 3D Reconstruction. https://arxiv.org/abs/2311.10959
- Chen et al. 2022. TensoRF: Tensorial Radiance Fields. https://arxiv.org/abs/2203.09517
- Corona-Figueroa et al. 2022. MedNeRF: Medical Neural Radiance Fields for Reconstructing 3D-aware CT-Projections from a Single X-ray. https://arxiv.org/abs/2202.01020
- Lin et al. 2023. Learning Deep Intensity Field for Extremely Sparse-View CBCT Reconstruction. https://arxiv.org/abs/2303.06681
- Lin et al. 2024. C^2RV: Cross-Regional and Cross-View Learning for Sparse-View CBCT Reconstruction. https://arxiv.org/abs/2406.03902
- Liu et al. 2024a. 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images via Vessel Probability Guided Attenuation Learning. https://arxiv.org/abs/2405.10705
- Liu et al. 2024c. 4DRGS: 4D Radiative Gaussian Splatting for Efficient 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images. https://arxiv.org/abs/2412.12919
- Maas et al. 2024. NeRF-CA: Dynamic Reconstruction of X-ray Coronary Angiography with Extremely Sparse-views. https://arxiv.org/abs/2408.16355
- Maas et al. 2025. NerT-CA: Efficient Dynamic Reconstruction from Sparse-view X-ray Coronary Angiography. https://arxiv.org/abs/2507.19328
- Meng et al. 2026. Multi-Stage NeRF for Efficient 3D Coronary Artery Reconstruction from Two Narrow-Angle Angiographic Projections. https://arxiv.org/abs/2609.15550
- Mildenhall et al. 2020. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. https://arxiv.org/abs/2003.08934
- Müller et al. 2022. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. https://arxiv.org/abs/2201.05989
- Rückert et al. 2022. NeAT: Neural Adaptive Tomography. https://arxiv.org/abs/2202.02171
- Shen et al. 2021. NeRP: Implicit Neural Representation Learning with Prior Embedding for Sparsely Sampled Image Reconstruction. https://arxiv.org/abs/2108.10991
- Tancik et al. 2020. Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains. https://arxiv.org/abs/2006.10739
- Wang et al. 2024 (DeepCA). DeepCA: Deep Learning-based 3D Coronary Artery Tree Reconstruction from Two 2D Non-simultaneous X-ray Angiography Projections. https://arxiv.org/abs/2407.14616
- Wang et al. 2024 (NeCA). NeCA: 3D Coronary Artery Tree Reconstruction from Two 2D Projections via Neural Implicit Representation. https://doi.org/10.3390/bioengineering11121227
- Zha et al. 2022. NAF: Neural Attenuation Fields for Sparse-View CBCT Reconstruction. https://arxiv.org/abs/2209.14540
- Zhou et al. 2023. TiAVox: Time-aware Attenuation Voxels for Sparse-view 4D DSA Reconstruction. https://arxiv.org/abs/2309.02318
