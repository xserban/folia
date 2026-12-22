# Supervised, unrolled, and parametric networks

Source: https://xserban.github.io/folia/angio-recon/posts/ar3-supervised-unrolled/ · Version 0.10 (2026-12-22) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wang et al. 2024 (DeepCA), Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 34 minutes at the default depth. Hover to see the passage they rest on. This lecture builds on ar1 and ar2.*

## Introduction

A network that reconstructs vessels from two X-ray views has to be told, somewhere, how the views were taken. Every X-ray is a set of line integrals through the body along rays that leave one source point, and the same volume seen along different rays gives different images. A reconstruction method can leave the geometry to a network, use it once by spreading each image back along its rays before a network cleans the result, use it at every step of a partly learned iterative algorithm, or use it to compare an explicit model of the vessels with the images. This lecture compares these four placements. For each one it asks what the method needs for training, what its own experiments show, and what it costs in memory or accuracy.

All methods here are trained on pairs of projections and volumes, almost all of them simulated, so two questions recur: what the simulation leaves out, and how far a number measured on simulated data carries over to real angiograms.

Two cases serve as running examples.

|  | Coronary case | Cerebral case |
|----|----|----|
| Vessels | Right coronary artery (RCA) | Intracranial arteries |
| Views | Two, not simultaneous [Wang et al. 2024 (DeepCA), Section 1 Introduction] | Two, simultaneous [Cafaro et al. 2024, Section 2.1 Disambiguating Reconstructor] |
| Dataset | 879 segmented RCA trees from CT angiography, 75% for training [Wang et al. 2024 (DeepCA), Section 4.1 Datasets] | MR angiograms of healthy subjects, 680 split into 1360 hemispheres [Cafaro et al. 2024, Section 3.1 Dataset and Preprocessing], 1,029 for training and 257 for validation [Cafaro et al. 2024, Section 3.1 Dataset and Preprocessing] |
| Source to isocentre (SOD) | 745 to 785 mm (first view), second view within 3 mm of the first [Wang et al. 2024 (DeepCA), Table 3] | not stated in the paper |
| Source to detector (SDD) | 970 to 1010 mm (first view), 1050 to 1070 mm (second) [Wang et al. 2024 (DeepCA), Table 3] | not stated in the paper |
| Method followed | DeepCA (Wang et al. 2024 (DeepCA)) | Cafaro et al. (Cafaro et al. 2024) |

The coronary case is DeepCA’s simulation of invasive coronary angiography (ICA), trained on coronary CT angiography (CCTA). DeepCA focuses on the RCA because it undergoes more compressive strain and more motion than other coronary vessels [Wang et al. 2024 (DeepCA), Section 1 Introduction]. Its two views are taken at different moments, so the heart and the patient may have moved between them. The geometry values in the table are the ranges over which DeepCA samples its simulated views. The midpoints of the first-view ranges, 765 mm and 990 mm, are the series geometry of ar1 and are used for the worked numbers of this lecture. The lecture uses ar1’s names for them, source-to-isocentre distance (SOD) and source-to-detector distance (SDD), where DeepCA writes DSO and DSD. The cerebral case is a biplane system, in which two source and detector pairs image at the same moment, and the views are simulated from MR angiograms (MRA) because paired MRA and digital subtraction angiography (DSA) datasets are lacking [Cafaro et al. 2024, Section 4 Conclusion and Future Work].

**Overview.** §1 sets out the common form of all methods. §2 covers lifting 2D image features into a volume and computes how far an orthographic approximation misplaces a feature. §3 covers backprojection followed by a 3D network, in the two running examples. §4 derives the learned primal-dual network from a classical iteration. §5 computes the memory that unrolled networks need in 3D and shows how reversible blocks remove most of it. §6 turns to explicit vessel models and computes how little a missed stenosis contributes to a squared-error loss. §7 collects the evidence with its datasets and views.

**Related lectures.** The C-arm geometry and the sparse-view inverse problem are the subject of ar1, classical reconstruction and registration of ar2. Methods that fit one network per patient without training pairs are in ar4 and ar5, generative priors in ar6, and metrics, datasets, and topology losses in ar7. The pressure drop across a stenosis is treated in ar8 and in cm5.

## 1. Learning a reconstruction operator

**In short.** A projector computes the X-ray images that a known volume would produce. With two views, many volumes give the same images, and a trained network picks one of them, guided by its examples. The methods in this lecture differ in where they use the projector: not at all, once at the start, at every step, or to check an explicit vessel model against the images.

### Forward model and adjoint

Write the volume as a vector $x$ of attenuation values on a grid of voxels, and the measured projections, after taking the logarithm of the detected intensities, as a vector $y$. The discrete forward projector $A$ maps one to the other, $$
y = A x + \varepsilon ,
$$ with $\varepsilon$ the noise (ar1). Each row of $A$ holds the weights with which the voxels along one ray contribute to one detector pixel. With a $256^3$ volume and two $256^2$ views, $x$ has 16.8 million entries and $y$ has 131 thousand (ours), so the system has more than a hundred unknowns per equation and many volumes fit the data exactly.

The transpose $A^\top$ is the adjoint of the projector. It takes a value on each detector pixel and adds it to every voxel on that pixel’s ray, weighted as in $A$. This is backprojection: in the learned primal-dual paper’s terms, the adjoint of the derivative is the back-projection [Adler and Öktem 2017, III-A Primal-Dual optimization schemes, ‘Example: Total variation regularized computed to…]. Backprojection is not an inverse: a vessel seen in two views is smeared along two families of rays, and the smears cross wherever any vessel in one view lines up with any vessel in the other. Filtered back-projection sharpens the smear with a filter along the detector before spreading it, and gives an exact inverse only with a full set of views (standard background, not read for this lecture).

### Training pairs

A supervised method learns a map $F_\theta$ with parameters $\theta$ by minimising a loss over pairs $(y_i, x_i)$: $$
\min_\theta \; \sum_i \ell\big(F_\theta(y_i),\, x_i\big).
$$ Real pairs of angiograms and volumes are scarce, so the pairs are made by projecting volumes from CT or MR angiography with a simulator. Such simulated images are often called digitally reconstructed radiographs (DRRs). The authors of X2CT-GAN note that there is still a gap between the real and synthetic X-rays, especially for those subtle anatomical structures, e.g., blood vessels [Ying et al. 2019, Section 5.1 Datasets]. DeepCA avoids part of the gap by segmenting the vessels first, because contrast injections change image intensity values between projections [Wang et al. 2024 (DeepCA), Section 3.1 Data Preprocessing Block].

Most networks in this lecture are built from the U-Net, whose architecture consists of a contracting path to capture context and a symmetric expanding path that enables precise localization [Ronneberger et al. 2015, Abstract]. The 3D U-Net replaces all 2D operations with their 3D counterparts [Çiçek et al. 2016, Abstract].

### Four placements of the projector

Every method below can be written as $\hat x = F_\theta(y; A)$. What differs is how $A$ enters:

1.  **Lifting** (§2). An encoder turns each image into features, and a fixed rule copies the features into a 3D grid. The rule is an approximation of $A^\top$, or the network learns it.
2.  **Backprojection once** (§3). $A^\top y$ is computed, and a 3D network maps it to the volume.
3.  **Unrolling** (§4, §5). $A$ and $A^\top$ are applied at each of a fixed number of iterations, and learned blocks combine their results.
4.  **Explicit model** (§6). The network predicts a mesh or a set of centrelines and radii, and $A$ renders that model back into the views, during training or in a refinement step.

From the first placement to the third, the network is given more of the physics and has less to learn from examples, at the price of computation inside the network (§5). The fourth adds a model of vessel shape, and uses the projector only to compare that model with the views.

## 2. Lifting 2D features into a volume

**In short.** The simplest way to make a volume from an image is to copy each image feature along the depth axis, as if the X-rays were parallel. Real X-rays fan out from a point, so a copied feature lands in the wrong place everywhere except at the centre of the volume. Copying along the true, diverging rays fixes this.

### Copying along depth

X2CT-GAN reconstructs a chest CT from two orthogonal radiographs, one from the front and one from the side (Ying et al. 2019). Each view has its own 2D encoder: two encoder-decoder networks with the same architecture work in parallel for the front and side views [Ying et al. 2019, Section 4.1 Generator]. On the skip connections from encoder to 3D decoder, a fixed rule, Connection-B, expands the 2D feature map to a pseudo-3D one by duplicating the 2D information along the third axis [Ying et al. 2019, Section 4.1 Generator]. Even the training loss that compares projections of the output with those of the target uses orthogonal projections, instead of perspective projections [Ying et al. 2019, Section 3.3 Projection Loss].

Copying along the third axis assumes that every ray through a pixel is parallel to that axis, which fails for every C-arm. The authors also assume that the biplanar X-rays are captured within a negligible time interval [Ying et al. 2019, Section 4.1 Generator], which fails for a single-plane system that acquires its two views one after the other.

### Copying along the true rays

PerX2CT starts from the observation that earlier models replicate the 2D feature map on the depth axis because they assume that X-rays are generated by orthogonal projection [Kyung et al. 2023, Section 1 Introduction], while X-rays are generated by the perspective projection [Kyung et al. 2023, Section 1 Introduction]. For each voxel it computes where the voxel projects in each view, from the source’s position and orientation, and extracts the feature vector at the projection point using bilinear interpolation [Kyung et al. 2023, Section 2.2 Resampling Local Feature via the 2D-to-3D Module]. This is a learned-feature version of backprojection: the value placed in a voxel is the one found where that voxel’s ray hits the detector.

How large is the error of the parallel assumption? Take the series geometry of ar1, source-to-isocentre distance (SOD) 765 mm and source-to-detector distance (SDD) 990 mm, the midpoints of DeepCA’s first-view ranges. Magnification at the isocentre is $990/765 = 1.29$ (ours). A point at lateral distance $d_\perp$ from the central ray and depth $z$ from the isocentre, positive towards the detector, lands on the detector at $$
u = d_\perp\,\frac{\mathrm{SDD}}{\mathrm{SOD} + z}.
$$ Copying along depth puts the feature found at $u$ at lateral position $u\,\mathrm{SOD}/\mathrm{SDD}$ at every depth, which is right only for $z = 0$. The misplacement is $$
d_\perp - u\,\frac{\mathrm{SOD}}{\mathrm{SDD}} = \frac{d_\perp\,z}{\mathrm{SOD} + z}.
$$ For a vessel 50 mm off the central ray and 60 mm closer to the detector than the isocentre, the error is 3.6 mm. For the same vessel 60 mm closer to the source it is 4.3 mm in the opposite direction, and 30 mm off-axis at 40 mm depth it is 1.5 mm (ours). These errors are 9 to 27 times the radius error of 0.16 mm reported for a centreline model in §6 (ours), and they grow with the distance from the centre of the volume (Figure 1).

**Figure 1.** Lifting a detector feature into the volume, seen from above, with the source on the left and the detector on the right. Teal: perspective lifting places a feature from one detector pixel along the true ray. Magenta: copying along depth places it parallel to the central ray across the volume, and the dotted line leads back to the detector pixel it was read from. *Try:* move the point 60 mm towards the detector at 50 mm off-axis and read 3.6 mm, then move it to the isocentre depth and the error vanishes. Geometry of ar1, the midpoints of DeepCA’s first-view ranges. One view, no detector offset, no motion, ideal point source.

PerX2CT’s own ablation isolates this choice. On the validation set, with the same positional encoding and a 2D decoder, orthogonal lifting reaches a peak signal-to-noise ratio (PSNR) of 23.542 dB [Kyung et al. 2023, Table 2] and perspective lifting 27.751 dB [Kyung et al. 2023, Table 2], a gain of 4.2 dB (ours, from the two rows). The data are chest CT with simulated radiographs, constructed following Ying et al. [Kyung et al. 2023, Section 3.1 Experimental Settings], so the lifting can use the geometry with which the radiographs were simulated, with no calibration error.

#### Adversarial training and image metrics (research level)

In the middle of the X2CT-GAN generator, Connection-A achieves the 2D-3D conversion through fully-connected layers [Ying et al. 2019, Section 4.1 Generator], and only Connection-B copies along depth. The full objective combines the reconstruction loss, the projection loss, and the adversarial loss [Ying et al. 2019, Section 6 Conclusions]. X2CT-GAN reports both its generator trained with the voxel-wise mean squared error (MSE) reconstruction loss alone (X2CT-CNN) and the same network trained with the full objective, which adds the projection and adversarial losses. With both views as input, the first reaches 27.29 dB PSNR and 0.721 SSIM [Ying et al. 2019, Table 1] and the second 26.19 dB and 0.656 [Ying et al. 2019, Table 1]. SSIM, the structural similarity index, compares local structure and is 1 for identical images. The authors accept the difference: GAN models often sacrifice MSE-based metrics to achieve visually better results [Ying et al. 2019, Section 5.4 Quantitative Results]. A generative adversarial network adds a second network that learns to tell outputs from real volumes, and its loss rewards realistic texture. For vessels this is a risk, because texture that looks real can hide a vessel in the wrong place, and the authors themselves note that numbers of CT volumes can exactly match the same input X-rays once projected onto 2D [Ying et al. 2019, Section 1 Introduction].

#### Data, decoder, and efficiency (research level)

The X2CT-GAN data are 916 CT scans for training and the rest 102 CT scans for testing [Ying et al. 2019, Section 5.1 Datasets]. PerX2CT uses the same source with a different split, 916, 20, and 82 for training, validation, and test [Kyung et al. 2023, Section 3.1 Experimental Settings], so the X2CT-GAN numbers in its table come from its own rerun and are not comparable with the X2CT-GAN paper’s table. PerX2CT also shows reconstructions from real radiographs, translated to the simulated style by an image-to-image network, a Real2Sim CycleGAN [Kyung et al. 2023, Section 3.4 Real-world Experiment], but because there is no ground-truth CT corresponding to the X-ray, it is impossible to evaluate accurately [Kyung et al. 2023, Section 3.4 Real-world Experiment]. The quantitative evidence for both methods is on simulated radiographs of the chest, not on angiograms.

PerX2CT decodes one slice at a time: it independently reconstructs each CT slice using a 2D decoder instead of a 3D decoder for model efficiency [Kyung et al. 2023, Section 2.3 Decoding CT Slices]. On its test set it reports 27.450 dB PSNR, 0.732 SSIM, and an inference time of 46.643 ms [Kyung et al. 2023, Table 1], against 26.013 dB, 0.666, and 1560.87 ms for X2CT-GAN rerun in the same setting [Kyung et al. 2023, Table 1], which the authors summarise as a 6.8 × improvement in floating-point operations (FLOPs) and a 33.5 × faster inference time [Kyung et al. 2023, Section 3.2 Results]. Both are image metrics on the whole chest volume. Neither measures whether a small vessel is placed correctly.

#### Lifting without geometry (research level)

The step from features to volume can also be made without any geometry. Repeat and Concatenate simply repeats and concatenates the 2D views into higher-channel 3D volumes [Corona-Figueroa et al. 2024, Abstract], arguing that methods fusing views in a latent space lose valuable signal information during latent encoding [Corona-Figueroa et al. 2024, Abstract]. At the far end, a network trained on one patient’s CT can generate volumetric tomographic X-ray images of the patient from a single projection view [Shen et al. 2019 (abstract), Abstract], shown with scans from three patients [Shen et al. 2019 (abstract), Abstract]. Such a network reproduces the anatomy it was trained on. It does not recover the geometry of a vessel it has not seen.

## 3. Backprojection followed by a 3D network

**In short.** Spreading each view back along its rays gives a volume that holds every true vessel and many false crossings. A 3D network trained on examples learns to keep the true vessels. In the cerebral example a short optimisation then pulls the result back towards the two images. In the coronary example the network also has to cope with the heart moving between the views.

### Backprojection as network input

FBPConvNet made this design explicit for sparse-view CT. It applies the discretized filtered back-projection (FBP) to the measurements and then uses this as the input of a convolutional neural network (CNN) which is trained to regress the FBP result to a suitable ground truth image [Jin et al. 2016, III Proposed Method: FBPConvNet], a U-Net with residual learning [Jin et al. 2016, VII Conclusion] that predicts the correction to its input through a residual connection. Its sparse cases were 143 and 50 views [Jin et al. 2016, IV-A Data Preparation] on synthetic data (145 and 52 on real data [Jin et al. 2016, IV-A Data Preparation]). Two views are a far more extreme case, and the backprojected volume is dominated by crossings rather than streaks.

In the notation of §1, the network sees $A^\top y$, or a filtered version of it, and never sees $A$ again, so its output is a function of what the backprojection kept. The learned primal-dual paper contrasts this with its own design, which in theory can find structures that are not present in the filtered back-projection, something post-processing methods cannot [Adler and Öktem 2017, VI Discussion]. Of the two methods below, only Cafaro et al. use $A$ again after the network. DeepCA adds a critic that judges volumes and never sees the projections.

### Cafaro et al.: cerebral biplane network and refinement against the projections

Cafaro et al. reconstruct intracranial vessels from two simultaneous views (Cafaro et al. 2024). Their training views are simulated from vessels segmented in MR angiograms (MRA). The segmented vessels form a binary 3D map, 1 inside the vessels [Cafaro et al. 2024, Section 2.1 Disambiguating Reconstructor], and the authors simulate biplanar projection using Mean Intensity Projection along rays [Cafaro et al. 2024, Section 2.1 Disambiguating Reconstructor], corresponding to summing up log attenuation coefficients [Cafaro et al. 2024, Section 2.1 Disambiguating Reconstructor]. The views are therefore not binary: a pixel is brighter where a ray crosses more vessel, so thick and overlapping vessels stand out. They first convert 2D images into a 3D volume Vb using back-projection [Cafaro et al. 2024, Section 2.1 Disambiguating Reconstructor] and train a 3D nnUNet model [Cafaro et al. 2024, Section 2.1 Disambiguating Reconstructor] on it, with a combination of Dice and cross-entropy loss [Cafaro et al. 2024, Section 2.1 Disambiguating Reconstructor].

The network output is a voxel-wise probability, which is then refined. The process employs maximum a posteriori (MAP) estimation, using the pseudoprobability Vcoarse as our initialization [Cafaro et al. 2024, Section 2.2 Refinement of 3D Vasculature with MAP Estimate]: the volume is optimised so that its projections match the two views, and the optimization aims to balance data fidelity with the regularization informed by our connectivity prior [Cafaro et al. 2024, Section 2.2 Refinement of 3D Vasculature with MAP Estimate]. A MAP estimate is the most probable volume under the data and a prior. The prior here is inspired by the Ising model [Cafaro et al. 2024, Section 2.2 Refinement of 3D Vasculature with MAP Estimate]: its energy is the negative sum of the product of each voxel with its 26 neighbors [Cafaro et al. 2024, Section 2.2 Refinement of 3D Vasculature with MAP Estimate], normalised by the number of voxels. The energy is lowest when neighbouring voxels agree, and minimising it grows connections and fills gaps [Cafaro et al. 2024, Section 2.2 Refinement of 3D Vasculature with MAP Estimate].

On 70 test cases [Cafaro et al. 2024, Section 3.1 Dataset and Preprocessing], the paper reports Dice, clDice, and a balanced Hausdorff distance (HD):

| Method | Dice | clDice | HD |
|----|----|----|----|
| Voxel-grid optimisation without prior | 0.22 [Cafaro et al. 2024, Section 3.3 Results and Discussion] | 0.16 | 1.81 |
| Denoiser, reimplemented by the authors | 0.34 [Cafaro et al. 2024, Section 3.3 Results and Discussion] | 0.28 | 1.94 |
| Network only (coarse) | 0.77 [Cafaro et al. 2024, Section 3.3 Results and Discussion] | 0.75 | 0.42 |
| Network and refinement | 0.80 [Cafaro et al. 2024, Section 3.3 Results and Discussion] | 0.78 | 0.34 |

Most of the gain over the baselines comes from the network, and the refinement adds 0.03 Dice and 0.03 clDice (ours, from the rows). The limits are stated by the authors: the method is restricted to vessels with diameters larger than 1-2mm [Cafaro et al. 2024, Section 4 Conclusion and Future Work], and the views are synthetic digital subtraction angiograms (DSA) generated from automatically segmented MRA images [Cafaro et al. 2024, Section 4 Conclusion and Future Work].

### DeepCA: coronary views at two moments

DeepCA works with a single-plane C-arm, whose two views are taken one after the other (Wang et al. 2024 (DeepCA)). To teach the network about motion, the simulation, which projects coronary CT angiography (CCTA) volumes, applies rigid transformations to the CCTA data before performing forward projection on the second projection plane [Wang et al. 2024 (DeepCA), Section 3.1 Data Preprocessing Block], with rotations from -10° to 10° [Wang et al. 2024 (DeepCA), Section 7.1 Projection Geometry] and translations of up to 8 mm, applied to the second view only. Each view is segmented into a binary vessel mask, and the masks are backprojected: we binarise the two 3D backprojections with a threshold of 0 and add them together [Wang et al. 2024 (DeepCA), Section 3.1 Data Preprocessing Block]. Voxels seen as vessel in both views get value 2, in one view 1. With motion between the views, the true vessel no longer lies where the two smears cross.

The generator has the 3D U-Net as backbone [Wang et al. 2024 (DeepCA), Section 3.2 3D Reconstruction with Motion Compensation Block, ‘WCGAN with gradient penalt…] and is trained against a critic in a Wasserstein conditional generative adversarial network (GAN) with gradient penalty [Wang et al. 2024 (DeepCA), Section 3.2 3D Reconstruction with Motion Compensation Block], with an added $\ell_1$ loss to the reference volume [Wang et al. 2024 (DeepCA), Section 3.2 3D Reconstruction with Motion Compensation Block, ‘WCGAN with gradient penalt…]. The authors’ account is that via mapping the input with non-aligned projections to 3D coronary tree data, most motion artifacts are corrected by our model [Wang et al. 2024 (DeepCA), Section 3.2 3D Reconstruction with Motion Compensation Block].

The metric is an overlap with a distance tolerance $d$ in millimetres, Ot($d$), and the metric is equivalent to the Dice score when d=0 [Wang et al. 2024 (DeepCA), Section 4.3 Metrics]. On simulated test data DeepCA reaches Ot(1) of 64.21 and Ot(2) of 76.25, with a Chamfer distance of 3.22 mm [Wang et al. 2024 (DeepCA), Table 1]. The Chamfer distance combines nearest-point distances between two reconstructions in both directions. DeepCA uses an ℓ2 form in millimetres, voxel-wise in 3D [Wang et al. 2024 (DeepCA), Section 4.3 Metrics] without printing the formula, and ar7 compares the forms in use.

The real-data test is a clinical dataset of invasive coronary angiograms (ICA) from 8 patients [Wang et al. 2024 (DeepCA), Section 4.1 Datasets]. There is no 3D reference for these patients, so the reconstruction is projected back and compared in 2D: for the second and any additional projection planes, the ICA data are first rigidly registered to the reprojections [Wang et al. 2024 (DeepCA), Section 4.3 Metrics]. The overlap is high in the first view, which the reconstruction was anchored to, and lower in the second, even though the second view is scored with the more tolerant metric: Dice 83.31 [Wang et al. 2024 (DeepCA), Table 1] against Ot(1) 45.70.

#### Details of the two pipelines (research level)

Cafaro et al. build on nnU-Net, a deep learning-based segmentation method that automatically configures itself, including preprocessing, network architecture, training, and post-processing [Isensee et al. 2021 (abstract), Abstract]. Their refinement is cheap: 500 iterations take about 20 seconds, and without the connectivity term 3 seconds [Cafaro et al. 2024, Section 3.2 Implementation Details]. The paper sets the weights of its objective, $\lambda_2 = 1$ and $\lambda_c = 0.0002$, by grid search [Cafaro et al. 2024, Section 3.2 Implementation Details]. Voxel-grid optimisation without a learned starting point only reconstructs unambiguous areas and misses detailed structural nuances, leading to many false negatives [Cafaro et al. 2024, Section 3.3 Results and Discussion]. The comparison with the Denoiser rests on the authors’ own code, since no implementation of Denoiser was available [Cafaro et al. 2024, Section 3.3 Results and Discussion].

In DeepCA’s real-data test, the authors report some broken acute marginal branches [Wang et al. 2024 (DeepCA), Section 5.2 Analysis on 2D Clinical ICA Dataset], which they attribute to areas affected heavily by motion [Wang et al. 2024 (DeepCA), Section 5.2 Analysis on 2D Clinical ICA Dataset], and in one patient reconstructed posterior descending arteries that are shorter [Wang et al. 2024 (DeepCA), Section 5.2 Analysis on 2D Clinical ICA Dataset], which they attribute to the contrast agent arriving at different distances between the non-simultaneous projections [Wang et al. 2024 (DeepCA), Section 5.2 Analysis on 2D Clinical ICA Dataset].

#### Refinement against the projections and a volume critic (research level)

The two methods add different things to the network. Cafaro et al. optimise the volume against the projections and a hand-made prior, which pull the network’s output towards the data and towards continuity along each vessel. DeepCA’s critic sees volumes: the predicted results and the corresponding ground truth are concatenated with the input separately [Wang et al. 2024 (DeepCA), Figure 2] before they reach it, and it never compares the output with the projections. It judges whether the output looks like a coronary tree from the training distribution, which can correct motion in the way the authors describe, but can also complete a tree that the data do not support. The authors present this as a strength, citing our model’s generative ability to recover missing vascular structures [Wang et al. 2024 (DeepCA), Section 5.2 Analysis on 2D Clinical ICA Dataset]. Whether a recovered branch is right can only be judged against data the network did not use, which for real patients means a third view. DeepCA reports such a view and calls the results for the additional projection plane the most significant, since the model is trained only based on two projections [Wang et al. 2024 (DeepCA), Section 5.2 Analysis on 2D Clinical ICA Dataset].

The two evaluations are not comparable with each other. Cafaro et al. measure overlap in 3D against MRA-derived volumes of healthy subjects with simultaneous views. DeepCA measures 3D overlap with a distance tolerance on simulated right coronary artery (RCA) trees with simulated motion, and 2D overlap on 8 patients. The DeepCA paper calls itself the first study that leverages deep learning in 3D coronary tree reconstruction from two real non-simultaneous ICA projections [Wang et al. 2024 (DeepCA), Section 6 Conclusion].

## 4. Unrolled iterations and learned primal-dual

**In short.** A classical reconstruction algorithm repeats one step many times: project the current volume, compare with the images, and correct the volume. Unrolling fixes the number of repetitions, say ten, and replaces the parts of each step that encode prior knowledge by small networks. The projector stays exact. In two 2D CT tests this came closer to the true images, by peak signal-to-noise ratio, than a network that only cleans up a classical reconstruction.

### Unrolling

An iterative method improves an estimate step by step. The simplest one for $y = Ax$ is gradient descent on the squared misfit, $$
x_{k+1} = x_k - \tau\, A^\top (A x_k - y),
$$ with step length $\tau$ (standard background, not read for this lecture). Each step projects, compares, and backprojects the difference. Many steps are needed, and with two views the iteration converges to one of the many volumes that fit the data, decided by the starting point. A regularised method adds a penalty that prefers some volumes, such as total variation.

Gregor and LeCun turned such an iteration, the iterative shrinkage and thresholding algorithm (ISTA), into a network that uses a time-unfolded version of the ISTA block diagram, truncated to a fixed number of iterations [Gregor and LeCun 2010, 1. Introduction]. It learns the two matrices of the ISTA step [Gregor and LeCun 2010, 1. Introduction] from data, with the feedback matrix shared across the unrolled layers [Gregor and LeCun 2010, Algorithm 5 LCoD::fprop]. The result is an unrolled reconstruction, a deep network generated by cascading the iterations [Monga et al. 2019, Figure 1] of an algorithm and trained end to end.

### The primal-dual hybrid gradient method

The learned primal-dual network starts from a method that handles a data term and a penalty separately, the primal dual hybrid gradient algorithm, also known as the Chambolle-Pock algorithm [Adler and Öktem 2017, III-A Primal-Dual optimization schemes]. It solves problems of the form $$
\min_x \; F(Ax) + G(x),
$$ where $F$ measures the misfit to the data and $G$ is the penalty. It keeps two variables, the volume $x$ in the primal space and a variable $h$ of the size of the projections in the dual space. One iteration, with step lengths $\sigma$ and $\tau$, is $$
\begin{aligned}
h_{k+1} &= \operatorname{prox}_{\sigma F^*}\!\big(h_k + \sigma A \bar x_k\big),\\
x_{k+1} &= \operatorname{prox}_{\tau G}\!\big(x_k - \tau A^\top h_{k+1}\big),\\
\bar x_{k+1} &= x_{k+1} + \omega\,(x_{k+1} - x_k),
\end{aligned}
$$ where $F^*$ is the convex conjugate of $F$, $\bar x_k$ an extrapolated volume, and $\omega$ an over-relaxation constant (standard background, not read for this lecture). The learned primal-dual paper writes $\theta$ for this constant, and here $\theta$ is kept for network parameters. Each update ends in a proximal operator: $\operatorname{prox}_{\tau G}(v)$ returns the point that balances closeness to $v$ against a small value of $G$. The dual step works on projections and the primal step on volumes, and $A$ and $A^\top$ carry information between them.

### Learned primal-dual

The learned version replaces the two proximal operators by convolutional networks: the method is built by unrolling a proximal primal-dual optimization method, but where the proximal operators have been replaced with convolutional neural networks [Adler and Öktem 2017, Abstract]. Replacing only the proximal operators and keeping the rest of the update was tried first. While the performance was comparable to traditional methods, it did not improve upon the state of the art in deep learning based image reconstruction. [Adler and Öktem 2017, III-B Learned primal dual hybrid gradient] The final design makes four changes:

1.  Both spaces get several channels, to allow the algorithm some “memory” between the iterations [Adler and Öktem 2017, III-C Learned Primal-Dual].
2.  The networks learn how to combine the previous update with the result of the operator evaluation [Adler and Öktem 2017, III-C Learned Primal-Dual], instead of a fixed sum.
3.  The networks freely learn in what point the forward operator should be evaluated [Adler and Öktem 2017, III-C Learned Primal-Dual], instead of a fixed extrapolation.
4.  Instead of using the same learned proximal operators in each iteration allow them to differ [Adler and Öktem 2017, III-C Learned Primal-Dual].

With $N_{\mathrm{ch}}$ channels in each space, iteration $k$ reads $$
\begin{aligned}
h_{k+1} &= h_k + D_{\theta_k}\big(h_k,\; A x_k^{(2)},\; y\big),\\
x_{k+1} &= x_k + P_{\theta_k}\big(x_k,\; A^\top h_{k+1}^{(1)}\big),
\end{aligned}
$$ where $D_{\theta_k}$ and $P_{\theta_k}$ are small residual networks, and the superscripts mark which channel is passed to the projector or its adjoint. The projector acts on the second primal channel, which plays the role of the extrapolated point $\bar x_k$, and the adjoint on the first dual channel. With fixed choices for the networks, the Learned Primal-Dual algorithm naturally reduces to the classical primal dual hybrid gradient algorithm [Adler and Öktem 2017, III-D Connection to variational regularization]. Nothing about $A$ is learned. The networks only decide what to do with its outputs (Figure 2).

**Figure 2.** One unrolled learned primal-dual network. Each column is one iteration. The upper row works on projections (dual space), the lower row on volumes (primal space). Grey arrows are the fixed projector $A$ and its adjoint $A^\top$, teal boxes the learned blocks, and the measured projections $y$ enter every dual block. At the paper’s 10 iterations the readout gives 60 convolution layers and about 252 thousand parameters, close to the 2.4 × 10⁵ the authors give. *Try:* reduce the iterations and watch both counts fall in proportion. The parameter count is ours, from the stated layer sizes, with a bias per filter and one activation constant per hidden layer.

The network in the paper is small. It keeps $N_{\mathrm{primal}} = N_{\mathrm{dual}} = 5$ [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’] channels, unrolls $I = 10$ iterations [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’], and so has 60 convolutional layers and approximately $2.4 \cdot 10^5$ parameters [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’].

### Results in two dimensions

The paper tests two 2D problems, a low-dose problem with 1000 angles and a sparse problem with 30 views. On CT images with a two-dimensional fan-beam geometry with 1000 angles [Adler and Öktem 2017, IV-A Test cases, ‘Human phantoms’] and simulated low-dose noise, the learned primal-dual network reaches a peak signal-to-noise ratio (PSNR) of 44.11 dB [Adler and Öktem 2017, Table in V Results] against 41.92 dB [Adler and Öktem 2017, Table in V Results] for a U-Net that cleans up a filtered back-projection, a gain of 2.2 dB (ours, from the rows). On synthetic ellipses with a sparse 30 view parallel beam geometry [Adler and Öktem 2017, IV-A Test cases, ‘Ellipse phantoms’] the gain is larger: 38.28 dB [Adler and Öktem 2017, Table in V Results] against 29.20 dB [Adler and Öktem 2017, Table in V Results]. The authors read this as evidence that the method has a considerable advantage over post-processing methods and that this advantage increases with decreasing data quality [Adler and Öktem 2017, VI Discussion]. Two problems are a thin basis for a trend, and it has not been measured for two-view angiography.

#### Human-phantom results (research level)

The low-dose test uses CT images of 10 patients, 9 for training and 1 for evaluation [Adler and Öktem 2017, IV-A Test cases, ‘Human phantoms’]. The ellipse problem has 182 detector pixels [Adler and Öktem 2017, IV-A Test cases, ‘Ellipse phantoms’]. On the human-phantom test:

| Method, human-phantom test | PSNR (dB) |
|----|----|
| Filtered back-projection | 33.65 [Adler and Öktem 2017, Table in V Results] |
| Total variation | 37.48 [Adler and Öktem 2017, Table in V Results] |
| Filtered back-projection and U-Net | 41.92 |
| Learned primal-dual, linear model | 44.11 |

#### Intermediate iterates, network size, and training cost (research level)

The intermediate iterates do not look like a classical iteration converging. In the authors’ visualisation the reconstruction stays very bad until the 8:th iterate when most structures seem to come in place [Adler and Öktem 2017, VI Discussion]. The network uses its iterations as layers, not as successive approximations, and stopping it early does not give a coarser answer. The reconstructions also show a perceived over-smoothing when inspected visually [Adler and Öktem 2017, VI Discussion], the usual result of a squared-error loss when the data allow several answers. Counting the stated layer sizes, three 3×3 convolutions [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’] per block, with parametric rectified linear unit (PReLU [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’]) activations, from 6 or 7 input channels through 32 and 32 to 5, gives 251,980 parameters (ours), within 5% of the paper’s figure. Training the learned primal-dual network took about 11 hours for the ellipse data and 40 hours for the human phantoms [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’] on a single GTX 1080 TI [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’] graphics processing unit (GPU). The memory needed did not limit these 2D experiments. §5 shows that it does in 3D. In magnetic resonance imaging (MRI), the variational network is an earlier unrolled design, embedding a reconstruction model in an unrolled gradient descent scheme [Hammernik et al. 2017, Abstract].

## 5. Memory and reversible unrolling

**In short.** Training a network means storing what every layer computed on the way forward. For a 3D volume one wide layer already takes 12 GB, half of a 24 GB graphics card, and an unrolled network has dozens of them. Reversible blocks avoid storing these values, because each block’s input can be recomputed from its output, so memory hardly grows with the number of iterations.

### Counting the memory

Backpropagation computes the gradient of the loss layer by layer from the output back to the input, and in its usual form it keeps every intermediate result of the forward pass. The LIRE paper gives the arithmetic for a 3D volume: for a 256×256×256 float tensor a single convolution layer with 96 features would already require 12 GB memory to perform a backpropagation [Moriakov et al. 2022, Section 1 Introduction].

The number can be reproduced. A $256^3$ volume has 16.8 million voxels. With 96 channels of 4-byte floating-point numbers, one feature map takes $256^3 \times 96 \times 4$ bytes, exactly 6 GiB, and keeping the map and its gradient doubles that to 12 GiB (ours, reading the paper’s “GB” as GiB). The same layer on the projections of a cone-beam CT scan with 720 views of $256^2$ pixels takes $720 \times 256^2 \times 96 \times 4 \times 2$ bytes, 33.75 GiB (ours). The paper’s block has 2 convolution layers with 96 filters each and one convolution layer with 5 filters [Moriakov et al. 2022, Section 1 Introduction] in each primal and dual block, so one iteration of learned primal-dual needs $2 \times 12 + 2 \times 33.75 = 91.5$ GiB and eight iterations need 732 GiB (ours). The paper’s own estimate is over 700 GB memory in total for learned primal-dual (LPD) of length 8 with 720 projections [Moriakov et al. 2022, Section 1 Introduction], from a sum with 33 GB per dual layer that gives 720 GB [Moriakov et al. 2022, Section 1 Introduction]. It rounds 33.75 down and is within 2% of ours.

The arithmetic changes in two-view angiography. With only two views, the dual layer takes $2 \times 256^2 \times 96 \times 4 \times 2$ bytes, 0.09 GiB, and one iteration needs 24.2 GiB, of which 99.2% is the volume (ours). With 720 views, 73.8% of an iteration is the projections (ours). With two views the projection share of the memory almost disappears, and what remains is set by the volume blocks, which do not depend on the number of views. Eight iterations with standard backpropagation still need 193.5 GiB (ours), more than twice the 80 GB [Moriakov et al. 2022, Section 2.5 LIRE training procedure] of the graphics processing units (GPUs) used for LIRE’s high-resolution experiment (ours: 2.4 times, with the card’s 80 GB read as GiB like the paper’s other figures).

### Reversible blocks

A reversible block is built so that its input can be computed from its output. RevNet splits the channels into two halves $x_1, x_2$ and computes $$
y_1 = x_1 + F(x_2), \qquad y_2 = x_2 + G(y_1),
$$ which is inverted, since each layer’s activations can be reconstructed from the next layer’s activations [Gomez et al. 2017, Section 3.1 Reversible Residual Networks], by $x_2 = y_2 - G(y_1)$ and $x_1 = y_1 - F(x_2)$, whatever the functions $F$ and $G$ are. The reconstruction is exact [Gomez et al. 2017, Abstract], so the forward pass need not keep the activations, and the activation storage requirements are independent of depth [Gomez et al. 2017, Abstract]. The price is a second forward computation of each block during the backward pass.

### The LIRE family

LIRE combines learned primal-dual with reversible blocks for cone-beam CT (CBCT) (Moriakov et al. 2022). To compute the gradients, only the final latent vectors and the sequence of reconstructions returned by the algorithm are needed [Moriakov et al. 2022, Section 1 Introduction]. Inside a block, the input is restored, so it is not essential to store intermediate features prior to the actual computation of gradients [Moriakov et al. 2022, Section 2.4 LIRE architecture and implementation], and it becomes possible to partition the input tensor into patches [Moriakov et al. 2022, Section 2.4 LIRE architecture and implementation], so that one block’s activations are never held for the whole volume at once.

A simple model shows the effect (Figure 3). Standard backpropagation stores one iteration’s activations per iteration. A reversible network stores one iteration’s activations at a time, plus the reconstructions of all iterations and the final latent variables. LIRE uses 8 primal/dual iterations with both primal and dual latent vectors having 8 channels [Moriakov et al. 2022, Section 2.4 LIRE architecture and implementation]. For 720 views this gives 93.9 GiB instead of 732 GiB, and each further iteration adds less than 0.1 GiB (ours). The remaining 91.5 GiB is one iteration’s activations on the full volume, which is what the patches reduce: a 96-channel layer on a $128^3$ patch, with its gradient, takes 1.5 GiB (ours).

**Figure 3.** Activation memory of an unrolled primal-dual network on a $256^3$ volume and $256^2$ detector, against the number of iterations. Magenta: standard backpropagation. Teal: reversible blocks. The dashed line marks the 24 GB of GPU memory LIRE was designed for. *Try:* with 720 views and 96 channels, read 732 GiB for eight standard iterations and about 94 GiB for reversible ones. Then set two views and see the dual blocks almost vanish: the volume now accounts for 99% of an iteration. Our model counts feature maps and their gradients only. It ignores patching, framework overhead, weights, and optimiser state, so it overstates what LIRE measured.

The measured numbers are lower than our model, mainly because of the patches. LIRE reports roughly 30 GB of GPU memory per volume with 128³ patches, and roughly 20 GB with 32×32×32 patches [Moriakov et al. 2022, Section 2.5 LIRE training procedure], which fits the stated goal that the method can be trained end-to-end on current GPUs with 24 GB of memory [Moriakov et al. 2022, Section 1 Introduction].

Two successors, LIRE+ and LIRE++, keep this design (details at the Research depth).

#### Limits of exact inversion and earlier invertible networks (research level)

In LIRE the error of the inversion is typically negligible in practice for small neural networks [Moriakov et al. 2022, Section 2.4 LIRE architecture and implementation]. Two caveats come with exact inversion. The block must not discard information, so reversible blocks must have a stride of 1 [Gomez et al. 2017, Section 3.1 Reversible Residual Networks]. And practical float32 implementations may accumulate numerical error during backprop [Gomez et al. 2017, Section 3.2 Backpropagation Without Storing Activations].

The invertible recurrent inference machine (i-RIM) brought the idea to image reconstruction. Its authors point out that the memory requirements of deep reconstruction networks during training grow linearly with model depth [Putzky and Welling 2019, Abstract], and an invertible design allows us to train models with 400 layers on 3D volumes in a magnetic resonance imaging (MRI) reconstruction task [Putzky and Welling 2019, Abstract].

#### LIRE+ and LIRE++ (research level)

LIRE+ consists of 12 iterations and uses primal/dual latent vectors with 8 channels [Moriakov et al. 2024, Section 2.4 LIRE+] and its primal blocks are built from P4-equivariant convolutions [Moriakov et al. 2024, Section 2.4 LIRE+], chosen for higher parameter efficiency and robustness to orientation [Moriakov et al. 2024, Section 2.4 LIRE+]. P4 is the group of rotations by multiples of 90 degrees about one axis, together with translations (standard background, not read for this lecture). Its memory note gives roughly 30 GB with 128³ patches, and roughly 12 GB with 32×32×32 patches and streaming between the central processor and the GPU [Moriakov et al. 2024, Section 3.1 Memory usage, parameter count, inference speeds]. LIRE++ adds scatter correction: it explicitly incorporates scatter correction in end-to-end trainable network [Moriakov et al. 2025, Section 1 Introduction], is trained on simulated projection data from a fast quasi-Monte Carlo CBCT projection simulator [Moriakov et al. 2025, Abstract], and in a proof-of-concept test on real pelvic cone-beam CT [Moriakov et al. 2025, Section 3.2 Image quality: real data] improved the average Mean Absolute Error between the reconstruction and the corresponding planning CT by 10 Hounsfield Units [Moriakov et al. 2025, Abstract], compared with a proprietary hybrid deep-learning and iterative method in clinical use [Moriakov et al. 2025, Section 2.5 Baseline methods]. Its training used around 50 GB of GPU memory with internal patch size of 128x128x128 [Moriakov et al. 2025, Section 2.6 LIRE++].

#### Reported accuracy of the LIRE family (research level)

All three papers work on cone-beam CT over a full circle or a 200° short-scan arc [Moriakov et al. 2022, Section 2.2 Data], with 400 and 720 projections [Moriakov et al. 2022, Section 2.2 Data] for LIRE and 432 to 944 in training [Moriakov et al. 2025, Section 2.4 Data preparation] for LIRE++, not on two views. Against a U-Net that post-processes a classical reconstruction, on thorax CT with the large field of view, LIRE reaches 35.14 dB [Moriakov et al. 2022, Table 2] against the U-Net’s 34.29 dB [Moriakov et al. 2022, Table 2], with a standard deviation of 2.69 dB, and gains more on head and neck scans, 41.21 against 37.06 dB. This comparison changes both unrolling and invertibility at once. The authors test invertibility separately, in a toy experiment with 64 projections on a $128 \times 128$ detector [Moriakov et al. 2022, Section 2.2 Data], where a simplified invertible network, LIRE-32(L), reaches 28.83 dB [Moriakov et al. 2022, Table 1] against 28.87 dB [Moriakov et al. 2022, Table 1] for non-invertible learned primal-dual with a similar number of filters. From this comparison they conclude that invertible architecture of the primal/dual blocks is not a limiting factor for the reconstruction quality [Moriakov et al. 2022, Section 3.2 Toy data]. The contrast in scale with the 2D experiments of §4 is large: a 32-channel layer on a $512^2$ image, with its gradient, takes 64 MiB, and the 96-channel layer on a $256^3$ volume is 192 times larger (ours).

The equivariant LIRE+ reaches 35.38 dB with 12 iterations [Moriakov et al. 2024, Table 1] on the same thorax data. The larger effect is in a test with rotated volumes, where the U-Net falls to 29.98 dB [Moriakov et al. 2024, Table 2] and only LIRE+ is able to maintain the reconstruction quality thanks to the rotationally-equivariant primal cells [Moriakov et al. 2024, Section 3.2 Image quality: thorax CT]. Equivariance to rotation is relevant to angiography, where the angle of the C-arm varies from one acquisition to the next, but no test with two or a few views exists in these papers.

The cost moves to time. On the downsampled data with 2 mm voxels, in the small field-of-view setting [Moriakov et al. 2022, Section 3.1 Inference times and evaluation metrics], LIRE takes approximately 104 seconds to reconstruct a single volume on a single Quadro RTX 8000 [Moriakov et al. 2022, Section 3.1 Inference times and evaluation metrics]. The inference times on an A100 are 31 seconds for LIRE, 32 seconds for LIRE+ with 12 iterations, 17 seconds for LIRE+ with 9 iterations [Moriakov et al. 2024, Section 3.1 Memory usage, parameter count, inference speeds]. Such times may suit a single 3D reconstruction during an intervention, but not per-frame use in a moving coronary tree, and the reversible design does not change the cost of the projector itself.

## 6. Explicit vessel representations

**In short.** Instead of a grid of voxels, a network can output the vessels themselves: a surface mesh, or for each branch a centre line with a radius at each point. Such an output is small, connected by construction, and can be projected into the views. The difficulty lies in the loss: a narrowing covers a few points of a long tree, so a loss averaged over the whole tree hardly notices if the network misses it, unless the rest of the tree is already fitted very well. Giving the radius its own loss per branch helps.

### Limits of voxel outputs

A voxel output is large, 16.8 million values in a $256^3$ grid for a tree that fills a small fraction of them, and nothing in it forces a vessel to be connected: gaps in a thin vessel cost little in Dice but break the tree. For such outputs subsequent graph extraction may fail to fill the gaps in the predicted artery [Ren et al. 2026, Section 4.4 Qualitative Reconstruction and Transfer to Real X-ray Angiography]. An explicit representation avoids both problems and makes the radius an output rather than something measured afterwards.

### A mesh refined by a graph network

3DAngioNet enables rapid 3D vessel mesh reconstruction using 2D X-ray coronary angiography (XCA) images from two views [Bransby et al. 2023, Abstract]. It reconstructs one segment of interest, whose start and end points are provided by an expert clinician [Bransby et al. 2023, Section 2.1 System Overview]. A U-Net with an EfficientNetB3 encoder [Bransby et al. 2023, Section 2.1 System Overview] segments the vessel in each view, the 2D centrelines are combined into a 3D centreline by triangulation, since the geometries of the views are known [Bransby et al. 2023, Section 2.2 Mesh Initialisation Module], and a tube mesh is built around it.

The learned part refines this initial mesh. A graph convolutional network (GCN) updates each vertex from its neighbours on the mesh. Image features are sampled where each vertex projects and passed through a block of 8 GCN layers [Bransby et al. 2023, Section 2.3 Surface Refinement]. During training, the 3D mesh prediction is projected to the angiographic image space using the camera geometry of each of two views [Bransby et al. 2023, Section 2.3 Surface Refinement] by a differentiable renderer, so the loss can compare silhouettes with the 2D segmentations. This is the fourth placement of §1: the projector checks an explicit model.

Its dataset has 489 segments [Bransby et al. 2023, Section 3.1 Dataset] from 414 patients [Bransby et al. 2023, Section 3.1 Dataset], split 70% for training, 15% for validation, and 15% for testing [Bransby et al. 2023, Section 3.1 Dataset]. The test-set predictions are compared [Bransby et al. 2023, Section 3.3 Comparison to Current Methods] with a reference made with commercially validated QAngio XA 3D RE software, with manual correction performed by two expert cardiologists [Bransby et al. 2023, Section 3.1 Dataset]. The reference is itself a reconstruction from the same two precisely calibrated views [Bransby et al. 2023, Section 3.1 Dataset], so the experiment measures how well the network reproduces that software, not the true lumen.

#### 3DAngioNet results (research level)

Against the QAngio reference, 3DAngioNet’s full model reaches a mean absolute error of 0.3459 mm and a Hausdorff distance of 1.1884 mm in 3D, and a Dice of 87.59% [Bransby et al. 2023, Table 1]. The Dice is measured in 2D: the authors project the 3D mesh predictions back to the 2D angiographic image space and calculate alignment with the 2D ground truth [Bransby et al. 2023, Section 3.3 Comparison to Current Methods]. The patients had atherosclerotic lesions [Bransby et al. 2023, Section 3.1 Dataset], imaged on four different machines, and each reconstruction takes approximately 5s, compared to an estimated 4 minutes for Medis [Bransby et al. 2023, Section 3.3 Comparison to Current Methods], the commercial software.

### Centrelines and radii

Iyer et al. predict a whole tree directly from two or three segmented angiograms, with a Euclidean distance transform applied [Iyer et al. 2023, Multi-stage neural network design]. The network is given no geometry: it does not require knowledge of precise imaging angles [Iyer et al. 2023, Introduction], motivated by the observation that recorded angles and distances can have up to a 10% tolerance [Iyer et al. 2023, Introduction]. The output is an M × N × 4 matrix [Iyer et al. 2023, Multi-stage neural network design], holding for each of $M$ branches and $N$ points the centreline coordinates and the radius. The synthetic dataset has 5000 static 3D coronary tree geometries and their corresponding sets of 2D projections [Iyer et al. 2023, Synthetic dataset generation], generated with stenoses with 20–90% diameter reduction randomly introduced [Iyer et al. 2023, Synthetic dataset generation], and split into 4,500 trees for training and 500 for validation [Iyer et al. 2023, Synthetic dataset generation]. The tree results quoted below are on the 500 validation trees [Iyer et al. 2023, Reconstruction of coronary trees].

PPCAR-Net adopts this output and compresses the centrelines (Ren et al. 2026). It parameterises each dense branch centreline as a continuous cubic B-spline to ensure connectivity within each branch, while retaining dense radius values [Ren et al. 2026, Section 1 Introduction]. A B-spline curve is a weighted sum of control points, $$
\mathbf c(t) = \sum_{j=1}^{K_{\mathrm{cp}}} B_{j,3}(t)\, \mathbf p_j ,
$$ where the weights $B_{j,3}$ are piecewise cubic polynomials, each non-zero on a short stretch, so moving one control point bends the curve only nearby, and the curve stays smooth and in one piece. Each branch has $N = 200$ samples, represented by $K_{\mathrm{cp}} = 20$ B-spline control points and dense radii in millimetres [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction, ‘Dataset and targe…]. Fitted to the accepted ground-truth vessels [Ren et al. 2026, A.2 Model Details, Training, and Evaluation Protocols, ‘A.2.1 B-spline Representation and…], this code has an overall fitting error of 0.164 ± 0.108 mm, using 60 centreline parameters per branch instead of 600 dense coordinates [Ren et al. 2026, A.2 Model Details, Training, and Evaluation Protocols, ‘A.2.1 B-spline Representation and…]. Radius is deliberately not compressed by the centreline spline [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction], so that a short narrowing is not smoothed away (Figure 4).

A first network predicts the code from features of a frozen pretrained image network, VGGT [Ren et al. 2026, Section 1 Introduction]. Then the geometry re-enters: at each refinement stage the current centreline and radii are projected into every available input view using the same cone-beam operator [Ren et al. 2026, Section 3.4 Projection-Guided Refinement] that made the inputs, and a residual head then predicts a correction to the current 3D parameter [Ren et al. 2026, Section 3.4 Projection-Guided Refinement]. This is the unrolling of §4 applied to a vessel code instead of a voxel grid.

### Loss share of a missed stenosis

A squared-error loss on the matrix of Iyer et al. weights every entry equally. Take a tree of $M = 4$ branches, since each synthetic tree was composed of the four main branches of the right coronary tree [Iyer et al. 2023, Synthetic dataset generation], with $N = 200$ points each, PPCAR-Net’s sampling, so the output has $4 \times 4 \times 200 = 3200$ entries. Suppose the network is off by 1 mm in each centreline coordinate and by 0.16 mm in each healthy radius, and that it misses a stenosis spread over $k = 5$ points completely, predicting the healthy radius $r_0 = 1.5$ mm instead of the narrowed one. The 1 mm, the 1.5 mm, and the 5 points are our assumptions for the example. The 0.16 mm is the radius error Iyer et al. report on their validation trees, a root-mean-square error (RMSE) of the vessel radius of 0.16 ± 0.07 mm [Iyer et al. 2023, Reconstruction of coronary trees].

For a 50% diameter reduction, the radius error at each stenosis point is 0.75 mm. The squared errors add up to $3 \times 800 \times 1^2 = 2400$ mm² for the centrelines, $795 \times 0.16^2 = 20.35$ mm² for the healthy radii, and $5 \times 0.75^2 = 2.81$ mm² for the stenosis (ours). The stenosis carries 0.12% of the loss, while it is 0.16% of the entries (ours). The centreline term dominates the sum and grows with the square of the assumed error, so the share rises roughly as the inverse square of that error: 0.45% at 0.5 mm, 1.2% at 0.3 mm, and 6.0% at 0.1 mm, or 9.8% if the healthy radii are also fitted to 0.05 mm (ours). On the same validation trees as the 0.16 mm radius error, Iyer et al.’s tree network had a centreline error of 2.57 ± 0.78 mm [Iyer et al. 2023, Reconstruction of coronary trees], which their text calls the RMSE between true and predicted centreline points and their table labels “Centerline MSE” in millimetres [Iyer et al. 2023, Effect of multi-stage network backbone]. We read it, as the text does, as a root-mean-square distance per point, so the centrelines contribute $800 \times 2.57^2 = 5284$ mm² (about $2.57/\sqrt{3} = 1.48$ mm per coordinate) and the stenosis carries about 0.05% of the loss, while at their best single-vessel centreline error, 0.83 mm [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance] for the multi-stage network, it carries about 0.5% (ours). Under a plain squared-error loss over the whole tree, a missed stenosis therefore stays a small share unless the rest of the tree is already fitted very well, and a network that predicts a smooth, healthy tree scores almost as well as one that finds the stenosis. Iyer et al. observed this in their single-stage network, which effectively failed to detect the stenosis for all levels of stenosis [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance], even though the weight between its centreline and radius terms was chosen such that the centerline and radius terms were of the same order of magnitude [Iyer et al. 2023, Multi-stage neural network design]. Balancing the two terms helps only in part: within the radius term over the whole tree the stenosis carries $2.81 / (20.35 + 2.81) = 12\%$ of the squared error, or 59% if the healthy radii are fitted to 0.05 mm (ours), and that share does not depend on the centreline error.

Their remedy was to give the radius a separate head per branch. Each head is a small multilayer perceptron (MLP), and the MLP for each branch was trained separately to improve the network’s ability to capture sudden reductions in vessel radii at regions of stenosis [Iyer et al. 2023, Multi-stage neural network design], because without this step, stenoses are likely to be overlooked since they make up a small portion of the points in the coronary tree [Iyer et al. 2023, Multi-stage neural network design]. In the example, the radius loss of one branch has $195 \times 0.16^2 = 4.99$ mm² from the healthy points and the same 2.81 mm² from the stenosis, which is now 36% of the loss, three times its share of the radius term over the whole tree (ours). This is why a radius loss per branch helps. Against the whole matrix the factor is 310 at the assumed 1 mm centreline error and 6 at 0.1 mm (ours).

**Figure 4.** One branch as a spline centreline with a radius profile, and the share of a squared-error loss taken by a missed stenosis. Left: control points (open circles), the centreline, and the wall at the radius on each side, with the narrowed segment in magenta. Right: the stenosis’s share of the loss over the whole $4 \times 200 \times 4$ output (ochre) and over the radius term of the whole tree (grey), and over the radius loss of its own branch (teal), on a logarithmic scale. The narrowed segment is drawn longer than five points for legibility. *Try:* at 50% and 1 mm, read 0.12%, 12%, and 36%. Lower the centreline error to 0.1 mm: the first share rises to 6.0%, the other two do not move. At 1.5 mm, about Iyer et al.’s tree error per coordinate, it falls to 0.05%. At 90% and 1 mm the shares are 0.38%, 31%, and 65%. The tree size follows Iyer et al. and PPCAR-Net, and the 0.16 mm radius error is Iyer et al.’s. The readout gives their centreline errors per point converted to per coordinate. The centreline error set on the slider, the 1.5 mm radius, and the 5 stenosis points are our assumptions. Eight control points are drawn for clarity, PPCAR-Net uses 20.

#### Radius error and flow resistance (research level)

Iyer et al. stress the high sensitivity of vessel resistance to the reconstructed vessel radius [Iyer et al. 2023, Effect of reconstruction error on hemodynamics]. In steady laminar flow through a straight tube, resistance scales with the inverse fourth power of the radius (standard background, not read for this lecture), so missing a 50% stenosis entirely understates the resistance of that segment by a factor of $2^4 = 16$ (ours). The sensitivity of the pressure drop to the radius is the subject of ar8 and cm5.

#### Comparisons in the PPCAR-Net paper (research level)

Among the supervised methods of this lecture, PPCAR-Net reports the only table that runs several two-view coronary methods on one dataset with one protocol: all methods use the same view subsets and evaluation protocol [Ren et al. 2026, Section 4.2 RCA and LCA Reconstruction]. The NeCA++ paper does the same for neural fields fitted per patient, with DeepCA as its supervised comparison (ar4). PPCAR-Net evaluates one, two, and four input views [Ren et al. 2026, Section 4.2 RCA and LCA Reconstruction]. Its data are simulated projections of trees starting from the 1,000 source cases [Ren et al. 2026, A.1 Dataset and Target-Construction Details] of the public ImageCAS collection (Zeng et al. 2022), with a different geometry from DeepCA’s, a source-to-detector distance of 0.90 m, and a source-to-isocentre distance of 0.75 m [Ren et al. 2026, A.1 Dataset and Target-Construction Details, ‘Source, detector, and projection’]. On the 75-case test split of the right coronary artery (RCA) [Ren et al. 2026, Section 4.2 RCA and LCA Reconstruction] with two views, where the Chamfer distance is measured between the predicted and reference centreline point sets [Ren et al. 2026, Section 3.6 Evaluation Metrics], not between volumes as in DeepCA’s paper:

| Method | Dice | clDice | Chamfer (mm) | Connected components |
|----|----|----|----|----|
| 3DGR-CAR | 37.32 [Ren et al. 2026, Table 2] | 39.47 | 7.72 | 159.62 |
| DeepCA, rerun | 63.49 [Ren et al. 2026, Table 2] | 78.00 | 3.78 | 4.41 |
| PPCAR-Net, refined | 66.92 [Ren et al. 2026, Table 2] | 80.62 | 3.16 | 1.054 |
| AutoCAR | 68.76 [Ren et al. 2026, Table 2] | 79.13 | 3.24 | 3.35 |

Three points qualify the table. First, DeepCA’s 63.49 and 3DGR-CAR’s 37.32 are reruns. DeepCA’s own Ot(1) of 64.21 (§3) and 3DGR-CAR’s own Dice, reported on its own split and geometry (ar5), are not the same measurements. Second, the advantage of the vessel code is clearest in connectivity, about one connected component per tree against 3.35 for AutoCAR and 4.41 for DeepCA, while Dice favours AutoCAR. On the left coronary tree, DeepCA achieves the highest Dice and clDice [Ren et al. 2026, Section 4.2 RCA and LCA Reconstruction], 56.56 and 71.20 [Ren et al. 2026, Table 3] against 49.45 and 61.30 [Ren et al. 2026, Table 3] for PPCAR-Net. Third, the radius result is stated with care by the authors: the refinement recovers a visible narrowing, which indicates sensitivity to visible narrowing, rather than clinical stenosis detection [Ren et al. 2026, Section 4.4 Qualitative Reconstruction and Transfer to Real X-ray Angiography], and such models cannot reliably identify a specific stenosis that is concealed by overlap or foreshortening in every available view [Ren et al. 2026, Section 5 Discussion and Conclusion]. On real angiograms the paper shows one qualitative example, which does not constitute systematic clinical validation [Ren et al. 2026, Section 5 Discussion and Conclusion].

Iyer et al. were not included, because their method operates on uncalibrated input views and assumes a fixed number of artery branches [Ren et al. 2026, Section 4.1 Comparison model selection]. Their own evaluation is on synthetic trees, where the multi-stage network reaches a mean absolute error of 0.27 ± 0.18 mm [Iyer et al. 2023, Reconstruction of coronary trees] at the minimal stenosis diameter. The comparison with a single-stage network was made only on 10 single vessels [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance], not on trees. They also note a limit set by the pixel resolution: the difference between a 70 and 75% stenosis cannot be distinguished since it is smaller than the pixel resolution [Iyer et al. 2023, Effect of reconstruction error on hemodynamics].

The refinement has $S_g = 4$ shared-parameter geometry-refinement stages [Ren et al. 2026, Section 3.4 Projection-Guided Refinement] followed by $S_r = 3$ [Ren et al. 2026, A.2 Model Details, Training, and Evaluation Protocols, ‘Dense-radius refinement’] radius stages. The paper’s own ablation shows the value of the compressed code: replacing direct dense-centreline prediction with B-spline control-point prediction increases two-view RCA refined Dice from 22.18% to 66.92% [Ren et al. 2026, Section 4.3 Ablation Studies]. PPCAR-Net is fast, 121 ms [Ren et al. 2026, Table 10] for a refined prediction against 2.69 s for DeepCA with post-processing [Ren et al. 2026, Table 10], and the learned refinement beats direct optimisation of the same code: it achieves 66.92% RCA Dice, compared with 41.02% for direct optimisation, while requiring only 61 ms rather than 11 s [Ren et al. 2026, Section 4.3 Ablation Studies].

#### Distance fields (research level)

A third representation stores, for each point in space, the signed distance to the vessel wall. In DeepSDF’s terms, the magnitude of a point in the field represents the distance to the surface boundary and the sign indicates whether the region is inside (-) or outside (+) of the shape [Park et al. 2019, Abstract]. A signed distance function (SDF) is smooth across the wall, which helps with thin structures. VesselSDF uses it as a prior for vessel segmentation: it reformulates vessel segmentation as a continuous SDF regression problem [Esposito et al. 2025, Abstract]. It is not a projection method. It takes a volumetric CT scan [Esposito et al. 2025, Section 3.1 Problem Statement] and is tested on two public hepatic vessel segmentation datasets [Esposito et al. 2025, Section 4 Experiments], where it reaches a Dice of 0.72 [Esposito et al. 2025, Section 4 Experiments] against 0.69 for nnU-Net [Esposito et al. 2025, Section 4 Experiments] on the larger one, 303 scans [Esposito et al. 2025, Section 4 Experiments] against IRCADb’s 20 [Esposito et al. 2025, Section 4 Experiments], and ties with nnU-Net on IRCADb, 0.86 [Esposito et al. 2025, Section 4 Experiments] against 0.86 [Esposito et al. 2025, Section 4 Experiments], where the authors report comparable performance according to volume-based metrics [Esposito et al. 2025, Section 4.1 Results]. Its place in this lecture is as a representation that could be combined with a projector, which no paper read here has done. Neural fields that are fitted to the projections of one patient are the subject of ar4.

## 7. Evidence across papers

**In short.** Each method has been tested in its own setting, mostly on simulated images, and few have been compared on the same data. The table lists what each paper measured, on what, and how many views it used. Numbers from different rows cannot be compared.

| Method | Placement of $A$ | Data for the main numbers | Views | Real images | Comparison basis |
|----|----|----|----|----|----|
| X2CT-GAN (§2) | lifting, parallel | chest CT, simulated radiographs | 2, simultaneous | qualitative | own baselines |
| PerX2CT (§2) | lifting, perspective | chest CT, simulated radiographs | 2, simultaneous | qualitative | X2CT-GAN rerun |
| Cafaro et al. (§3) | backprojection, then refinement against the projections | brain MR angiography, projections simulated from binary 3D segmentations | 2, simultaneous | none | Denoiser reimplemented |
| DeepCA (§3) | backprojection of masks | coronary CT angiography, simulated motion | 2, sequential | 8 patients, 2D overlap | own baselines |
| Learned primal-dual (§4) | unrolled, 10 iterations | 2D ellipses and 2D CT phantoms | 30 (ellipses), 1000 (phantoms) | none | own baselines |
| LIRE, LIRE+, LIRE++ (§5) | unrolled, reversible | thorax, head and neck, and pelvic cone-beam CT | 400 to 720 (LIRE++ trained on 432 to 944) | LIRE++: planning CT reference | U-Net and earlier LIRE |
| 3DAngioNet (§6) | explicit mesh, rendered | 489 coronary segments, 15% for testing | 2 | yes, against commercial software | mesh baselines given its initialisation |
| Iyer et al. (§6) | explicit centreline and radius, no geometry | 5000 synthetic trees, 500 for validation | 2 to 3 | none | projection-based method |
| PPCAR-Net (§6) | explicit spline code, unrolled refinement | ImageCAS trees, simulated | 1, 2, or 4 | one qualitative case | three earlier methods rerun on one protocol |

Three gaps stand out.

- **Common benchmark for two-view angiography.** There is none. Among the supervised methods, only the PPCAR-Net table runs several methods on the same views and protocol, on simulated trees. The NeCA++ table does so for per-patient neural fields (ar4). The coronary and cerebral numbers of §3 and §6 come from different datasets, geometries, metrics, and, for coronary data, different simulations of motion.
- **Unrolled voxel networks at two views.** The learned primal-dual and LIRE results are for 30 to 1000 projections. PPCAR-Net unrolls its refinement at two views, but on a vessel code, not a voxel grid. Their memory analysis carries over (§5), but their accuracy gains have not been measured in the two-view regime.
- **Real-data evaluation.** It is thin. DeepCA’s eight patients are evaluated in 2D after rigid registration. 3DAngioNet uses real angiograms but its reference is a commercial reconstruction from the same views. The others report no quantitative results on real angiograms.

#### Reading a reported number (research level)

For each number quoted in this lecture, four facts decide what it means: the data and the simulator, the number of views and whether they are simultaneous, whether the figure is from the method’s own paper or a rerun by another group, and the metric with its tolerance. Two examples from this lecture show why. DeepCA’s two-view RCA result appears as Ot(1) 64.21 in its own paper and as Dice 63.49 in the PPCAR-Net table (§3, §6), and the NeCA++ paper reruns it once more on its own data (ar4). The two values are close, but they cannot confirm each other: the data, geometry, split, and metric all differ. X2CT-GAN’s PSNR is 26.19 dB in its own paper and 26.013 dB in PerX2CT’s rerun on a different split (§2). Here the closeness is reassuring, but the two numbers still answer different questions.

## 8. Summary and defaults

**In short.** Use the true projection geometry wherever a method touches the images. Use the projector inside the network when memory allows, and reversible blocks to reduce the memory. Give the radius of each branch its own loss. Treat numbers from different papers as answers to different questions.

- **Lifting.** Lift features along the true diverging rays. In the geometry of ar1, parallel copying misplaces a feature 50 mm off-axis by 3.6 to 4.3 mm at 60 mm from the isocentre (§2).
- **Backprojection and a 3D network.** A reasonable baseline for two views. Add a step that checks the result against the projections, as Cafaro et al. do, and evaluate on a view the network did not use, as DeepCA does (§3).
- **Unrolling.** Learned primal-dual keeps the projector exact and learns only how to use its outputs. It beat a post-processing U-Net in 2D CT (§4), but its accuracy at two views is untested.
- **Memory.** In 3D, standard backpropagation through eight iterations needs hundreds of GiB, with the volume blocks dominating at two views (§5). Reversible blocks with patch-wise computation bring training within a 24 GB graphics processing unit (GPU), at the cost of recomputation.
- **Explicit vessels.** A spline centreline with an uncompressed radius is compact, connected by construction, and can be refined by projecting it into the views (§6). A squared-error loss over the whole tree gives a missed stenosis a small share unless the rest of the tree is already fitted very well (0.12% with an assumed centreline error of 1 mm per coordinate, about 0.05% at the 2.57 mm per point of Iyer et al.’s tree network, about 6% at 0.1 mm). Within a per-branch radius loss the same stenosis carries 36%.
- **Evidence.** For every number, report the data, the simulator, the number and timing of views, own run or rerun, and the metric with its tolerance (§7).

## 9. Open questions

- **Unrolling at two views.** Whether learned primal-dual or LIRE-type networks outperform backprojection followed by a 3D network when only two views exist, and whether their advantage grows as the data get sparser, as the learned primal-dual authors expect.
- **Motion inside unrolled networks.** DeepCA learns motion correction from simulated rigid motion. An unrolled network applies one fixed projector to both views, and no paper read here models non-rigid cardiac motion between the views inside the iteration.
- **Radius accuracy at real stenoses.** The radius errors reported are averages over trees or over synthetic stenoses. The error at the minimal lumen of real stenoses, and its effect on the pressure drop (ar8), has not been measured for any of the learned methods here.
- **The synthetic-to-real gap.** All training pairs are simulated. Which parts of the gap, contrast, noise, scatter, motion, or segmentation errors, limit accuracy on real angiograms is not separated in any paper read here.
- **A shared benchmark.** The metrics and datasets that could serve are the subject of ar7.

## 10. Check yourself

1.  DeepCA backprojects two binary masks and passes their sum to a 3D network. Which of the four placements of the projector is this, and what does the network never see?
2.  A feature 30 mm off the central ray is copied along depth. How far is it misplaced at 40 mm from the isocentre towards the detector, with source-to-isocentre distance (SOD) 765 mm?
3.  Which parts of a learned primal-dual iteration are learned, and which are fixed?
4.  Reducing the number of views from 720 to two cuts the memory of one unrolled iteration on a $256^3$ volume by about three quarters. Why does it not cut more?
5.  A tree has 800 sampled points and a missed stenosis covers 5 of them. Why can a squared-error loss over the whole tree stay almost unchanged, and what change to the loss did Iyer et al. make?
6.  PPCAR-Net reports DeepCA’s two-view right coronary artery (RCA) Dice as 63.49, and DeepCA reports its own Ot(1) as 64.21. Name two reasons why these are different measurements.

Answers

1.  Backprojection once, before the network (§3). The network never sees the projector again, so it cannot check its output against the images.
2.  $30 \times 40 / (765 + 40) = 1.5$ mm (§2).
3.  The dual and primal update blocks are learned, different in every iteration. The projector $A$ and its adjoint $A^\top$ are fixed (§4).
4.  With two views the dual blocks shrink to 0.09 GiB per layer, but the volume blocks stay at 12 GiB per layer, so one iteration still needs 24.2 GiB (§5).
5.  The stenosis contributes a few squared errors among thousands: 0.12% of the loss in the example of §6 with an assumed centreline error of 1 mm per coordinate, about 0.05% at Iyer et al.’s tree error of 2.57 mm per point, about 6% at 0.1 mm. Iyer et al. trained a separate radius head for each branch, and in the example the stenosis is 36% of its branch’s radius loss, against 12% of the radius term over the whole tree.
6.  Different data and geometry (ImageCAS trees against DeepCA’s coronary CT angiography set), different metrics (Dice against overlap with a 1 mm tolerance), and a rerun by another group against the authors’ own run (§6, §7).

## References

- Adler and Öktem 2017. Learned Primal-dual Reconstruction. https://arxiv.org/abs/1707.06474
- Bransby et al. 2023. 3D Coronary Vessel Reconstruction from Bi-Plane Angiography using Graph Convolutional Networks. https://arxiv.org/abs/2302.14795
- Cafaro et al. 2024. Two Projections Suffice for Cerebral Vascular Reconstruction. https://papers.miccai.org/miccai-2024/paper/1481_paper.pdf
- Corona-Figueroa et al. 2024. Repeat and Concatenate: 2D to 3D Image Translation with 3D to 3D Generative Modeling. https://arxiv.org/abs/2406.18422
- Esposito et al. 2025. VesselSDF: Distance Field Priors for Vascular Network Reconstruction. https://arxiv.org/abs/2506.16556
- Gomez et al. 2017. The Reversible Residual Network: Backpropagation Without Storing Activations. https://arxiv.org/abs/1707.04585
- Gregor and LeCun 2010. Learning Fast Approximations of Sparse Coding. https://icml.cc/Conferences/2010/papers/449.pdf
- Hammernik et al. 2017. Learning a Variational Network for Reconstruction of Accelerated MRI Data. https://arxiv.org/abs/1704.00447
- Isensee et al. 2021 (abstract). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. https://doi.org/10.1038/s41592-020-01008-z
- Iyer et al. 2023. A multi-stage neural network approach for coronary 3D reconstruction from uncalibrated X-ray angiography images. https://pmc.ncbi.nlm.nih.gov/articles/PMC10579444/
- Jin et al. 2016. Deep Convolutional Neural Network for Inverse Problems in Imaging. https://arxiv.org/abs/1611.03679
- Kyung et al. 2023. Perspective Projection-Based 3D CT Reconstruction from Biplanar X-rays. https://arxiv.org/abs/2303.05297
- Monga et al. 2019. Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing. https://arxiv.org/abs/1912.10557
- Moriakov et al. 2022. End-to-end Memory-Efficient Reconstruction for Cone Beam CT. https://arxiv.org/abs/2205.07358
- Moriakov et al. 2024. Equivariant Multiscale Learned Invertible Reconstruction for Cone Beam CT. https://arxiv.org/abs/2401.11256
- Moriakov et al. 2025. Equivariant Multiscale Learned Invertible Reconstruction for Cone Beam CT: From Simulated to Real Data. https://arxiv.org/abs/2512.21180
- Park et al. 2019. DeepSDF: Learning Continuous Signed Distance Functions for Shape Representation. https://arxiv.org/abs/1901.05103
- Putzky and Welling 2019. Invert to Learn to Invert. https://arxiv.org/abs/1911.10914
- Ren et al. 2026. PPCAR-Net: Projection-Refined Parametric 3D Coronary Artery Reconstruction from Sparse X-ray Angiographic Views. https://arxiv.org/abs/2610.09383
- Ronneberger et al. 2015. U-Net: Convolutional Networks for Biomedical Image Segmentation. https://arxiv.org/abs/1505.04597
- Shen et al. 2019 (abstract). Patient-specific reconstruction of volumetric computed tomography images from a single projection view via deep learning. https://doi.org/10.1038/s41551-019-0466-4
- Wang et al. 2024 (DeepCA). DeepCA: Deep Learning-based 3D Coronary Artery Tree Reconstruction from Two 2D Non-simultaneous X-ray Angiography Projections. https://arxiv.org/abs/2407.14616
- Ying et al. 2019. X2CT-GAN: Reconstructing CT from Biplanar X-Rays with Generative Adversarial Networks. https://arxiv.org/abs/1905.06902
- Zeng et al. 2022. ImageCAS: A Large-Scale Dataset and Benchmark for Coronary Artery Segmentation based on Computed Tomography Angiography Images. https://arxiv.org/abs/2211.01607
- Çiçek et al. 2016. 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation. https://arxiv.org/abs/1606.06650
