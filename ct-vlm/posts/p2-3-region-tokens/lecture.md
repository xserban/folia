# Organ- and region-level tokens in 3D CT VLMs: grounding and counterfactual faithfulness

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-3-region-tokens/ · version v0.5 (2026-12-02) · preview: not approved · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 75 minutes at the default depth. Numbers marked “our derivation” are computed in the figure code from a synthetic model or from illustrative organ volumes, not taken from a paper.*

## Introduction

**In short.** A CT vision–language model (VLM) can write a correct-sounding report without having looked at the part of the scan the report talks about. This lecture asks two questions. First, how can the visual input to the language model be organised by anatomy, so that “the right lower lobe” corresponds to something the model can actually find among its inputs? Second, how can we test whether a sentence the model writes depends on the image evidence for it at all? The second question has a practical answer: change the image in a controlled way (erase an organ, swap in another patient’s scan) and see whether the sentence changes.

A radiology report is organised by anatomy. “There is a 6 mm nodule in the right lower lobe” names an organ, a side, a size and a finding. A VLM that writes such a sentence has to have had, among its inputs, something that carries the nodule, and it has to know where that something came from. Neither is guaranteed. Phase 1 showed how a CT encoder turns a scan into a grid of patch tokens, and how much of a small lesion survives when those tokens are averaged (P1.2, §6). Phase 2 is about the interface between that encoder and a language model: how many visual tokens it receives and how they are compressed (P2.1), how their positions are encoded (P2.2), and how the cost of reading them is managed (P2.4). This lecture is about their organisation by anatomy and about testing whether the language model uses them.

The authors of ORGANIC-3D give the motivation: diagnostic accuracy and text quality do not establish whether predictions depend on the relevant anatomical evidence [Liu et al. 2026b, §1, ¶1], because VLMs may exploit language priors, co-occurring findings or acquisition cues [Liu et al. 2026b, §1, ¶2]. They also cite earlier work finding that in some settings, removing the image can even improve question answering [Liu et al. 2026b, §1, ¶2]. A model whose answers improve without the image is answering from text patterns.

### The running example

We follow one chest CT throughout, the same as in Phase 1: a 192 × 192 × 192 crop at 2 mm spacing, cut into 8 × 8 × 8 patches, giving 24³ = 13,824 patch tokens, each covering a 16 mm cube (4.1 mL). Its reference report has three sentences:

1.  “There is a 6 mm nodule in the right lower lobe.”
2.  “Small left pleural effusion.”
3.  “Coronary artery calcifications.”

Each sentence tests something different. The nodule is small (0.11 mL, about 3% of one token’s volume; our arithmetic) and on a specific side. The effusion is larger but its side matters. Coronary calcification is common in older patients and co-occurs with other findings, so a model can often guess it from the rest of the scan, or from the patient’s apparent age, without looking at the coronary arteries.

We pass the scan through four stages: a VLM that sees the scan through one global vector (§1); a VLM that sees region tokens (§2–3); a set of controlled edits that test whether each sentence depends on its organ (§4); and a check of whether the model’s evidence lies where the finding is (§4).

### Scope of the lecture

§1 describes what goes wrong when a scan reaches the language model as a few global vectors. §2 compares the ways published CT VLMs build tokens per region: grid cells, organ masks, mask-selected token sets, learned anatomy queries and routed attention. §3 covers what these designs inherit from the segmentation model that defines the regions. §4 defines the counterfactual tests: image removal, patient swaps, matched pairs, organ and lesion erasure with a control, laterality swaps, occlusion maps and localisation against chance. §5 covers training objectives that make the answer depend on the evidence. §6 covers the routes by which evidence reaches the language model as text: lesion measurements, concept lists and retrieved report sentences. §7 puts the published results side by side and states which comparisons the numbers support. §8–9 summarise and list open problems.

The lecture assumes P1.2 (pooling and dilution, organ-level grounding in the encoder) and P1.3 (AUROC, F1, report metrics, CT-RATE). Quantities derived there are referred to, not derived again.

## Background: visual tokens, hallucination and faithfulness

**In short.** A CT VLM turns the scan into a sequence of vectors (visual tokens), maps them into the language model’s input space and places them before the text. The language model then predicts the report one word piece at a time. Every output, including a yes/no answer, has a probability, and comparing the probability of the same answer under two different scans tells us how much the answer depends on what differs between them. A *hallucination* is a statement the image does not support. A *faithful* output is one that depends on the evidence it claims to rest on. Testing faithfulness means changing the evidence and watching the output.

### Visual tokens and the language model

A language model (in VLMs, a large language model or LLM) is autoregressive: given a sequence of tokens, it outputs a probability for each possible next token, and text is generated by choosing a token, appending it and repeating. A VLM extends the input: the image encoder produces a set of vectors, a small network (the projector, usually an MLP) maps each into the language model’s embedding space, and the results are inserted into the sequence as if they were word tokens. P2.1 covers projectors and how many visual tokens to keep; P2.2 covers how their positions are encoded. Here what matters is that the language model sees a list of vectors and nothing else about the image. Whether one of those vectors corresponds to the right lower lobe, and whether the language model can tell which one, is decided by how the list was built.

The probability of an answer is the quantity every test in this lecture uses. For a yes/no question “Is there a lung nodule?” (the visual question answering, or VQA, format), a VLM scores a finding by its probability of answering “Yes” [Liu et al. 2026b, §3.1 (paragraph heading 1), ¶1]. Write $p_f(V)$ for that probability on scan $V$. A score like this can be ranked across patients and summarised by AUROC, as in P1.3. For a generated report, the analogous quantity is the probability the model assigns to the reference sentences, or whether a finding appears in the text at all.

It is often convenient to work with log-probabilities. If the correct answer has probability $p$ on the patient’s own scan and $p'$ on an altered scan, then

$$
d = \log p - \log p'
$$

measures how much more likely the answer is on the original. $d = 0$ means the alteration did not matter; $d = 1$ means the answer is $e \approx 2.7$ times as likely on the original; $d = -1$ means the altered scan made it more likely. §5 trains on exactly this quantity.

### Hallucination and language priors

A hallucination in a report is a statement the scan does not support. In CT VLMs, reported examples include whole findings: Med3DVLM’s authors note that their model generates incorrect findings such as hepatic steatosis and iliac arteriovenous malformation [Xin et al. 2025, §4.2.2, ¶2], and that mentions of left ureter abnormalities and renal cortical thinning appear hallucinated [Xin et al. 2025, §4.2.2, ¶2].

The term comes from image captioning, where models are prone to hallucinating objects not in the scene, and standard metrics, which measure similarity to reference captions, may not capture this [Rohrbach et al. 2018, abstract]. The CHAIR metric (Caption Hallucination Assessment with Image Relevance) introduced there is, as the authors of POPE (Polling-based Object Probing Evaluation, introduced below) summarise it, the proportion of objects in the caption that are not in the image [Li et al. 2023b, §3.1, ¶1], and its authors found that models scoring best on sentence metrics do not always hallucinate less, and that models which hallucinate more tend to make errors driven by language priors [Rohrbach et al. 2018, abstract]. For large VLMs, the authors of POPE, a benchmark that polls the model with yes/no questions about objects, showed that objects that appear frequently or co-occur with the objects in the image are prone to be hallucinated [Li et al. 2023b, abstract]. A CT report has the same structure as a caption with a fixed vocabulary of findings, so these measures transfer directly: the share of stated findings absent from the reference is CHAIR for reports.

One source of hallucination is the language prior: the language model has learned which sentences tend to appear in reports, and some sentences are likely whatever the image shows. Chest CT reports of older patients often mention coronary calcification; reports that mention an effusion often mention atelectasis. A model can reach a respectable score by writing these likely sentences. A second source is the co-occurring cue: the model does look at the image, but at the wrong part of it (emphysema predicting a nodule, a pacemaker predicting cardiomegaly). Both produce correct sentences for the wrong reason, and both fail when the usual association does not hold in the patient at hand. General VQA research tested this with a dataset: VQA-CP gives train and test sets different answer priors for every question type [Agrawal et al. 2017, abstract], and existing models degraded significantly [Agrawal et al. 2017, abstract]. The MMStar authors found that visual content is unnecessary for many benchmark samples; GeminiPro reaches 42.9% on MMMU without any visual input [Chen et al. 2024e, abstract] (MMMU is a multi-discipline benchmark of college-level questions with images) (Chen et al. 2024e). In medicine, ProbMed pairs each question with adversarial counterparts carrying negated or hallucinated attributes [Yan et al. 2024, abstract], and under this probing state-of-the-art models perform worse than random guessing [Yan et al. 2024, abstract]; even the best were close to random on Condition/Finding and Position questions [Yan et al. 2024, §1, ¶4], the two categories a region-level report needs.

### Faithfulness and counterfactual tests

Faithfulness is a term from interpretability research, where a faithful interpretation is one that accurately represents the reasoning process behind the model’s prediction [Jacovi and Goldberg 2020, §1, ¶4], as distinct from plausibility: plausibility is how convincing an interpretation is to humans, faithfulness how accurately it reflects the model’s reasoning [Jacovi and Goldberg 2020, §2, ¶2]. Applied to a generated report, the sentence plays the role of the interpretation: it claims that the scan shows a nodule. An output is faithful to the evidence when it depends on that evidence. The definition is about the model’s behaviour, not about whether the output is correct: a correct sentence written from the language prior is unfaithful; an incorrect sentence that the model wrote because of a real but misread shadow is faithful to that shadow.

Jacovi and Goldberg also argue that faithfulness should be graded rather than binary [Jacovi and Goldberg 2020, abstract]; the tests in §4 produce graded numbers for this reason. Dependence cannot be read off a single output. It is tested with a counterfactual: an altered input in which one thing differs. If the nodule sentence disappears when the right lung is replaced with normal tissue, and does not disappear when the liver is replaced instead, the sentence depended on the right lung. ORGANIC-3D’s authors describe this contrast directly: unlike spatial grounding, which localises findings, controlled edits test whether a prediction changes when the image evidence is removed or altered [Liu et al. 2026b, §1, ¶3]. Localisation and dependence can come apart: a model can point at the nodule (good localisation) and still write the sentence when the nodule is erased (poor dependence), and the reverse.

### Segmentation masks

Most region-token designs need to know where each organ is. That comes from a segmentation mask: a label per voxel saying which structure it belongs to. Masks drawn by radiologists exist only for comparatively small sets, so the CT VLMs in this lecture use pseudo-masks from an automatic segmenter. Three of the systems in this lecture use TotalSegmentator, which was trained on 1204 CT examinations to segment 104 anatomical structures (27 organs, 59 bones, 10 muscles, 8 vessels) [Wasserthal et al. 2022, ¶5 of the extracted text] and reached a Dice score of 0.943 on its test set [Wasserthal et al. 2022, ¶6 of the extracted text]. Dice is an overlap index between a predicted and a reference mask: twice the shared volume divided by the sum of the two volumes, 1 for perfect overlap and 0 for none. Later versions cover more structures (OmniCT uses 117, §2). A Dice of 0.94 averaged over large organs says little about whether a 6 mm lesion, or an organ distorted by disease, is segmented correctly; §3 returns to this.

### Multiple-instance learning without lesion masks

A second way to tie a label to a region needs no masks of lesions. In multiple-instance learning, a label is attached to a bag of items (the scan’s tokens), and the model learns which items carry it. FORA’s authors summarise the appeal: multiple-instance learning lets spatial evidence be learned without lesion-level annotation [Er et al. 2026, §1, ¶4]. The usual mechanism is an attention weight per token: the scan-level score is a weighted average of token scores, and the weights show where the model found the evidence. §2 and §4 use FORA as the main example.

## 1. Global representations and region-level errors

**In short.** The simplest CT VLM gives the language model a handful of vectors that summarise the whole scan. Such a summary can carry enough to say whether an effusion is present, and still lose where it is, which side it is on and how big it is. Measurements on a published CT encoder show that its average-pooled global vectors use only about two directions for most of their variation. A language model that receives such a summary has to fill in the details from what reports usually say, which is the setting in which hallucinated findings and side errors appear.

### Content of a global vector

Take the running example through a VLM that receives one global vector per scan, the mean of the 13,824 patch tokens. P1.2 (§6) showed what averaging does to a small lesion: if features add linearly, the nodule’s contribution to the mean is its share of the volume. The 6 mm nodule occupies 0.113 mL, 2.8% of one 4.1 mL token, so its share of the global mean is 2.8% / 13,824 ≈ 2 × 10⁻⁶ (our derivation, js/math/faith.js). An encoder trained with reports can do better than linear averaging, because it can learn features that respond strongly to nodules wherever they are. But it cannot record, in a single vector, which of the two lungs the nodule is in unless it devotes separate directions to “nodule, right” and “nodule, left”, and the same for every finding and location the report might mention.

AdaRAG-CT’s authors measured how many directions such vectors actually use. Their probes show the information is there: across three encoders (CT-CLIP, fVLM and ViSD-Boost), linear probes reach AUC 0.59 to 0.97 on 18 abnormalities [Liang et al. 2026a, §3.1, ¶1]. But average-pooled CT-CLIP concentrates 90% of its variance in only 2 principal components (participation ratio 1.4) [Liang et al. 2026a, §3.1, ¶1], and organ-level embeddings from ViSD-Boost and fVLM use about 4–9 of 256 [Liang et al. 2026a, §3.1, ¶1]. Here dim90 is the number of principal components needed to explain 90% of the variance across scans, and the participation ratio is a smooth version of the same count. Max pooling, the variant AdaRAG-CT feeds its language model, inflates dim90 to about 110 but leaves the participation ratio at 6.7, which the authors read as long-tail noise rather than signal [Liang et al. 2026a, §3.1, ¶1]. For comparison, CLIP ViT-B/32 on ImageNet has dim90 = 243 and a participation ratio of 64.4, about 45 times CT-CLIP’s [Liang et al. 2026a, §3.1, ¶1].

The dominant directions are not where the diagnostic signal lives: a probe on the top 2 principal components reaches only 0.552 mean AUC, against 0.746 on the lower half [Liang et al. 2026a, §3.1, ¶1]. The authors’ interpretation is the one this lecture builds on: high binary AUC can come from one or two directions without fine-grained detail such as laterality, severity and co-occurrence [Liang et al. 2026a, §3.1, ¶1]. A probe that answers “effusion, yes or no” can succeed; a report generator that must write “small left pleural effusion” needs the side and the size, and the embedding may not hold them.

### Consequences for the language model

If the visual input does not carry the details, the language model supplies them. Two observations point this way. First, a larger language model did not help: in AdaRAG-CT’s 5-vector model on CT-RATE, replacing the 8B generator with a 70B one gave clinical F1 0.405 against 0.455 [Liang et al. 2026a, §3.1, ¶1], and the AMOS-MM design-space study found report generation largely independent of LLM size from 2B to 14B [Baharoon et al. 2025, ¶36 of the extracted text]. A bottleneck before the language model would produce this pattern. Second, a stronger language prior can make things worse: AdaRAG-CT’s authors expect a 70B generator to produce more confident hallucinations from the same visual input [Liang et al. 2026a, §6, ¶2]; this is their expectation, not a measurement.

Side errors are the clearest region-level error, because the finding is right and only its location is wrong. ORGANIC-3D’s laterality test scores a scan against a sentence and against the same sentence with its side swapped, and counts how often the correct side scores higher. The scan stays the same and only the sentence changes [Liu et al. 2026b, §3.1 (paragraph heading 4), ¶3]. Measured on encoders (the image–text models that VLMs are built on), public encoders reach at most 66% laterality accuracy [Liu et al. 2026b, §1, ¶4], where 50% is chance. For the running example, an encoder at that level would prefer “left lower lobe” for the right-sided nodule about one time in three, and a VLM built on it would have to get the side from somewhere else.

### Failure modes of the three example sentences

Under a global representation, the running example’s three sentences fail in different ways:

| Sentence | What the global vector can carry | Likely failure |
|----|----|----|
| 6 mm nodule, right lower lobe | weak evidence that a nodule exists somewhere | missed (signal diluted), or written with the wrong side or size |
| small left pleural effusion | presence of effusion | side or size filled in from typical reports |
| coronary artery calcifications | presence of calcification, or only cues that predict it (age, emphysema, aortic calcification) | written correctly from co-occurring cues, without dependence on the coronary arteries |

The third row is the one that accuracy metrics cannot detect: the sentence is correct, so it raises every score in P1.3, but it would also be written for a patient of the same age whose coronary arteries are clean. §4 builds the tests that tell these cases apart.

### The survey’s recommendation

A recent survey of volumetric radiology models draws the design conclusion: the encoder should not collapse the scan into a single global embedding before clinically important locations have been protected [Ye et al. 2026, §3.3.1, ¶8]. The next section describes how published models protect them.

## 2. Constructing region tokens

**In short.** Instead of one summary of the scan, the language model can receive one or a few tokens per region. Regions can be fixed blocks of the grid, organs from a segmentation, or learned “slots” that the model trains to attend to particular organs. Each choice decides three things: how many tokens the language model reads, how much a small lesion is diluted inside the token that carries it, and how the language model knows which token is which organ. A token for the right lung is useful only if the language model can tell that it is the right lung.

### Five designs

The published CT VLMs build region tokens in five ways. Figure 1 shows them on one axial slice of the running example’s token grid.

**Grid cells.** Pool fixed blocks of the patch grid, for example 4 × 4 × 4 patches, giving 6 × 6 × 6 = 216 tokens for the running example. This needs no segmentation and is the baseline in compression work (P2.1). The cost is that a block mixes whatever falls in it: ORCA’s authors describe grid average as a baseline that can blend anatomy, lesion and air into one token [Liang et al. 2026c, abstract]. With 64 patches per cell, the 6 mm nodule’s linear share of its cell is about 4.3 × 10⁻⁴ (our derivation).

**Organ masks, one token per region.** Average the patch features inside each organ’s mask. MedRegion-CT takes pseudo-masks for six regions (lungs, airway, mediastinum, heart, musculoskeletal system, abdomen) from a universal segmentation model [Kyung et al. 2025b, §3, ¶1], and computes the mask token as the mask-weighted average of a layer’s features [Kyung et al. 2025b, §3.2, ¶2]:

$$
k_l(o) = \sum_{(i,j)} f_l(i,j)\,\frac{m(i,j,o)}{\sum_{(i',j')} m(i',j',o) + \epsilon},
$$

where $f_l(i,j)$ is the layer-$l$ feature of spatial token $j$ on axial slice $i$, the sums run over all $D \times T$ slice–token positions of the volume, and $m(i,j,o)$ is the mask of region $o$. It does this at MedSigLIP layers 6, 12, 18 and 24 [Kyung et al. 2025b, §3.2, ¶2], combines the four, and represents each region by a single condensed mask token [Kyung et al. 2025b, §3.2, ¶4]. The encoder is a 2D model applied slice by slice (MedSigLIP [Kyung et al. 2025b, §3, ¶1]), so “patch features” here are slice features. If the right lung were its own region in the running example (MedRegion-CT pools both lungs into one), its token would average about 671 patch tokens (2.75 L at 4.1 mL each), and the nodule’s linear share would be about 4 × 10⁻⁵ (our derivation, illustrative organ volume). That is smaller than in a grid cell, not larger: an organ token is better at saying *which organ*, and worse at keeping a small lesion, than a block of the same scan. MedRegion-CT also keeps the slice-level tokens (fast tokens, one average per organ-bearing slice [Kyung et al. 2025b, §3.1, ¶1], and slow tokens harvested within the mask [Kyung et al. 2025b, §3.1, ¶1]), so the region tokens are added to the visual input rather than replacing it.

**Mask-selected token sets.** Keep the tokens inside each organ instead of averaging them all, and compress each organ’s set to a fixed number. OmniCT selects, for the organ a question is about, the tokens inside that organ’s TotalSegmentator mask (the masks cover 117 structures) [Lin et al. 2026a, §2.2, ¶2], compresses them to a fixed count $L_c$, which the authors describe as a magnification effect for small organs [Lin et al. 2026a, §2.2, ¶3], and concatenates the organ tokens with the global visual tokens [Lin et al. 2026a, §2.2, ¶4]. Only the target organ’s set is added, so organ identity comes from which organ was selected for the question rather than from an order over many organs; a fixed count means a small organ gets as many tokens as a large one.

**Learned anatomy queries.** Let the model learn its own region tokens with cross-attention: a set of learned query vectors each attend over all patch tokens and return one output. ORGANIC-3D’s encoder has 144 anatomy queries, 8 per organ group (16 groups) and 16 global [Liu et al. 2026b, §3.2 (paragraph heading 1), ¶1]; each extracts information from all patch tokens through two cross-attention blocks [Liu et al. 2026b, §3.2 (paragraph heading 1), ¶1]. Nothing forces a “right lung” query to look at the right lung, so the authors add a training loss that rewards attention inside the organ’s mask; the mask is not applied to the attention itself [Liu et al. 2026b, §3.2 (paragraph heading 3), ¶5], and no masks or edits enter the model at test time [Liu et al. 2026b, §3.2 (paragraph heading 3), ¶6]. The lesion’s share in such a token is set by learned attention weights, not by a fixed pool; P1.2 (§6) covers what learned pooling can and cannot recover.

**Routed attention.** Keep all tokens, but for each finding, push attention towards its organs. FORA derives 63 regions from organ segmentations and assigns a token to a region that covers at least 25% of it [Er et al. 2026, §4.5, ¶2]; tokens outside the route get a learned penalty, initialised at the softplus of 5, subtracted from their attention score [Er et al. 2026, §4.5, ¶2], so that a finding attends mainly to its organs while every token remains available [Er et al. 2026, §4.5, ¶2]. With the initial penalty, softplus(5) ≈ 5.01 (softplus(x) = ln(1 + eˣ), a smooth version of max(0, x) that keeps the penalty positive), and equal scores, the 1,221 lung tokens of the running example would receive 93.5% of the attention mass and the other 12,603 tokens 6.5% (our derivation). A large lesion outside the route can still win attention if its score is high enough, because the penalty is finite. FORA uses routing in its classifier, not as tokens for its report writer (§6).

**Figure 1.** **Region designs on one axial slice of the running example.** The 24 × 24 grid is one slice of the 24³ patch tokens (schematic anatomy; patient right on the left of the image, as on a radiological display). The pink circle is the 6 mm nodule in the right lower lobe. Choose a design to see which tokens are pooled together, how many tokens the language model receives for the whole volume, the nodule’s linear share of the token that carries it, what the design needs at test time and how the language model can tell which organ a token stands for. With organ masks, the right lung’s token averages about 671 patch tokens and the nodule’s share is 4.1 × 10⁻⁵; a grid cell of 64 patches gives 4.3 × 10⁻⁴; the global mean gives 2.0 × 10⁻⁶. For routed attention, the slider sets the penalty on tokens outside the route; at FORA’s initial value, softplus(5) ≈ 5.01, 93.5% of the attention mass stays in the lungs when all scores are equal. The anatomy-query view draws illustrative attention weights (1 on the right lung, 0.08 on the left lung, 0.03 elsewhere), not weights measured in ORGANIC-3D. All numbers are our derivation from illustrative organ volumes (right lung 2.75 L, both lungs 5.0 L).

### Organ identity of a token

A region token helps only if the language model can tell what region it stands for. Four mechanisms are in use.

*Fixed order.* ORGANIC-3D’s VLM arranges visual tokens in a fixed organ order to preserve organ identity through their positions [Liu et al. 2026b, §3.3 (paragraph heading 1), ¶1]. A given slot in the visual prefix always holds the same organ group’s tokens, and the language model, which sees token positions (P2.2), can learn that.

*Markers in the prompt.* MedRegion-CT injects its mask tokens at fixed prompt positions marked by special tokens [Kyung et al. 2025b, §3.2, ¶5]. The prompt can name the region next to its token, so identity is carried in text.

*Explicit position codes.* ORCA, a training-free compression method, adds a sinusoidal encoding of each merged region’s centroid. Without it, its probes find that location, measured on COLIPRI as the $R^2$ of a regression on organ position, sits at about 0.25 and the centroid lifts it to about 0.66 [Liang et al. 2026c, unnumbered section 4.4.2 (paragraph heading 1), ¶1], because location survives only in the token ordering, which a readout cannot use [Liang et al. 2026c, unnumbered section 4.4.2 (paragraph heading 1), ¶1]. The probe in that experiment is a readout over a set of tokens; a language model with positional encodings can use order. In general, if a region token’s identity is encoded neither in its position nor its order nor the text next to it, the language model has no way to tie it to an organ.

*Recognition from the features.* Reg2RG does the opposite of a marker. Its authors argue that giving the region’s name could bias generation: the model might rely on the name rather than the local features [Chen et al. 2024g, §3.4, ¶2], so the model learns to recognise the region by predicting the prefix “The region \[i\] is \[area name\]” [Chen et al. 2024g, §3.4, ¶3]. The recognition results show where identity from features fails: lung F1 0.443 and pleura F1 0.442, every other region 0.96 or above [Chen et al. 2024g, Table 3 (§4)]. The authors attribute the low lung and pleura results to the SAT segmentation module (a text-prompted universal segmentation model), which struggles to produce masks that differentiate these closely related regions [Chen et al. 2024g, §4.3.3, ¶1]. Identity recognised from the features therefore depends on the masks that cut out those features. For the running example this is the effusion sentence: the pleural space is where the effusion is, and a model that cannot separate the pleura token from the lung token can attach the effusion to either.

### Inputs to the language model by design

| Design | Example | Visual tokens for the LLM | Mask at test time | Organ identity |
|----|----|----|----|----|
| Global vector | CT-CLIP embeddings in AdaRAG-CT (with 4 organ vectors from ViSD-Boost) | 5 vectors | not stated in AdaRAG-CT; yes for the ViSD-Boost vectors, per ORGANIC-3D’s description of ViSD-Boost | separate projector per vector |
| Grid cells | grid-average baseline (P2.1) | e.g. 216 | no | position (P2.2) |
| Mask-guided local features | Reg2RG | global 32 + texture and geometry per region | yes (SAT) | predicted region name |
| Organ mask, one token per region | MedRegion-CT | slice tokens + 6 region tokens | yes (pseudo-masks) | `<region>` markers |
| Mask-selected token sets | OmniCT | global tokens + $L_c$ tokens of the question’s target organ | yes (TotalSegmentator) | organ chosen per question |
| Learned anatomy queries | ORGANIC-3D | 144 | no (masks only in a training loss) | fixed order |
| Routed attention | FORA | all patch tokens for the classifier; 512 latent + focus tokens + zoomed views for the writer | yes, soft (classifier) | the finding’s route |

AdaRAG-CT’s input is a mixed case: each scan is represented by K = 5 embeddings, one global max-pooled CT-CLIP embedding and four ViSD-Boost organ embeddings [Liang et al. 2026a, §4.1, ¶1], and each has its own 2-layer projector [Liang et al. 2026a, §4.1, ¶1]. Its organ vectors are region tokens of the simplest kind, one per organ, with identity carried by which projector they pass through.

Two further designs pass the mask to the model instead of using it for pooling. In the AMOS-MM design-space study the authors embed the volume and the organ segmentation mask separately and concatenate their embeddings before the LLM [Baharoon et al. 2025, ¶32 of the extracted text]. Reg2RG uses masks from a universal segmentation module to capture local features for each referring region [Chen et al. 2024g, abstract] and decouples them into texture, from the cropped masked volume, and geometry, from the uncropped mask [Chen et al. 2024g, Figure 2 (§3)]; its regions are the 10 chest regions of RadGenome-ChestCT’s reports [Chen et al. 2024g, §4.1, ¶2]. Here the mask is evidence in its own right: organ shape and size are visible to the model, which matters for findings such as cardiomegaly that are defined by size.

#### Region tokens and the dilution argument (research level)

The organ-token row of Figure 1 shows that pooling within an organ does not concentrate a small lesion; the right lung contains more patch tokens than a 4 × 4 × 4 grid cell, so its average dilutes the nodule more. What an organ token gains is identity: a nodule signal in the “right lung” token says *right lung*. Whether the signal survives depends on the pooling. Mean pooling over 671 tokens (MedRegion-CT’s Eq. 4 is a masked mean) keeps a linear share of 4 × 10⁻⁵; a learned query can weight the nodule’s token heavily if it has learned to; OmniCT’s fixed per-organ count keeps more tokens for a small organ but the same ratio for a large one. MedRegion-CT’s own error analysis makes the point from the other side: the large airway, the one region where it is not best, is uniquely vulnerable to feature dilution because of its tubular structure and small volumetric footprint [Kyung et al. 2025b, S3a.p1].

#### Token counts and the cost of regions (research level)

Region tokens are cheap compared with patch tokens: 6 region tokens, or 144 query outputs, against 13,824 patches. Designs that add region tokens to a full set of patch or slice tokens (MedRegion-CT, OmniCT) pay for both. P2.1 compares token budgets and P2.4 the memory cost of long visual prefixes. Here, the number of region tokens is fixed by the anatomy list, so organ identity can be kept at a cost that does not grow with resolution.

## 3. Dependence on the segmenter

**In short.** A design that pools by organ masks at test time inherits the segmentation model’s limits. What it cannot segment, the language model cannot see as a region; where it merges left and right, the language model cannot tell them apart; where disease distorts an organ, the mask may cut the finding out. The measured gains from adding masks are also smaller than the designs suggest, often within the noise of a single run. Designs that use masks only during training avoid the test-time dependence but must learn the regions themselves.

### Consequences of the segmenter

For a mask-pooled design, the segmenter fixes the vocabulary of regions and their boundaries. Three consequences have been reported.

*Missed lesions.* MedRegion-CT computes lesion attributes from TotalSegmentator’s lesion masks, so the detectable lesion types are determined by the segmentation model [Kyung et al. 2025b, §3.3, ¶3]. Its authors stratified nodule detection by size: MedRegion-CT achieves the highest detection rates for mid-to-large nodules [Kyung et al. 2025b, S5a.p1], but a noticeable performance drop occurs for very small nodules [Kyung et al. 2025b, S5a.p1], a bin printed as “≤ 5 mm³” (the unit reads as a diameter of at most 5 mm). In that bin TotalSegmentator failed to identify the target lesion in 110 out of 160 micro-nodule cases [Kyung et al. 2025b, S5a.p1], and the authors conclude that the model’s sensitivity is constrained by the detection limits of the upstream segmentor [Kyung et al. 2025b, S5a.p1]. The 6 mm nodule of the running example sits just above that bin, so the 110-of-160 rate is a warning from the next smaller size class, not a rate for this nodule. It would be described by measurement only if the segmenter found it; otherwise it must be read from the visual tokens, where it is diluted (§2).

*Merged classes and laterality.* A segmenter that has one class for both kidneys gives one kidney token. ORGANIC-3D’s authors note that gating limits laterality: RADAR+ assigns left and right kidneys to one class [Liu et al. 2026b, §4.3 (paragraph heading 4), ¶1], and their occlusion maps show the consequence: RADAR+ detects a right kidney tumour while highlighting the left kidney [Liu et al. 2026b, §4.6, ¶1]. The finding is detected; its side is not.

*Displaced or absent organs.* A route or a mask assumes the organ is where the segmenter says. FORA’s authors left thirty findings unrouted, including those whose organ may be displaced or absent, such as ectopic kidney [Er et al. 2026, §4.5, ¶2]. The same problem arises in the chest whenever disease changes the anatomy the segmenter was trained on: a large effusion compresses the lung, a collapsed lobe looks like soft tissue, a resected lobe is absent. The left pleural effusion in the running example lies outside the lung mask by definition; a design with only lung, heart and mediastinum regions has no token that is about the pleural space.

*Organ masks and lesion masks.* MedRegion-CT’s robustness test perturbed both kinds of mask and found that organ-mask distortions affect performance more strongly than lesion-mask distortions [Kyung et al. 2025b, §4.3, ¶2]. The authors’ explanation is that the organ masks guide both the slice tokenizer and the mask-token extractor, while the lesion masks only feed the text measurements [Kyung et al. 2025b, §7, ¶1]: distorting organ masks corrupts the whole visual stream, not only the six region tokens.

### Measured gains from masks

If masks bring organ identity, adding them should help. The published ablations show smaller gains than the designs suggest.

- *AMOS-MM design-space study.* Baseline GREEN 0.366 [Baharoon et al. 2025, t3], with the segmentation mask 0.372 [Baharoon et al. 2025, t3]: +0.006 on a single run with no interval, on a dataset where chest findings exist for 30.3% of cases, abdomen 99.8%, pelvis 86.9% [Baharoon et al. 2025, ¶21 of the extracted text]. Whatever the masks contributed, it was mostly in the abdomen and pelvis.
- *MedRegion-CT.* On a 30% training subset, the full model reaches GREEN 0.4025 [Kyung et al. 2025b, Table 2 (§4)], regions with masks 0.3937 [Kyung et al. 2025b, Table 2 (§4)] and regions alone 0.3930 [Kyung et al. 2025b, Table 2 (§4)]. The mask tokens add 0.0007 GREEN; the lesion-attribute text adds more (§6). The printed GREEN intervals of these rows overlap; on CRG, a second report score computed from the findings extracted from each report (its exact formula is not given in our sources), the intervals of regions alone, regions with masks and regions with attributes separate.
- *Reg2RG.* On RadGenome-ChestCT, with 32 visual tokens for each global or cropped-region input and LLaMA2-7B, its feature ablation gives clinical F1 0.195 for the global features alone, 0.141 for region texture alone, 0.210 for texture and geometry, and 0.239 with all three [Chen et al. 2024g, Table 6 (§4)]. Region texture by itself is worse than the global view; the mask’s geometry and the global context are both needed. Single runs, no intervals.
- *ORCA.* ORCA differs from grid averaging in three ways at once (similarity-based merging, organ guidance and a centroid code), so the following differences are not a mask ablation. ORCA lifts disease AUROC by only +0.001 (COLIPRI) and +0.005 (CT-CLIP) over grid average, but +0.097 on BTB3D [Liang et al. 2026c, unnumbered section 4.4.2 (paragraph heading 3), ¶1], an encoder trained only to reconstruct; the authors’ explanation is that for report-supervised encoders the abnormality signal is redundantly encoded and saturated [Liang et al. 2026c, unnumbered section 4.4.2 (paragraph heading 3), ¶1]. On the mask itself, the paper’s text says only that it only help\[s\]; adding it never meaningfully hurts [Liang et al. 2026c, unnumbered section 4.4.2 (paragraph heading 2), ¶1]; it does not report the size of the mask’s own gain. The largest effect ORCA reports is that of position: the centroid code lifts location R² from about 0.25 to about 0.66 on COLIPRI (§2).
- *OmniCT.* Its organ module raises the 3D average from 62.17 without either module to 65.37 with the organ module alone [Lin et al. 2026a, Table 1 (§4)]. Its region-of-interest (ROI) ablation is harder to read: no organ module 62.17, native ROI 62.24, random ROI 64.22, adaptive ROI 66.15 [Lin et al. 2026a, Table 12 (Appendix 8)]. Random regions recover about half of the gain (2.05 of 3.98 points); the authors write that random pooling brings limited gains mainly due to weak alignment effects arising from repeated visual tokens [Lin et al. 2026a, Appendix 8.2, ¶3], and the organ’s own uncompressed tokens (native ROI) bring nothing. The adaptive-ROI row equals the full model including the second module (spatial consistency enhancement, SCE; 66.15 in Table 1), whereas the no-module row is the baseline without it. Whether the random-ROI row includes SCE is not stated, so the part of the gain due to anatomy rather than to extra tokens cannot be isolated from the paper.

Across the five studies, most gains on aggregate metrics are small: +0.006 GREEN for masks in AMOS-MM, +0.0007 GREEN for mask tokens in MedRegion-CT and +0.001 and +0.005 AUROC for ORCA on report-supervised encoders are of the size of run-to-run variation (P1.3, §4). The larger gains (Reg2RG’s 0.195 to 0.239, OmniCT’s 62.17 to 65.37) come with extra tokens, and only OmniCT ran a random-region control, which recovers about half of its gain. The clearest effects are on location and side, which aggregate report metrics barely measure.

### Masks only during training

ORGANIC-3D uses masks during training and never at test time. Its queries are tied to organs by a training loss on attention (the mask is not applied to the attention itself [Liu et al. 2026b, §3.2 (paragraph heading 3), ¶5]), and organ routing of findings uses text, not masks: no segmentation map is applied during organ routing [Liu et al. 2026b, §3.2 (paragraph heading 2), ¶1]. This removes the segmenter’s test-time failures (missed small lesions, merged classes) at the cost of learning the regions. The evidence that the queries learned them is indirect: the encoder ablation shows that anatomy queries and organ routing lift laterality accuracy to 74.9 on CT-RATE [Liu et al. 2026b, §4.5 (paragraph heading 1), ¶1], against at most 66% for public encoders (§1).

The authors also note what this means for mask-gated models: gated encoders read organs inside a test-time mask, so part of their organ-erasure performance comes from that design [Liu et al. 2026b, §4.2 (paragraph heading 3), ¶1]. Gating can produce organ dependence, but in the paper’s encoder table it mostly does not: on CT-RATE, organ-erasure ΔAUROC is 12.4 for fVLM [Liu et al. 2026b, Table 1 (§3)], 9.3 for ViSD-Boost [Liu et al. 2026b, Table 1 (§3)] and 4.3 for RADAR+ [Liu et al. 2026b, Table 1 (§3)] (Merlin-only version), no higher than ungated encoders such as ItemizedCLIP at 11.8 [Liu et al. 2026b, Table 1 (§3)] and far below ORGANIC-3D’s 28.5 [Liu et al. 2026b, Table 1 (§3)]. The exception is Merlin, where the authors report ORGANIC-3D best on every test except Merlin organ erasure, where the mask-gated RADAR+ scores slightly higher [Liu et al. 2026b, §5, ¶1]. §4 shows why the design matters for the dependence tests.

#### Segmenter choice in practice (research level)

The cited systems use different segmenters with different class lists: TotalSegmentator (104 structures in its first paper, 117 in the version OmniCT uses), SAT for RadGenome-Chest CT’s masks for 197 categories [Zhang et al. 2024a, unnumbered section 1, ¶4], and CADS, another organ segmentation model, for FORA’s 63 routing regions. A region-token model trained with one segmenter’s masks and run with another’s sees systematically different region boundaries, which is a distribution shift of its own. None of the papers reports results under a change of segmenter. A reader can ask for four checks: the segmenter and version, its class list mapped to the report’s anatomy, its failure rate on the findings of interest (as MedRegion-CT did for micro-nodules), and the model’s result when masks are replaced by random regions of the same size (as OmniCT did).

## 4. Measuring dependence on the image

**In short.** To test whether a sentence depends on the image, change the image and see whether the sentence changes. The tests differ in what they change: the whole image (remove it, or swap in another patient’s scan), one finding (compare two patients who differ only in that finding), or one organ (erase it, and erase a different organ as a control). The control matters: a model can react to any edit, simply because edited scans look unusual, and that reaction should not count as reading the organ. A separate question is whether the model’s evidence lies where the finding is; that is measured against how often a random guess would land on the lesion.

### Whole-image tests

The weakest test removes the image or replaces it with another patient’s. If the answer survives, the model was not using the image. Two versions appear in the CT literature.

*Image removal.* Run the same questions with no image or a blank one. ORGANIC-3D’s authors cite a report that removing the image can even improve question answering [Liu et al. 2026b, §1, ¶2] in some settings. A VLM whose blind accuracy is close to its sighted accuracy is answering from the question and the language prior.

*Patient swap.* Score a generated report against another patient’s reference. Image-attributable F1 (IA-F1) is the F1 of a report built from the answers minus the F1 the same report gets on another patient [Liu et al. 2026b, §3.4, ¶2]. The subtracted term is what the report earns from being a typical report of the dataset. On CT-RATE, ORGANIC-3D’s finding-based F1 is 59.6 and its IA-F1 37.6 [Liu et al. 2026b, Table 3 (§4)]; NV-Reason-CT’s are 60.0 and 37.3 [Liu et al. 2026b, Table 3 (§4)]. About 22 F1 points of each are what the report would score on a different patient (our arithmetic). CT-CHAT’s IA-F1 is 13.0 [Liu et al. 2026b, Table 3 (§4)]: most of what its reports match is shared across patients. On Merlin, the gap between the two leading models widens, ORGANIC-3D 37.4 [Liu et al. 2026b, Table 3 (§4)] against NV-Reason-CT 20.2 [Liu et al. 2026b, Table 3 (§4)].

OmniCT ran both versions as stress tests on its own benchmark: questions paired with the wrong CT volume, and images replaced by noise [Lin et al. 2026a, Appendix 8.2, ¶5]. Accuracy drops toward random under both, while remaining high with normal inputs [Lin et al. 2026a, Appendix 8.2, ¶5]; for questions about the lungs, 3D accuracy goes from 67.2% to 29.4% with a mismatched volume and 27.3% with noise [Lin et al. 2026a, Table 14 (Appendix 8)], with 25% the chance level of its 4-way multiple-choice questions (Lin et al. 2026a).

Whole-image tests say whether the model uses the image at all. They do not say which part. A model can depend heavily on the image and still write the coronary calcification sentence from emphysema elsewhere in the scan.

### Matched pairs

A matched pair is two patients who differ in the finding and agree on every other label [Liu et al. 2026b, §3.1 (paragraph heading 2), ¶1]. The matched-pair (MP) AUROC is the AUROC of $p_f$ computed only over such pairs. Co-occurring findings are held fixed by construction: if both patients have emphysema and only one has a nodule, emphysema cannot explain the difference in the nodule score. The cost is that only findings with enough matched pairs can be tested, and the “every other label” is limited to the labels the dataset has (CT-RATE releases 18 labels; the paper does not give its per-dataset count); age, sex and acquisition are not matched.

### Organ erasure with a control

The most direct test edits the organ. For a finding $f$ located in organ $O(f)$, ORGANIC-3D replaces the organ with uniform tissue: they fill the dilated organ with fat (−100 HU) or soft tissue (40 HU) plus noise [Liu et al. 2026b, §3.1 (paragraph heading 3), ¶1] (HU, Hounsfield units, is the CT scale of radiodensity, with water at 0). If the model reads the organ, $p_f$ should drop on scans that had the finding. But any edit changes the scan, so each effect is the change after erasing the target organ minus the change after erasing a control organ [Liu et al. 2026b, §3.1 (paragraph heading 3), ¶2]. For the running example, the target edit for the nodule sentence erases the right lung; the control edit erases the liver.

Two summary numbers are reported. The organ-erasure ΔAUROC (OE ΔAUROC) is the AUROC lost after erasing the target organ minus that lost after erasing a control organ [Liu et al. 2026b, §3.4, ¶2]. For a VLM’s stated yes/no answers (a finding is stated when $p_f \ge 0.5$), the organ-erasure hit rate (OEH) is the same difference for the share of correctly stated findings that the model withdraws [Liu et al. 2026b, §3.4, ¶2]: of the findings the model stated correctly on the original scan, what fraction disappear after target erasure, minus the fraction that disappear after control erasure.

The control and the two metrics catch different failures. Figure 2 makes this concrete with a synthetic population. Each scan’s score for the finding is

$$
s = a\,e + b\,c + g\,x + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, 1),
$$

where $e = 1$ if the finding is present and its organ intact, $c = 1$ if a co-occurring cue elsewhere in the scan is present (in 70% of positives and 10% of negatives), and $x = 1$ if the scan has been edited at all. The weight $a$ is how much the model reads the organ, $b$ how much it uses the cue and $g$ how it reacts to any edit. Target erasure sets $e = 0$ and $x = 1$; control erasure sets only $x = 1$; neither touches the cue. The noise $\varepsilon$ is the same before and after an edit, so the edit shifts each score by a fixed amount: $-a + g$ for target erasure, $g$ for control erasure. The model states the finding when $s \ge 1$.

**Figure 2.** **Organ erasure on a synthetic population.** Left: the score distribution of scans with the finding on the original scan (grey), after control-organ erasure (ochre, dashed) and after target-organ erasure (pink); the dotted line is the threshold ($s = 1$) above which the model states the finding. Right: AUROC lost and share of stated findings withdrawn after each edit, and their differences (green), which are the reported metrics. The presets are three kinds of model. A model that reads the organ ($a = 2.5$) loses 0.461 AUROC and withdraws 83.0% of its stated findings when the organ is erased, and nothing under the control. A model that uses a co-occurring cue ($a = 0.5$, $b = 2.5$) loses 0.062 AUROC and withdraws 9.8%. The same cue model with a reaction to any edit ($g = -1.5$) withdraws 54.7% after target erasure, which looks like dependence, but also 36.8% after control erasure; the difference is 17.9%. Its OE ΔAUROC is unchanged at 0.062, because a uniform shift of every score does not change their ranking. All numbers are our derivation (js/math/faith.js).

Three things follow from the figure. First, without the control, a model that reacts to edits looks like a model that reads organs: the withdrawal after target erasure alone is 54.7% for the cue model with an edit reaction, against 83.0% for the organ reader. Second, AUROC is blind to a uniform reaction to edits, while a thresholded measure such as withdrawal is not; reporting both, each with its control, separates the cases. Third, in practice the ceiling on OE ΔAUROC is the AUROC above chance: if AUROC after erasure does not fall below 0.5 and the control loses nothing, a model with AUROC 0.86 can lose at most 0.36 when the organ is erased (our arithmetic). ORGANIC-3D’s VLM reaches OE 28.1 on CT-RATE with an answer AUROC of 86.3 [Liu et al. 2026b, Table 4 (§4)], about three quarters of that ceiling (28.1 of 36.3) if the erased subset’s AUROC is similar to the full set’s.

### Lesion erasure and laterality

Two narrower edits complement organ erasure. Lesion erasure replaces an annotated lesion with its organ’s normal tissue and compares it with the same edit of a healthy region of the same organ [Liu et al. 2026b, §3.1 (paragraph heading 3), ¶2]. It needs lesion annotations; ORGANIC-3D’s encoders were tested this way on two lesion erasure test sets, ReXGroundingCT and AbdomenAtlas 3.0 [Liu et al. 2026b, §4.3 (paragraph heading 5), ¶1], an edit the model was not trained for [Liu et al. 2026b, §4.3 (paragraph heading 5), ¶1]. It tests dependence on the lesion itself rather than its organ. A lobe-level version sits between the two: the lung lobe erasure hit rate (LL) is the share of single-lobe sentences whose score drops most when that lung lobe is erased [Liu et al. 2026b, §3.4, ¶2]. On CT-RATE it is 74.7 for ORGANIC-3D’s encoder [Liu et al. 2026b, Table 1 (§3)] against 48.9 for ItemizedCLIP [Liu et al. 2026b, Table 1 (§3)], the highest among the public encoders (Liu et al. 2026b). This is the test closest to the running example’s “right lower lobe”. The laterality test (§1) changes only the text, swapping the side named in the sentence; it tests whether the model’s score knows the side, not whether it reads the organ.

### Limits of erasure tests

The authors of ORGANIC-3D state two limits themselves. Models may recognise edits rather than findings [Liu et al. 2026b, §2.3, ¶2], which is what the control subtracts but cannot fully remove if the model reacts more strongly to edits of some organs than others. And erasing a finding’s organ removes evidence without establishing organ health [Liu et al. 2026b, §2.3, ¶2]: an erased lung is not a healthy lung, so the “right” answer after erasure is to withdraw the claim, not to assert normality. That is why the test counts withdrawals among findings the model stated correctly, and why the 10 findings defined by size or shape (e.g. cardiomegaly) are excluded [Liu et al. 2026b, §3.1 (paragraph heading 3), ¶2]: filling the heart with uniform tissue does not change its size.

A model trained with erasure can also learn the particular fill. ORGANIC-3D’s authors tested fills not used in training: when the organ is filled with water or with its own median density, the model still responds far more strongly than models trained without the losses [Liu et al. 2026b, §4.5 (paragraph heading 2), ¶1]. The details are in their supplement, which is not in our sources.

### Occlusion maps

An occlusion sensitivity map slides a small edit across the image and records the score drop at each position. The method goes back to Zeiler and Fergus, who asked whether a classifier truly identifies the location of the object or uses the surrounding context, and answered it by occluding portions of the image with a grey square while monitoring the output [Zeiler and Fergus 2013, §4.2, ¶1]. ORGANIC-3D’s version uses a 24 × 24 mm block of normal tissue moved in 16 mm steps [Liu et al. 2026b, §4.6, ¶1]. The maps show where a model’s score depends on the image, and for public encoders that is often not the lesion: they depend on regions away from the lesion, such as the mediastinum for a right lung nodule (Merlin) or the liver for a pancreas tumour (fVLM) [Liu et al. 2026b, §4.6, ¶1]. For the running example, a Merlin-like model’s nodule score would drop most when the mediastinum is occluded, which is the co-occurring-cue model of Figure 2 in picture form. Occlusion maps are shown for single cases and are not aggregated into a metric; the aggregated local tests are lesion erasure and lobe erasure above.

### Localisation against chance

The complementary question is whether the model’s own evidence points at the lesion. FORA’s classifier is a multiple-instance model, so each token has a contribution to the scan’s score. FORA smooths the positive part of these contributions into an evidence map, splits the smallest region holding half of the evidence mass into connected components, and locates each at its mass-weighted centroid [Er et al. 2026, §4.5, ¶4]; the centroid of the highest-mass component is the “top focus”. FORA reports how often the top focus falls inside an annotated lesion: 69.7% for pulmonary emboli, 72.8% for renal masses, 66.1% for renal cysts and 58.3% for rib fractures, 348, 10, 41 and 188 times chance [Er et al. 2026, §2.3, ¶1], and 27.6% on ReXGroundingCT, 33 times chance [Er et al. 2026, §2.3, ¶1]. Chance is the probability that a uniformly sampled token centre within the route lies inside the annotation [Er et al. 2026, §4.10, ¶1].

**Figure 3.** **Localisation hit rates against their chance level.** Each green point is one of FORA’s evaluation settings, plotted at its top-focus hit rate and the chance level implied by its reported multiple (hit rate divided by the multiple): pulmonary emboli 0.200%, renal masses 7.28%, renal cysts 1.61%, rib fractures 0.310% and ReXGroundingCT 0.836%. Dashed lines mark 1, 10, 100 and 1,000 times chance. The pink marker is a calculator: choose a lesion diameter and a route to see its chance level, and a hit rate to see the multiple it would earn. A 6 mm nodule in a right lung of 2.75 L has a chance level of 0.0041%, so a hit rate of 30% would be about 7,300 times chance. Chance levels are FORA’s (derived from its reported multiples, so they inherit the multiples’ rounding: “10 times” could be 9.5 to 10.5, which puts renal masses between 6.9% and 7.7%); the calculator uses volume ratios and illustrative organ volumes (our derivation).

Figure 3 shows why the multiples cannot be compared across datasets. Renal masses and pulmonary emboli have similar hit rates (72.8% and 69.7%) but multiples of 10 and 348, because a renal mass fills a large part of a kidney while an embolus is a sliver of the pulmonary vasculature. The multiple is set mostly by the chance level, which is set by lesion size relative to the route. FORA’s own size analysis shows the other side: on ReXGroundingCT, hit rates rise from 10.6% for annotations below 0.5 mL to 42.2% for those of at least 50 mL [Er et al. 2026, §2.3, ¶3]. The 6 mm nodule of the running example is in the smallest of these bins.

Against other models, the comparison is mixed: against RADAR, 66.1%, 72.8% and 58.3% versus 4.8%, 36.4% and 0% for cysts, masses and rib fractures [Er et al. 2026, §2.3, ¶2] (although targets unsupported by a model were assigned a score of zero [Er et al. 2026, §2.3, ¶2], which may explain RADAR’s 0% for rib fractures), but on ReXGroundingCT 27.6% versus 27.9% for GLINT-CT [Er et al. 2026, §2.3, ¶2].

Localisation is not dependence. FORA’s authors state that their evidence decomposes the study logit exactly into regional contributions, but these are distinct from causal dependence, which would require interventional tests such as occlusion [Er et al. 2026, §3, ¶6], and accurate classification does not guarantee accurate localisation [Er et al. 2026, §3, ¶6]. A model can attend to the nodule and still answer from the mediastinum, if the nodule token’s contribution is small and the mediastinal tokens’ are many.

#### A test battery for the running example (research level)

For the three sentences of the running example, the tests above combine as follows.

| Test | Nodule (right lower lobe) | Effusion (left) | Coronary calcification |
|----|----|----|----|
| Image removal | should disappear | should disappear | may survive (prior); compare with base rate |
| Patient swap (IA-F1) | counts only if the other patient lacks it | same | likely matches many patients; IA-F1 discounts it |
| Matched pair | pairs differing only in nodule | pairs differing only in effusion | pairs differing only in calcification, same emphysema status |
| Organ erasure (target / control) | right lung / liver | left pleural space (not one of MedRegion-CT’s six regions; poorly separated from lung where it is a class) / liver | heart (excluded if defined by size; calcification is not) / liver |
| Lobe erasure (LL) | right lower lobe should drop most | not applicable | not applicable |
| Laterality swap | “left lower lobe” should score lower | “right pleural effusion” should score lower | not applicable |
| Occlusion map | drop at the nodule | drop over the left base | drop over the coronary arteries, not the lungs |
| Localisation vs chance | needs a nodule annotation; chance ≈ 0.004% in the right lung | needs an effusion annotation | needs coronary annotations |

The effusion row exposes a gap. The pleural space is not one of MedRegion-CT’s six regions; where it is a class (Reg2RG, via SAT) it is poorly separated from the lung (§2); whether ORGANIC-3D’s 16 organ groups include it is not stated in the text we have. Organ erasure for the effusion must therefore either erase the lung and pleura together or rely on a region whose boundary is uncertain. The calcification row is the main target of these tests: it is the sentence most likely to be correct without image dependence, and only the matched-pair, erasure and occlusion tests can show it.

## 5. Training for evidence dependence

**In short.** The usual VLM training loss rewards writing the right words, and the right words can often be written without looking at the scan. One remedy is to train on counterfactuals directly: the correct answer should be clearly more likely on the patient’s own scan than on another patient’s scan or on the same scan with the relevant organ erased, and should not change when an unrelated organ is erased. ORGANIC-3D adds exactly this term, and its VLM’s withdrawal of findings after organ erasure rises from between a third and a half to almost all. A second remedy, used by FORA, trains the report writer to prefer the reference report over versions with a finding removed, added or put on the wrong side.

### Limits of the language-model loss

A VLM is usually trained with cross-entropy on the next token of the reference answer or report. ORGANIC-3D’s VLM is trained this way on the binary answers to whether each finding is present, and on answer-first reports [Liu et al. 2026b, §3.3 (paragraph heading 2), ¶1]. The authors’ reason for adding a second term is the argument of §1: because this loss can be met without reading the scan, an evidence-dependent loss is added [Liu et al. 2026b, §3.3 (paragraph heading 2), ¶1]. Cross-entropy is minimised by the best prediction from everything in the input, and if the language prior and co-occurring cues predict a finding well, the gradient has little reason to push the model towards the organ.

### The dependence loss

With $a_i$ the correct answer for patient $i$, ORGANIC-3D defines $d(V')$ as how much more likely that answer is on the patient’s own scan $V_i$ than on another scan $V'$ [Liu et al. 2026b, §3.3 (paragraph heading 2), ¶1], a difference of log-probabilities as in the Background:

$$
d(V') = \log p(a_i \mid V_i) - \log p(a_i \mid V').
$$

The loss compares the patient’s scan with three others: another patient’s scan $V_j$, the patient’s scan with the finding’s organ erased $V_i^{t}$, and the patient’s scan with a control organ erased $V_i^{c}$:

$$
\mathcal{L}_{\text{dep}} = \sum_{V' \in \{V_j,\, V_i^{t}\}} \max\bigl(0,\, m - d(V')\bigr) + \gamma\,\bigl|d(V_i^{c})\bigr|.
$$

This is the paper’s Eq. 7 [Liu et al. 2026b, §3.3 (paragraph heading 2), ¶2], with m = 1 and γ = 0.5 [Liu et al. 2026b, §4.2 (paragraph heading 1), ¶2]. The first two terms are hinge losses: each is zero once the answer is at least $e^m = 2.7$ times as likely on the patient’s own scan as on the alternative, and grows linearly below that. The third term is zero only when erasing an unrelated organ leaves the answer’s probability unchanged, and it grows in both directions. The paper’s gloss on the control term is that it penalises answering “No” to any edited scan [Liu et al. 2026b, §3.3 (paragraph heading 2), ¶3]: it removes the shortcut of reacting to the edit itself, the $g$ of Figure 2.

**Figure 4.** **The three terms of ORGANIC-3D’s evidence-dependence loss.** Left: the hinge $\max(0, m - d)$ applied to the comparisons with another patient’s scan and with the target-erased scan (pink), and the term $\gamma|d|$ applied to the control-erased scan (ochre, dashed), as functions of the log-probability margin $d$. The dots are the current margins. Right: the three terms and their sum. At the starting values the answer is 1.22 times as likely on the own scan as on another patient’s ($d = 0.2$), 1.11 times as likely as on the target-erased scan ($d = 0.1$), and 1.82 times as likely as on the control-erased scan ($d = 0.6$); the terms are 0.80 + 0.90 + 0.30 = 2.00 at $m = 1$, $\gamma = 0.5$. The hinges vanish once the answer is $e^m$ = 2.72 times as likely on the own scan; the control term vanishes only at $d = 0$. Numbers are our arithmetic on the paper’s Eq. 7 (js/math/faith.js).

Two more terms complete the VLM’s training. An answer-attention loss rewards attention over the 144 anatomy tokens on the target organ’s tokens, and a report margin requires each report to be more likely paired to its own scan than another patient’s [Liu et al. 2026b, §3.3 (paragraph heading 2), ¶3]. The answer-attention loss is the language-model counterpart of the encoder’s anatomy attention loss (§2): it makes the language model look at the right organ’s tokens when answering about a finding of that organ. The source does not give the report margin’s functional form; presumably it is a hinge term like the one above, applied to whole reports.

The training setup is small: LoRA of rank 32, a learning rate of 2 × 10⁻⁴, and half of each batch matched pairs [Liu et al. 2026b, §4.2 (paragraph heading 1), ¶2], on a frozen encoder with only the MLP and the language model’s LoRA adapter trained [Liu et al. 2026b, §3.3 (paragraph heading 1), ¶1] (see LoRA).

### Effect of each loss term

The VLM ablation adds the terms one at a time. Plain fine-tuning gives answer AUROC 82.1 / 81.3 (CT-RATE / Merlin) and OE 9.0 / 9.4; adding the attention loss gives 85.8 / 86.8 and 15.5 / 15.1; adding the dependence loss gives 86.4 / 87.3 and 21.4 / 23.6; and answer-first reports give 86.3 / 87.6 and 28.1 / 22.2 [Liu et al. 2026b, Table 4 (§4)], with OE computed on P(Yes) for the VLM [Liu et al. 2026b, Table 4 (§4)].

| VLM training | Answer AUROC (CT-RATE / Merlin) | Report F1 | Matched-pair (MP) AUROC | Organ-erasure (OE) ΔAUROC |
|----|----|----|----|----|
| plain fine-tuning | 82.1 / 81.3 | 22.6 / 2.1 | 76.1 / 80.5 | 9.0 / 9.4 |
| \+ answer-attention loss | 85.8 / 86.8 | 27.4 / 12.1 | 80.4 / 85.3 | 15.5 / 15.1 |
| \+ dependence loss | 86.4 / 87.3 | 19.8 / 10.9 | 82.1 / 86.5 | 21.4 / 23.6 |
| \+ answer-first reports (final) | 86.3 / 87.6 | 56.8 / 37.7 | 82.8 / 86.0 | 28.1 / 22.2 |

The table shows three things. First, the attention loss raised accuracy, not only dependence; the answer-attention loss raises answer AUROC from 82.1 and 81.3 to 85.8 and 86.8 [Liu et al. 2026b, §4.5 (paragraph heading 3), ¶1]. Second, the dependence loss lowered CT-RATE report F1 from 27.4 to 19.8; it was the answer-first format, in which the report first lists the findings then writes the text, that brought report F1 to 56.8. Third, the final OE on Merlin (22.2) is slightly below the previous row (23.6). The rows are single runs, so differences of a point or two are within what a second seed might show.

The end-to-end effect on the VLM’s stated answers is large. In its VQA evaluation (Table 2), the VLM withdraws 96–99% of correctly stated findings beyond a control organ, against at most 69% for public VLMs [Liu et al. 2026b, §4.4 (paragraph heading 2), ¶1], and the same language model on the same encoder without the losses withdraws only 31–47% [Liu et al. 2026b, §4.4 (paragraph heading 2), ¶1]. The encoder alone does not produce the dependence; the VLM losses do.

### Scope of the result

The 96–99% is measured with the same kind of edit the model was trained on: organ erasure with uniform fills. A model trained to withdraw a claim when an organ is filled with fat will, unsurprisingly, withdraw it when an organ is filled with fat. Three pieces of evidence speak to generalisation beyond the training edit: the unseen-fill test (water and median density, §4; details in a supplement not in our sources), lesion erasure (an edit the encoder was not trained for, §4), and the matched-pair AUROC, which uses no edits at all and rose from 76.1 to 82.8 on CT-RATE. The last is the only one that cannot be met by recognising an edit, with two qualifications: matched pairs are also a training signal (half of each batch are matched pairs [Liu et al. 2026b, §4.2 (paragraph heading 1), ¶2]), so this is not a test the model was untrained for; and most of the rise came with the attention loss (76.1 to 80.4), before the dependence loss (to 82.1). The lesion-erasure evidence is for the encoder and bears only indirectly on the VLM’s 96–99%.

Two details of Eq. 7 are not specified in the text we have. The target-erasure hinge makes sense only for patients who have the finding: for a patient without it, the correct answer “No” should be at least as likely after erasure, so demanding a margin of $m$ would be wrong. The paragraph after the equation says the target term concerns patients with the finding [Liu et al. 2026b, §3.3 (paragraph heading 2), ¶3]; whether the term is masked for negatives is not stated. And which scan serves as $V_j$ (a random other patient, or the matched-pair partner from the half of the batch that consists of matched pairs) is not stated either.

### Counterfactual preference pairs

FORA takes a different route for its report writer. After supervised training, the writer is trained with direct preference optimization (DPO) on pairs in which the reference is contrasted with a version that omitted findings, added a finding, replaced abnormal statements with normal ones, repeated statements, changed side, size or severity, or asserted a finding the reference denied [Er et al. 2026, §4.6, ¶2]. These are counterfactuals of the text, not of the image: the model learns that, for this scan, the version with the right side is preferred to the version with the wrong side. The measured effect is on completeness: before DPO the writer omitted 72.1% of the planned reference findings, after DPO 40.8% [Er et al. 2026, §2.4, ¶5]. Side swaps are among the rejected versions, so the training pressure on laterality is there; FORA does not report a laterality metric for its reports.

Text counterfactuals and image counterfactuals are complementary. Image counterfactuals ask whether the output changes when the evidence changes; text counterfactuals ask whether the model prefers the output that matches the evidence it has. A model can pass the second while the evidence it uses is a co-occurring cue; only the first can catch that.

#### Contrast at decoding time (research level)

A third option changes neither the model nor its data. Visual contrastive decoding (VCD), from general-domain VLMs, contrasts output distributions derived from original and distorted visual inputs [Leng et al. 2023, abstract], where the distorted input is made by applying a Gaussian noise mask [Leng et al. 2023, §3.3.1, ¶2]. At each step the next-token logits under the real image are amplified and those under the distorted image subtracted, so tokens that the model would write anyway, without clear visual evidence, lose probability. This is the dependence margin $d$ of Eq. 7 used at inference instead of in training, with a noised image in place of an erased organ. None of the CT VLMs in our sources reports it; for a CT report, an organ-erased volume would be the natural distorted input, and the contrast could be applied per sentence.

#### Encoder-side losses (research level)

ORGANIC-3D applies the same idea one level down, to the encoder’s image–text score before any language model is involved. Its encoder organ-erasure loss says that after target erasure, the score should move to the base rate of the finding, initialised from its prevalence in the training scans and learned [Liu et al. 2026b, §3.2 (paragraph heading 3), ¶2], and after control erasure stay where it was; it uses a Huber penalty and does not let the gradient flow through the original score. Adding the encoder losses doubles the organ-erasure ΔAUROC, to 28.5 on CT-RATE and 21.3 on Merlin [Liu et al. 2026b, §4.5 (paragraph heading 2), ¶1]. P1.2 (§6) covers the encoder in detail. The VLM results above use this encoder frozen, and the plain fine-tuning row shows that a dependent encoder does not by itself make a dependent VLM.

## 6. Evidence through text

**In short.** Some CT VLMs give the language model part of the evidence as text instead of as visual tokens: lesion sizes measured from a segmentation, a list of findings predicted by a classifier, or sentences retrieved from other patients’ reports. Text is easy for the language model to use, and it can carry exactly what a compressed visual token loses, such as side and size. But a sentence in the prompt is only as tied to this patient’s scan as the process that produced it, and a sentence retrieved from a database of reports can bring the database’s habits with it. The dependence tests of §4 then need a text version: change the text the model received and see whether the report follows the text or the image.

### Three text channels

*Measurements.* MedRegion-CT computes lesion attributes from TotalSegmentator’s lesion masks and integrates explicit descriptions of lesion characteristics into textual prompts [Kyung et al. 2025b, §3.3, ¶1]: the absolute volume in mL and the maximum bounding-box diameter in mm [Kyung et al. 2025b, §3.3, ¶2]. In its ablation, regions with attributes reach GREEN 0.4010 and CRG 0.3846 [Kyung et al. 2025b, Table 2 (§4)] against GREEN 0.3930 and CRG 0.3613 for regions alone [Kyung et al. 2025b, Table 2 (§4)]. On GREEN the +0.008 lies within the printed intervals; on CRG the intervals separate, so the attributes are the one addition in that ablation with a measurable effect. The authors write that attribute prompts substantially enhance clinical consistency [Kyung et al. 2025b, §4.3, ¶2]. For the running example, “6 mm” would come from a measurement if the segmenter found the nodule, which it misses for most of the smallest nodules (§3).

*Concept plans.* FORA’s report writer receives, besides visual tokens, the recognised concepts with their predicted locations, sizes and supporting evidence [Er et al. 2026, §2.4, ¶1]. The plan lists confident findings (calibrated probability at least 0.5), then possible findings above the training Youden cut-off, keeping the 20 most probable [Er et al. 2026, §4.6, ¶1]; the Youden cut-off is the threshold that maximises sensitivity + specificity − 1 on the training data. The classifier that writes the plan is the multiple-instance model of §2 and §4, whose evidence can be checked against chance; the writer turns the plan into prose. Here the dependence question splits in two: does the plan depend on the scan (testable on the classifier), and does the report depend on the plan (testable by editing the plan)? FORA’s preference training (§5) bears on the second only partly: it penalises reports that omit findings of the reference, and omissions of reference findings that were in the plan fell from 72.1% to 40.8%.

*Retrieved sentences.* AdaRAG-CT, the 5-vector model of §1, adds retrieval-augmented generation over about 572K report sentences [Liang et al. 2026a, §4.2, ¶1], stored in per-organ FAISS indices for nearest-neighbour retrieval [Liang et al. 2026a, §4.2, ¶1]. FAISS is a similarity-search library whose GPU design enables nearest-neighbour search 8.5 times faster than prior GPU work [Johnson et al. 2017, abstract]; RAG itself is the general recipe of a pre-trained generator with a dense vector index accessed by a neural retriever [Lewis et al. 2020, abstract].

### Retrieval triggers in AdaRAG-CT

AdaRAG-CT does not retrieve once per report. Following Self-RAG (a method in which a language model emits special tokens to decide when to retrieve), a \[RAG\] token is added and the model generates it to request context [Liang et al. 2026a, §4.3, ¶1]. To teach it when, the authors ran the base model on the training reports and marked the sentences it found hardest: sentences above the 70th percentile of perplexity, at most four per report, become retrieval targets [Liang et al. 2026a, §4.3, ¶1]. Perplexity is the exponential of the average negative log-probability per token; a high value means the base model, given the visual tokens, did not expect that sentence. This threshold is used only to construct training supervision [Liang et al. 2026a, §4.3, ¶1]: at inference, the model emits \[RAG\] on its own, 1.48 times per report on average [Liang et al. 2026a, §5.4, ¶1].

When it does, it generates the next sentence, uses it as the query, injects the retrieved sentences, rolls back and regenerates [Liang et al. 2026a, §4.4, ¶1]. This is the mechanism of FLARE, which uses a prediction of the upcoming sentence as a query to retrieve and regenerate the sentence if it contains low-confidence tokens [Jiang et al. 2023a, abstract]; FLARE triggers on a probability threshold, AdaRAG-CT on a learned token.

### Sources of the retrieved information

Retrieval improves the scores: the 8B model improves from 0.455 to 0.480 and the 70B model from 0.405 to 0.426 [Liang et al. 2026a, §5.2, ¶1] in clinical F1 (Liang et al. 2026a), where clinical F1 is the support-weighted average over 18 labels [Liang et al. 2026a, §5.1 (paragraph heading 2), ¶1] on 2,987 CT-RATE validation volumes (P1.3 explains why support-weighted and macro F1 differ). Part of this gain comes from training rather than from retrieval itself: the same RAG-trained model with retrieval disabled reaches 0.462 (Table 5, below), so retrieval at inference adds 0.018 and the training changes 0.007 (our arithmetic). The authors’ account of the gain: retrieved text acts as a second channel that can carry laterality, severity and co-occurring abnormalities that the embedding does not encode [Liang et al. 2026a, §6, ¶1].

AdaRAG-CT has two retrieval modes, and they differ in where the retrieved text comes from. In the two-stage mode, the 20 most image-similar training samples are retrieved first [Liang et al. 2026a, §4.4 (paragraph heading 1), ¶1] and their sentences re-ranked, so the image picks the neighbours. In the Text2Text mode, the full per-organ database is queried with the model’s partial generation [Liang et al. 2026a, §4.4 (paragraph heading 2), ¶1]: the query is the model’s own draft sentence. In that mode retrieval cannot add image evidence the draft lacked. If the draft says “left pleural effusion” for a right-sided effusion, the retrieved sentences will be about left pleural effusions. What it can add is detail that co-occurs with the draft in other patients’ reports, which is the language prior again, drawn from a database instead of from the weights. The authors report that the two modes give nearly the same clinical F1.

The authors identify two further limits. The database is built from training reports, so the value of retrieval cannot be fully separated from proximity to the training population [Liang et al. 2026a, §6, ¶3], and template sentences can fire the trigger without case-specific evidence and pull the output toward common phrasing [Liang et al. 2026a, §6, ¶3]. Their high-overlap analysis shows the second: high-overlap reports score higher on BLEU-4 and ROUGE-L but lower on clinical F1 (0.475 against 0.482) [Liang et al. 2026a, §6, ¶3].

The context ablation does not clearly favour adaptive triggering: with retrieval disabled the model reaches 0.462; with retrieval at a fixed interval of every 5 sentences, 0.494 [Liang et al. 2026a, Table 5 (§5)], above the adaptive model’s 0.480. Fixed-interval retrieval every 3 sentences gave 0.453. Single runs, no intervals; the differences are a few points of a support-weighted F1.

### Testing a text channel

For each text channel, the counterfactual test of §4 has a text twin. For measurements: change the measured size in the prompt and see whether the report’s size follows the prompt or stays with the image. For concept plans: remove a finding from the plan, or swap the side, and see whether the report follows. For retrieval: inject another patient’s retrieved sentences and see how much of them appears in the report. A report that follows the text whenever text and image disagree is grounded in the text, and is only as faithful as the text’s source. None of the three papers reports such a test. FORA’s DPO pairs are the nearest relative, but they train the writer to prefer the reference report over edited versions, including versions that drop a finding and versions that add a finding from the plan; this teaches reference-following, not plan-following when plan and image disagree.

#### Retrieval and the global-vector bottleneck (research level)

AdaRAG-CT’s diagnosis (§1) and its remedy point in different directions. The diagnosis is that 5 vectors with few effective dimensions cannot carry laterality and severity. The remedy adds text that can, but the text is chosen either by image similarity in the same low-dimensional space (two-stage) or by the model’s own draft (Text2Text). In neither case does new information about this patient’s scan enter. The gain from 0.455 to 0.480 (0.018 of it from retrieval at inference) is real on the benchmark; the authors say they cannot separate how much of it reflects this patient’s findings rather than the typical findings of patients whose embeddings or drafts look similar. Their own attempt at the root cause, fine-tuning the encoder with a PCA regulariser, gave no stable gain [Liang et al. 2026a, §6, ¶1]. A region-token interface (§2) attacks the same bottleneck on the visual side.

## 7. Published results side by side

**In short.** The region-aware CT VLMs report their results on different datasets, with different metrics and with different baselines, so their headline numbers cannot be ranked against each other. What the numbers do support is narrower: within a paper, whether adding regions helped on that paper’s benchmark, and, in the one paper that measures it, whether the language model’s answers depend on the organ they are about.

### The systems

| System | Visual interface to the LLM | LLM | Main benchmark and headline metric | Dependence measured? |
|----|----|----|----|----|
| ORGANIC-3D VLM | 144 anatomy-query tokens in fixed order, frozen encoder | Qwen3.5-4B + LoRA | CT-RATE, Merlin, ReXGroundingCT: answer AUROC 86.3 / 87.6 / 79.5; report F1 56.8 (CT-RATE) | yes: matched-pair (MP) AUROC, organ-erasure hit rate (OEH), image-attributable F1 (IA-F1) |
| FORA | 512 latent tokens + focus tokens + concept plan (text) | Gemma-4-31B + LoRA | own test set and CT-RATE: report macro recall; localisation hit rate | localisation vs chance; no edits |
| MedRegion-CT | slice tokens + 6 region tokens + lesion attributes (text) | LLaMA-3.1-8B + LoRA | RadGenome (structured, 1,551 scans): GREEN 0.4555 | no image edits (mask perturbation only) |
| Reg2RG | global + texture and geometry per region (10 regions) | LLaMA2-7B | RadGenome-ChestCT: clinical F1 0.253 | no |
| OmniCT | global tokens + tokens of the question’s target organ | Qwen2.5 (7B default) | slice and volume VQA benchmarks: 3D average 66.15 | whole-image only: mismatched and noise images |
| AdaRAG-CT | 5 vectors (global + 4 organs) + retrieved sentences (text) | Llama-3.1-8B / 3.3-70B | CT-RATE validation: support-weighted clinical F1 0.480 (8B) | no |
| AMOS-MM study | volume + mask embedded separately | 2B–14B | AMOS-MM validation (400): GREEN 0.372 with masks | no |

ORGANIC-3D’s VLM is level with NV-Reason-CT on CT-RATE (AUROC 86.3 each) [Liu et al. 2026b, §4.4 (paragraph heading 1), ¶1], a model trained on about 550K instructions from 70,111 CT scans [Liu et al. 2026b, §4.4 (paragraph heading 1), ¶1]. MedRegion-CT’s GREEN of 0.4555 [Kyung et al. 2025b, §4.2, ¶1] is on a structured version of RadGenome built by its authors, with all baselines fine-tuned on that structured dataset [Kyung et al. 2025b, §4.2, ¶1]. AdaRAG-CT’s baseline numbers are taken from the original publications [Liang et al. 2026a, §5.1 (paragraph heading 3), ¶1], so its comparison table mixes evaluation pipelines. Reg2RG ran its baselines itself, with LLaMA2-7B as the decoder and 32 visual tokens for all methods [Chen et al. 2024g, §4.2, ¶3]; that is the cleanest within-paper comparison of a region design, and it says nothing about dependence.

### Comparable quantities

*Across papers.* GREEN 0.4555 (MedRegion-CT, structured RadGenome), GREEN 41.9 (ORGANIC-3D, CT-RATE free text) and GREEN 0.372 (AMOS-MM, mostly abdominal) are three different evaluations. The two “clinical F1” values on CT-RATE-derived data, Reg2RG’s 0.253 and AdaRAG-CT’s 0.480, come from a RadBERT labeler (a BERT language model fine-tuned on radiology reports) on the 18 CT-RATE labels in both cases, but on different splits, with different averaging (AdaRAG-CT’s is support-weighted; Reg2RG’s averaging is not stated in the passages we read) and against different references (Reg2RG generates region-level reports). P1.3 shows how much averaging conventions alone move such numbers.

*Similarity metrics and template-trained models.* ORGANIC-3D’s report table shows the problem directly: on CT-RATE, OmniCT and CT-CHAT write the reports most similar to the reference despite F1 of only 38.4 and 17.3, because both are trained on CT-RATE’s templated text [Liu et al. 2026b, §4.4 (paragraph heading 4), ¶1]. CT-CHAT’s GREEN is 46.9, above ORGANIC-3D’s 41.9, with an IA-F1 of 13.0 [Liu et al. 2026b, Table 3 (§4)]. GREEN is a language-model judge of clinically significant errors [Ostmeier et al. 2024, abstract], but it rewards matching the reference’s phrasing, and the AMOS-MM study observed that GREEN does not always correlate with the other metrics [Baharoon et al. 2025, ¶34 of the extracted text].

*Within ORGANIC-3D, dependence against accuracy.* This is the one comparison where the same benchmarks carry both kinds of number. In Table 2, NV-Reason-CT and ORGANIC-3D tie on CT-RATE answer AUROC; their OEH is 67.4 for NV-Reason-CT [Liu et al. 2026b, Table 2 (§3)] and 96.8 for ORGANIC-3D [Liu et al. 2026b, Table 2 (§3)]. At equal accuracy the dependence differs: erasing the organ a finding is about withdraws 67.4 percentage points more of NV-Reason-CT’s correctly stated findings than erasing a control organ, against 96.8 points more for ORGANIC-3D. Among the other public VLMs, CT-CHAT’s OEH on CT-RATE is 11.0 [Liu et al. 2026b, Table 2 (§3)], MedGemma 1.5’s 28.6 [Liu et al. 2026b, Table 2 (§3)], and M3D-LaMed’s on Merlin is −0.7 [Liu et al. 2026b, Table 2 (§3)]: its stated findings are about as likely to be withdrawn after erasing an unrelated organ as after erasing the right one.

#### Caveats on the dependence numbers (research level)

The OEH numbers come from the authors of one of the compared models, with an edit type their model was trained on (§5). Every public model was run with its published preprocessing and its own published prompts [Liu et al. 2026b, §4.2 (paragraph heading 3), ¶1], which is the fair choice, but the erasure fills may be further out of distribution for models never shown them. The control subtraction removes the average reaction to an edit, not a reaction that differs between organs. And for the gated baselines (fVLM, ViSD-Boost, RADAR+), part of the organ-erasure score can come from the test-time mask rather than from learning, although on CT-RATE their encoder OE is no higher than that of ungated encoders (§3). An independent replication with a different edit type, for instance inpainting the organ with a healthy organ from another patient, would test whether the ranking holds.

#### A faithfulness evaluation card (research level)

The tests of §4 and the caveats above suggest what a paper should report before claiming that its reports depend on the image. For each number: the dataset and split, the number of scans and of findings tested, and an interval.

| Item | What to report |
|----|----|
| Image removal | accuracy or report F1 with no image, next to the sighted value |
| Patient swap | IA-F1, or the F1 of each report against another patient’s reference |
| Matched pairs | MP AUROC, the number of pairs per finding, and which labels were matched |
| Organ erasure | target and control results separately, then their difference, for both AUROC and withdrawal; the fill; findings excluded |
| Unseen edits | the same with an edit type not used in training |
| Laterality | side-swap accuracy for findings with a side |
| Localisation | hit rate with its chance level, per lesion type and size |
| Text channels | report dependence on each text input, by editing it with the image fixed |
| Segmenter | name and version, class mapping, failure rate on the findings tested, a random-region control |

ORGANIC-3D reports the patient-swap, matched-pair and organ-erasure rows, laterality for its encoders, and unseen fills in a supplement; FORA reports the localisation row; MedRegion-CT checks its segmenter on micro-nodules and perturbs its masks; OmniCT runs a random-region control and the image-mismatch and noise tests. None reports the text-channel row.

## 8. Summary

**In short.** Organise the visual input by anatomy so that the language model can find the organ a sentence is about, and then test, by editing the image, that the sentence depends on that organ. Organ tokens give identity but dilute small lesions; masks bring the segmenter’s errors with them; accuracy does not reveal dependence; and the one published training method that targets dependence raises it sharply on its own test.

- A scan that reaches the language model as a few global vectors keeps whether a finding is present and tends to lose where it is, which side and how large. CT-CLIP’s average-pooled global embeddings put 90% of their variance in 2 directions (max pooling spreads it more, mostly as noise); public encoders choose the correct side of a finding at most 66% of the time (§1).
- Region tokens come in five designs: grid cells, organ-mask pooling, mask-selected token sets, learned anatomy queries and routed attention (§2). An organ token says *which organ*; averaging over an organ dilutes a small lesion more than a grid cell does (4 × 10⁻⁵ against 4 × 10⁻⁴ for the 6 mm nodule; our derivation). The language model must also be able to tell which token is which organ: fixed order, markers, position codes or recognition from the features. Reg2RG recognises its lung and pleura regions with F1 0.44, which its authors attribute to the segmenter’s masks.
- Test-time masks import the segmenter’s limits: missed small lesions (110 of 160 micro-nodules), merged left and right classes, displaced organs (§3). The measured gains from adding mask tokens (AMOS-MM, MedRegion-CT) are of the size of run-to-run noise; larger gains elsewhere come with extra tokens and, except in OmniCT, without a random-region control.
- Dependence is measured by counterfactuals: image removal, patient swap (IA-F1), matched pairs, organ erasure minus a control (OE ΔAUROC, OEH), lesion erasure, laterality swaps and occlusion maps (§4). The control is essential: a model that reacts to any edit looks like a model that reads organs. AUROC ignores a uniform reaction; thresholded withdrawal does not.
- Localisation against chance (FORA) is a different question. Chance levels differ roughly 35-fold across FORA’s five settings, so multiples of chance cannot be compared across lesion types, and attribution is not dependence (§4).
- Training on counterfactuals works on its own test: ORGANIC-3D’s VLM withdraws 96–99% of correctly stated findings beyond the control, against 31–47% for the same model without its losses and at most 69% for public VLMs; against NV-Reason-CT on CT-RATE the answer AUROC is the same (86.3) while OEH is 96.8 against 67.4 (§5, §7). The edit type is the one it was trained on; the matched-pair AUROC, which uses no edits, also rose.
- Measurements, concept plans and retrieved sentences reach the language model as text (§6). They carry what visual tokens lose, but they are only as grounded as their source, and none of the papers tests whether the report follows the text or the image when the two disagree.

## 9. Open problems

1.  **Edits the model has not seen.** ORGANIC-3D’s dependence is measured with the fills it was trained on. An erasure that leaves a plausible healthy organ (inpainting from another patient, or a generative model conditioned on a healthy label) would separate “reads the organ” from “recognises the edit”. No CT paper in our sources reports it.
2.  **Dependence for findings without an organ.** Size and shape findings (cardiomegaly) are excluded from organ erasure, and pleural, mediastinal or diffuse findings have no single organ mask. A dependence test for them needs a different edit: resizing an organ, or editing a region defined by the finding rather than by anatomy.
3.  **Text-channel counterfactuals.** For models that receive measurements, concept plans or retrieved sentences, the report’s dependence on the text and on the image can be measured separately by editing one while holding the other fixed (§6). None of the papers does this.
4.  **Region identity at scale.** Fixed order has been used with 16 organ groups and markers with 6 regions. Neither has been tested with the 100-plus structures a segmenter provides, where the language model must keep track of which of many tokens is which. P2.2’s positional encodings bear directly on this.
5.  **Small lesions inside region tokens.** Mean-pooled organ tokens dilute a small lesion more than grid cells do. Combining a region token for identity with a small set of high-resolution tokens selected by evidence (FORA’s focus tokens are one example) is untested for dependence.
6.  **Independent replication of dependence metrics.** All OEH and IA-F1 values in this lecture come from one paper whose model was trained for them. A benchmark that publishes edited volumes, control edits and matched pairs for CT-RATE and Merlin would let any group report these numbers.
7.  **Calibrated withdrawal.** After erasure, the correct behaviour is to withdraw a claim, not to assert normality (§4). Whether a VLM’s probability after erasure returns to the finding’s base rate, as ORGANIC-3D’s encoder loss asks of its encoder, has not been measured for VLMs.

## 10. Check yourself

1.  A VLM receives the mean of 13,824 patch tokens. What is a 6 mm nodule’s linear share of that vector, and why is it not the whole story for a learned encoder?
2.  Why does pooling over the right lung’s mask dilute the nodule more than pooling over a 4 × 4 × 4 grid cell? What does the organ token gain in exchange?
3.  Name four ways a language model can know which visual token stands for which organ, and one failure of each.
4.  MedRegion-CT’s ablation gives GREEN 0.3930 for regions alone and 0.3937 with mask tokens. What would you need to know before concluding that the masks help?
5.  Explain why a model that lowers every finding’s score on any edited scan has an OE ΔAUROC of zero but a large withdrawal rate after target erasure. Which part of the OEH definition removes this effect?
6.  A model has answer AUROC 0.86. What is the largest OE ΔAUROC it can reach, and why?
7.  Two models have the same answer AUROC on CT-RATE. One has OEH 67.4, the other 96.8. Describe what happens to correctly stated findings of each when the target organ is erased.
8.  FORA’s renal-mass hit rate is 72.8% at 10× chance, its pulmonary-embolus rate 69.7% at 348×. Which localises better? What sets the multiple?
9.  A 6 mm nodule lies in a right lung of 2.75 L. What is the chance level of a top-focus hit, and what hit rate would be 1,000 times chance?
10. In ORGANIC-3D’s dependence loss with m = 1 and γ = 0.5, the margins are d = 0.2 (other patient), 0.1 (target erased) and 0.6 (control erased). Compute the loss. What does each term ask of the model?
11. AdaRAG-CT’s Text2Text retrieval uses the model’s draft sentence as the query. Why can this retrieval not correct a side error in the draft?
12. Design a test that tells whether FORA’s report follows its concept plan or its visual tokens when the two disagree.
13. FORA’s evidence map puts the top focus on the lesion. Why does that not show that the scan-level answer depends on the lesion, and what test would?

Answers

1.  0.113 mL / 4.096 mL = 0.028 of one token, divided by 13,824: about 2 × 10⁻⁶. A learned encoder need not be linear: it can produce features that respond strongly to a nodule anywhere. What a single vector cannot easily hold is *where*, for every finding and location at once (§1).
2.  The right lung holds about 671 patch tokens (2.75 L / 4.1 mL), a grid cell 64; a mean over more tokens gives the nodule a smaller share (4 × 10⁻⁵ against 4 × 10⁻⁴). The organ token gains identity: its signal means *right lung* (§2).
3.  Fixed order (fails if the order is not encoded, or the organ is absent); markers in the prompt (the model may rely on the name instead of the features, Reg2RG’s concern); position codes (ORCA shows location is lost without them; a code says where, not what); recognition from the features (Reg2RG: lung and pleura recognised with F1 0.44, which its authors attribute to the segmenter).
4.  Whether the difference exceeds run-to-run variation: intervals or several seeds, the test-set size (here a 30% training subset and the internal test set), and ideally a random-region control of the same token count, as OmniCT ran. The printed intervals overlap.
5.  A uniform shift of every score keeps their ranking, so AUROC is unchanged and its change is zero. But scores just above the threshold fall below it, so stated findings are withdrawn after any edit, including the target one. OEH subtracts the withdrawal after control erasure, which contains the same shift (Figure 2: 54.7% − 36.8% = 17.9%).
6.  0.36, in practice: if erasure reduces AUROC at most to 0.5 (no information) and the control loses nothing, the difference cannot exceed 0.86 − 0.5. AUROC could in principle fall below 0.5, or the control could gain, so this is a practical rather than a strict bound.
7.  NV-Reason-CT (67.4): target erasure withdraws 67.4 percentage points more of its correctly stated findings than control erasure does, so at most about a third survive target erasure. ORGANIC-3D (96.8): 96.8 points more, so at most about 3% survive. Equal accuracy does not imply equal dependence.
8.  The hit rates are similar; the multiples differ because renal masses fill much of a kidney (chance about 7%) while emboli are a sliver of the lungs’ vasculature (chance about 0.2%). The multiple is set mainly by the chance level, so it does not rank localisation across lesion types.
9.  0.113 / 2750 ≈ 4.1 × 10⁻⁵, i.e. 0.0041%. A hit rate of 4.1% would be 1,000 times chance.
10. max(0, 1 − 0.2) + max(0, 1 − 0.1) + 0.5 × \|0.6\| = 0.8 + 0.9 + 0.3 = 2.0. The first two terms ask that the answer be at least e ≈ 2.7 times as likely on the own scan as on another patient’s and as on the target-erased scan; the third that erasing an unrelated organ not change the answer’s probability.
11. The retrieved sentences are the database’s nearest neighbours of the draft. A draft saying “left” retrieves sentences about left-sided findings; nothing in the query carries the image’s evidence for the right side.
12. Edit the plan: remove a confidently predicted finding, or swap its side, and keep the visual tokens. If the report drops the finding or follows the swap, it follows the plan. Then the reverse: erase the finding’s organ in the image and keep the original plan.
13. The map decomposes the score into token contributions; the top focus can be on the lesion while the many other tokens together contribute more, and a decomposition is not an intervention (FORA’s authors make this point, §4). Occluding or erasing the highlighted region, with a control region of the same size, and measuring the change in the answer would test dependence.

## References

- Agrawal et al. 2017. Don't Just Assume; Look and Answer: Overcoming Priors for Visual Question Answering. https://arxiv.org/abs/1712.00377
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Chen et al. 2024e. Are We on the Right Way for Evaluating Large Vision-Language Models?. https://arxiv.org/abs/2403.20330
- Chen et al. 2024g. Large Language Model with Region-guided Referring and Grounding for CT Report Generation. https://arxiv.org/abs/2411.15539
- Er et al. 2026. Reliable and grounded reporting of any computed tomography scan with FORA. https://arxiv.org/abs/2611.32823
- Jacovi and Goldberg 2020. Towards Faithfully Interpretable NLP Systems: How should we define and evaluate faithfulness?. https://arxiv.org/abs/2004.03685
- Jiang et al. 2023a. Active Retrieval Augmented Generation. https://arxiv.org/abs/2305.06983
- Johnson et al. 2017. Billion-scale similarity search with GPUs. https://arxiv.org/abs/1702.08734
- Kyung et al. 2025b. Region-Aware Multimodal Large Language Model via SlowFast Tokenization and Pseudo-Mask Guidance for 3D CT Report Generation. https://arxiv.org/abs/2506.23102
- Leng et al. 2023. Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding. https://arxiv.org/abs/2311.16922
- Lewis et al. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. https://arxiv.org/abs/2005.11401
- Li et al. 2023b. Evaluating Object Hallucination in Large Vision-Language Models. https://arxiv.org/abs/2305.10355
- Liang et al. 2026a. Beyond the Embedding Bottleneck: Adaptive Retrieval-Augmented 3D CT Report Generation. https://arxiv.org/abs/2603.15822
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Lin et al. 2026a. OmniCT: Towards a Unified Slice-Volume LVLM for Comprehensive CT Analysis. https://arxiv.org/abs/2602.16110
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- Ostmeier et al. 2024. GREEN: Generative Radiology Report Evaluation and Error Notation. https://arxiv.org/abs/2405.03595
- Rohrbach et al. 2018. Object Hallucination in Image Captioning. https://arxiv.org/abs/1809.02156
- Wasserthal et al. 2022. TotalSegmentator: robust segmentation of 104 anatomical structures in CT images. https://arxiv.org/abs/2208.05868
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Yan et al. 2024. Worse than Random? An Embarrassingly Simple Probing Evaluation of Large Multimodal Models in Medical VQA. https://arxiv.org/abs/2405.20421
- Ye et al. 2026. Volumetric Radiology AI in the Era of Multimodal Large Language Models. https://arxiv.org/abs/2608.20549
- Zeiler and Fergus 2013. Visualizing and Understanding Convolutional Networks. https://arxiv.org/abs/1311.2901
- Zhang et al. 2024a. RadGenome-Chest CT: A Grounded Vision-Language Dataset for Chest CT Analysis. https://arxiv.org/abs/2404.16754
