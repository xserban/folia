# Design of a CT Report Generator

Source: https://xserban.github.io/folia/ct-vlm/posts/p5-1-capstone-data-encoders/ · Version 0.28 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wang et al. 2026b, Section 4.4 Scaling CT vision–language pretraining with Astra-generated reports], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture joins the choices of the series into one design and explains how they limit each other. Its main argument is that a design should be planned with the strictest licence among its parts, until the holders of the rights or a lawyer have confirmed a wider use. The lecture assumes the ideas of Lectures 1.1 to 4.5 and links to the section that examines each of them. It states what licences say and is no legal advice. The tests before a release and the use in a hospital are the subject of Lecture 5.2.*

## Introduction

The earlier lectures examined the parts of a report generator one after the other: the scan and its grid, the vision encoder, the projector, the language model, the training, and the evaluation. For most of them, a comparison on chest CT gives at least a hint of what to prefer. It would be natural to take the preferred option for each part and to call the result a design. Such a list usually fails, because the options depend on each other. The encoder with the best scores may be licensed for research only. An encoder that is permitted may expect another grid, deliver another number of tokens, and thereby change the memory and the kind of findings that can be seen.

We therefore ask which decision has to come first, what each decision leaves open for the next one, and how good the evidence for each default is. The studies behind the defaults are not repeated here. Each of them is stated in a sentence, with a link to the section that examines it.

**Running example.** The constructed hospital of this series has about 3,000 chest CTs with reports, of which 2,200 are used for training, and one graphics processor (GPU) with 48 GB. It wants drafts of reports for its radiologists. In Lecture 3.1 §7 it also planned to sell the system to other hospitals later. In this lecture it works out two designs: one for a study inside the hospital, and one for the product. The constructed scan has 320 slices of 512 × 512 voxels, with a spacing of 0.75 × 0.75 × 1 mm, and contains a nodule of 6 mm.

**Outline.** The background lists the parts of a system and explains what a licence is. §1 names four constraints that are fixed before any model is chosen. §2 contains the main argument, that the product should be planned with the strictest licence among its parts. This is a rule of caution and no legal finding. §3 follows the consequences from the licence to the weights, the grid, the tokens, and the memory. §4 lists fifteen decisions, each with a default, an alternative, and the strength of its evidence. §5 works out the two designs and calculates how much memory they need at least on the GPU of the hospital.

**To remember.** Write down what the finished system will be used for before you compare any models. If the system is to be sold, this sentence can exclude more options than a benchmark, and it costs nothing.

## Background

**In short.** A report generator consists of parts from different makers, and each part arrives with its own conditions. A licence states what others may do with a work. For a trained model, the licences of the training data, the code, and the weights can differ. This is why each of them has to be read.

### The parts of a report generator

A vision encoder turns the scan into visual tokens. A **projector** maps these tokens to the width of the language model and can reduce their number. The language model reads them and writes the report. Around these three stand further parts: the scans and reports used for training, a segmentation program if the scan is cut to an organ, and sometimes a classifier whose findings are handed to the language model.

Few groups make all of these themselves. The training usually leaves large parts unchanged. Such a part is called frozen. A frequent addition is LoRA, a small set of trained weights beside the frozen ones (see Lecture 3.2 §1). The usual system takes the encoder from one group, the language model from a second, and the public scans from a third. It adds a projector and a training of its own. A design is therefore a choice of parts, together with the settings that make them fit.

### Licences

Data, program code, and trained weights are works of someone. A **licence** is the text in which the holder of the rights permits others to use the work, and under which conditions. Four kinds of condition occur in this lecture.

- **Attribution.** The source has to be named.
- **Non-commercial use.** The work may not be used mainly to earn money.
- **Share-alike.** Who changes the work and passes the result on must do so under the same or a similar licence.
- **Restriction of the purpose.** The work may be used for research only, or not for the care of patients.

Licences such as MIT and Apache 2.0 contain none of the last three. They permit commercial use if the notice of the licence is kept.

Conditions can stand in several places. A data set may have a licence and, in addition, terms that have to be accepted before the download. For a model, the model card, a page that describes its training and its intended use, may contain a restriction that the licence file does not. The code of a model and its weights often have different licences.

**To remember.** For each part, look for conditions in four places: the licence file, the terms of access, the model card, and the licences of the data on which the part was trained.

## 1. Constraints

**In short.** Four facts are given before the model is chosen: the intended use, the terms of the available parts, the own data, and the hardware. The use decides which terms matter. The own data decide how much has to be brought along by finished parts. The hardware decides the size of the input and of the language model. A design that begins with the model may have to be repeated when one of the four is noticed later.

The order of the decisions matters because they are unequal in two ways. Some of them cannot be changed later without starting again. If the encoder has to be replaced after a year, the projector and all later training are lost, since they were fitted to its tokens. A learning rate, in contrast, can be changed the next day. Some decisions also remove options for others, whereas the reverse is rare. The sale of a system excludes certain encoders. The choice of an encoder excludes no kind of sale that its terms permit. Decisions that are costly to change and that exclude many others should come first.

By this rule, four constraints stand before the model.

- **Use.** A system can serve a study inside one hospital, be published with its weights, assist radiologists in daily work, or be sold. These uses are treated differently by the licences (§2), and the last two also bring the rules for medical products (see Lecture 5.2 §5).
- **Terms.** Given the use, the terms of data, code, and weights sort the parts into permitted, excluded, and unclear ones.
- **Own data.** The number of own scans with reports, and the right to train on them. The hospital has 2,200 scans for training, 9% of the number in CT-RATE, a large public collection of chest CTs with reports. Its training part has 24,128 studies [Wang et al. 2026b, Section 4.4 Scaling CT vision–language pretraining with Astra-generated reports] [Calculation: Own scans against the scans of CT-RATE: 2,200 ÷ 24,128 = 9%]. The fewer own reports there are, the more a system depends on parts that have already been trained on CT, and thus on their licences.
- **Hardware.** The memory for training and for use. They can differ if a larger GPU is rented for the training. Patient data then leave the building, which has to be permitted as well.

The findings that matter also belong on this page. A system that is meant to find nodules of 6 mm needs finer tokens than one for effusions, and this requirement competes with the memory (§3).

**The four constraints of the hospital.** The use is a study at first and a product later. The own data are 2,200 scans for training, 400 for validation, and 400 for the final test, divided by patient (see Lecture 1.3 §5). The hardware is one GPU with 48 GB. The terms are not known yet, and §2 has to clarify them for both uses.

The plan “first a study, then a product” contains a trap. If the study is built from parts that exclude a sale, our cautious rule (§2) permits none of its weights to be carried over, and only the experience remains. This may be acceptable, but it should be known at the beginning.

**To remember.** Put use, terms, own data, and hardware on one page before the first experiment, and decide there whether a later product must be able to reuse the weights.

## 2. Licences

**In short.** We plan by a cautious rule. A use that the text of one part excludes is treated as excluded for the whole system, until a lawyer or the holder of the rights says otherwise. The best-known public chest CTs with reports may be used for research and not commercially without permission. Most encoders for chest CT were trained on them or carry a restriction of their own. The makers of models draw different conclusions from the same data. Whether trained weights are bound by the licence of the data is a legal question that the texts do not answer.

### The terms of the data

CT-RATE is the largest public source of chest CTs with reports in this series, and it illustrates how terms are spread over a page. The data are released under a Creative Commons licence with the conditions attribution, non-commercial, and share-alike [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset], abbreviated CC BY-NC-SA 4.0. Whoever wants the files must also accept the terms of access. They limit the data to academic, research, and educational purposes [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset] and state that “any commercial exploitation of the dataset without prior permission is strictly forbidden” [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset]. The data may not be passed on [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset]. The terms name an address for commercial inquiries [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset], so that permission can be requested. They also may be changed at any time [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset]. Our copy of the page is of 30 November 2026.

Two words in the licence need care. “Non-commercial” does not describe the user but the purpose. The licence defines it as “not primarily intended for or directed towards commercial advantage or monetary compensation” (Creative Commons, CC BY-NC-SA 4.0 legal code). The second is “derivative works”. The page of CT-RATE asks that they be shared under similar terms [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset]. The licence itself speaks of adapted material and means works whose change needs a permission under copyright. It names a translation as an example. Whether the weights of a network are such a work is not said there. Our copy of the licence is of 4 December 2026.

**To remember.** Read the terms of access as well as the licence. For CT-RATE, the former add rules that the abbreviation CC BY-NC-SA does not show.

### The terms of the weights

Several public models were trained on CT-RATE. If its licence passed to the weights by a clear rule, one would expect their makers to state the same conditions. They do not.

| Part                           | What our copy says                                                                                                                                                                | Date of our copy |
|:-------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------|
| SPECTRE, encoder               | code under MIT, weights under CC BY-NC-SA [SPECTRE repository, ⚖️ License], and models that contain them “NOT cleared for commercial use” [SPECTRE repository, ⚖️ License]        | 30 Nov 2026      |
| COLIPRI, encoder               | licence MIT [COLIPRI model card, Model description], and on the same card “for research purposes only” [COLIPRI model card, Uses]                                                 | 4 Dec 2026       |
| NV-Reason-CT, whole system     | licence OpenMDW-1.1 [NV-Reason-CT model card, License/Terms of Use], made for research and education and not for diagnosis or treatment [NV-Reason-CT model card, Use Case]       | 4 Dec 2026       |
| ORGANIC-3D, encoder and system | code under Apache 2.0, weights with “their own terms”, which are not named, and not for clinical use [ORGANIC3D repository, Citation and licence]                                 | 30 Nov 2026      |
| Hulu-Med 7B, whole system      | Apache 2.0 [ZJU-AI4H/Hulu-Med-7B, 📜 License], although its training contained reports of CT-RATE [Jiang et al. 2025, Table in Competing Interests Statement]                     | 30 Nov 2026      |
| CT-CHAT, whole system          | no statement on the weights in the texts that we hold. It was trained on questions made from CT-RATE [ibrahimhamamci/CT-RATE, Terms and Conditions for Using the CT-RATE Dataset] | 30 Nov 2026      |

All six used CT-RATE in their training. One passes its conditions on in full. One gives a permissive licence, without a restriction that we found. The others stand between them or leave the question open. The authors of SPECTRE say openly that the licences of the data apply to the weights too, and ask commercial users to obtain the necessary permissions [SPECTRE repository, ⚖️ License]. The table shows only that practice differs. It does not show who is right, and a permissive licence on a model does not prove that its maker was entitled to give it.

Weights without CT-RATE are not free of conditions either. The encoder Curia is offered for research use only [Curia model card, You need to agree to share your Hugging Face information to access this model]. The encoder Pillar-0 for chest CT was trained on a private collection of scans and reports [Khlaut et al. 2026a, Table 8]. Its record names a licence called ECL-2.0 [Pillar-0 chest CT model record, ¶15], and the files are opened only [Pillar-0 chest CT model record, ¶11] to users who give their name and organisation. We do not hold the text of this licence, so that its conditions are open here. A survey by a company counts it among the licences that permit commercial use [5C Network report 2026, Axis 4: Deployment Readiness]. This does not replace the reading of the text. The copy of the record is of 8 December 2026.

For language models the situation is simpler. The makers of Qwen3 state that all its open weights have the licence Apache 2.0 [Qwen3 repository, License Agreement] (copy of 4 December 2026). The report on Qwen3-VL, the versions that also read images, says of the whole family [Bai et al. 2025b, Conclusion] that it is released under the same licence (copy of 2 December 2026). This is a sentence in a report. We do not hold the licence file of these weights, and it has to be read before use. Other families have terms of their makers (see Lecture 3.1 §7).

**To remember.** A licence on a model tells you what its maker permits. It does not tell you whether the data permitted it. Trace every set of weights back to the scans behind it.

### Planning with the strictest statement

A finished system contains some of its parts, such as the encoder and the language model. With others, such as the public scans, it was only trained. We plan by one cautious rule for both. If the text of a part excludes a purpose, we treat this purpose as excluded for the whole system, however permissive the other parts are. For a part inside the system, some texts say this themselves, as in the case of SPECTRE. For training data the rule goes further than the texts, because they do not say whether their terms reach the weights. The rule is ours and no legal finding. It can be too strict. It can also overlook something, because the conditions of two parts may contradict each other although neither of them excludes the use.

Others use a related rule within a single data set. The authors of VoxForge, an encoder for MRI and CT, collected only data that permit commercial use and changed works. They read the licence of each data set in the archive and in its own files. For these places, “the most restrictive statement governs” [Anirudh and Thiagarajan 2026, A.3 Pretraining data and stages, ‘Inclusion rule’]. Reading the files removed ten collections of MRI and three of CT whose short description had named a permissive licence [Anirudh and Thiagarajan 2026, A.3 Pretraining data and stages, ‘Inclusion rule’]. A label in a list is thus not enough.

**Figure 1.** Planning with the strictest part. Each line is a part of a report generator, with the statement that we found and the date of our copy. The verdict at the end follows our cautious rule and repeats that of the strictest line. *Try:* change the use of the research design to “product”, then replace one part after the other until no line excludes the use. *Simplified:* the four words for the status summarise longer texts and are no legal opinion. For own scans, the line names what the hospital itself has to settle. The research design uses own scans as well, so that this question is open there too.

Figure 1 applies the rule to a set of parts. Suppose that a hospital wants to sell a system that contains the COLIPRI encoder, a language model under Apache 2.0, and the main task of a segmentation program, which is free for any use [TotalSegmentator repository, Subtasks] (copy of 4 December 2026). Two of the three parts permit the sale. The statement “for research purposes only” on the card of the encoder is sufficient, by our rule, to plan without this encoder until the makers agree.

**The two uses of the hospital.** By the words of the texts, CT-RATE and the encoders trained on it can be used for the study, as far as it is research and not commercial. Whether a study in a hospital that is paid for its work meets this condition is a question for a lawyer. For the product, the hospital follows the cautious rule and removes CT-RATE, SPECTRE, COLIPRI, NV-Reason-CT, and Curia from its list, unless it receives permission. Pillar-0 remains with an open question. VoxForge would fit by its data, but according to a blog of a company, no weights had been released by 20 November 2026 [PYCAD blog on VoxForge, Limits].

Three licences with unusual conditions

- **Terms for health models.** MedGemma and other models of the same family are offered under terms that the user has to accept before the download [MedGemma 1.5 model card, Access MedGemma on Hugging Face]. The terms count a model as derived even if it was trained on the outputs of the original to behave similarly [Health AI Developer Foundations Terms of Use, Section 1.1 Definitions]. The restrictions must be passed on in every agreement with later users [Health AI Developer Foundations Terms of Use, Section 3.1 Distribution and Redistribution]. Google may end the agreement if it considers it likely that an authority would regard it as the manufacturer of a medical device because of this use [Health AI Developer Foundations Terms of Use, Section 4.6 Term, Termination, and Survival]. Our copies are of 3 and 4 December 2026.
- **One program with two licences.** TotalSegmentator, which outlines organs, has a main task under Apache 2.0. Other tasks, among them finer chambers of the heart, need a separate licence, which is free only for non-commercial use [TotalSegmentator repository, Subtasks].
- **Code and weights apart.** For the segmentation model VISTA3D, the code is under Apache 2.0 [VISTA3D model card, Code License] and the weights are under another licence, NCLS v1 [VISTA3D model card, Model Weights License], whose text we do not hold (copy of 4 December 2026).

**To remember.** Name the exact task, version, and file that you use. A licence that holds for a project in general may not hold for this file.

The effect on quality is unknown. We searched the held papers, which are the publications collected for this series, for a comparison of a report generator made only of parts that permit a sale with one made of all public parts. We found none. Wherever this lecture says that we found no test or no study, the same papers were searched.

**To remember.** Make a table with one line for each part: name, version, licence, exact words of any restriction, and date. Plan with the strictest line, and repeat the reading before every release, because terms change.

### Questions for a lawyer

The texts leave questions open that a technical lecture cannot answer. Four of them decide about whole designs.

- Are weights that were trained on non-commercial data bound by the conditions of these data?
- Is the use of drafts in a hospital that is paid for its work “non-commercial”?
- Does a test of a product on CT-RATE count as commercial use of the data?
- What holds if the conditions of two parts contradict each other, for example if one demands the same licence for changed works and another demands that its own restrictions are passed on?

The answers may depend on the country, the contract, and the date. An engineer can contribute what a lawyer needs in order to answer: the table of parts with exact words and dates, a drawing of which data trained which weights, the intended use and the countries, and the question of whether outputs of one model were used to train another. Asking the holder of the rights is often simpler than interpreting the text. For CT-RATE there is an address for it.

The own scans raise questions as well, namely whether reports of patients may be used for training, for a product, and outside the building. We hold no legal text on this and only name the question.

**To remember.** Bring facts and not interpretations to a lawyer: parts, words, dates, origin, and use. Until there is an answer, plan with the strictest reading, because the opposite error can invalidate the whole training.

## 3. Dependencies

**In short.** The licence decides which finished encoders remain. The encoder brings its grid and its intensity range with it, because it was trained on them. The grid and the size of a patch determine the number of visual tokens. The number of tokens determines a large part of the memory. A change at the beginning of this chain can therefore change everything after it, whereas a change at the end can be limited by spending time in place of memory.

### From the licence to the memory

Figure 2 shows the chain for the two uses of the hospital. Each step limits the next one for a different reason.

**Figure 2.** One change at the top changes every line below. The left column follows the study and the right column the product. The language model, the request, and the length of the report are the same in both, so that the differences in the last lines come from the encoder alone. *Simplified:* the memory is calculated for Llama 3.1 with 8 billion weights as a model of typical size, with LoRA of rank 16 on all matrices, one scan at a time, and without the encoder and temporary values (§5). The values are lower limits, so that “below 48 GB” does not yet mean that a real program fits. A test has to show it.

**From the licence to the weights.** An encoder for whole scans is usually taken from others. COLIPRI, for example, was trained on 97,700 scans [Khlaut et al. 2026a, Table 8], about 30 times as many as the hospital has. The use decides which of the finished encoders may be taken (§2).

**From the weights to the grid.** An encoder has learned what a patch looks like at one spacing and in one range of CT values. NV-Reason-CT, whose encoder started from COLIPRI [NV-Reason-CT model card, Model Architecture], reads voxels of 2 mm [NV-Reason-CT model card, Input]. Its patches have 8 voxels along each side. The constructed scan becomes a cube of 192 voxels in this grid, with air added along the body. Whoever feeds another spacing gives the encoder nodules and vessels of an unfamiliar size. How much this costs in the reports has hardly been tested (see Lecture 1.1 §5). It is prudent to keep the grid of the encoder and to change it only together with a further training of the encoder.

**From the grid to the tokens.** The number of tokens is the covered volume divided by the volume of a patch. At 2 mm and with patches of 8 voxels, the constructed scan has 13,824 tokens . Some encoders reduce the number further in their own layers. Pillar-0 cuts 65,536 patches from a chest scan of 256 × 256 × 256 voxels [Agrawal et al. 2025b, Table 7]. It works at three levels of detail. The middle one is a grid of 4 × 4 × 64 tokens [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.2 Training and Implementation Deta…]. The statements on the levels come from groups that use the encoder, and not from its makers. One of them, DCP-PD, passes this middle level on to its own model as 1,024 tokens. The other also states 1,024 tokens with 384 numbers each [Wang et al. 2026d, A.1 Rad-VL-JEPA Architecture and Training, ‘Architecture’].

> **Calculation.** Visual tokens of the constructed scan at 2 mm: 384 mm ÷ 2 mm = 192 voxels along each side; 192 ÷ 8 = 24 patches along each side; 24³ = 13,824

**From the tokens to the memory.** While the report is written, the language model stores values for every token that it has read. This store is called the cache. During training, it keeps the intermediate results of every token. With the same language model and LoRA, 13,824 tokens need about 80 GB in training if everything is kept , and 1,024 tokens about 23 GB. For the first number, there is a remedy at the end of the chain: recomputation, which stores less and calculates more, brings it to 23 GB as well (§5).

> **Calculation.** Research design without recomputation: 14,138 tokens × 32 layers × 139,264 bytes = 63 GB; 16.7 + 63.0 + 0.3 = 80 GB

**To remember.** When a part is replaced, follow the chain to its end and recalculate the grid, the tokens, and the memory. Do not assume that the other settings of the design still fit.

### Consequences in the other direction

The chain also has to be read backwards. A requirement at its end can exclude a part at its beginning.

The size of the smallest finding is such a requirement. In the grid of 2 mm, one token stands for a cube of 16 mm, and the nodule of 6 mm fills 2.8% of it (see Lecture 1.1 §6). For the input of Pillar-0, a table by another group gives voxels of 1.25 mm and a cube of 320 mm [Yu et al. 2026, Table S22], and the authors of DCP-PD use the same voxels [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.1 Dataset and Preprocessing’]. If the scan is brought to this cube by cropping or filling up [Wang et al. 2026a, Section 3.1 Data Pre-processing], as in DCP-PD, and not by resizing, each of the 1,024 tokens stands for a slab of 80 × 80 × 5 mm. This is 7.8 times the volume, and the volume of the nodule is 0.35% of a slab . Since the nodule is 6 mm high and a slab only 5 mm, it is always divided between at least two slabs.

> **Calculation.** Part of the chest behind one token: Research design: 16 mm × 16 mm × 16 mm = 4,096 mm³; Product design: 320 mm ÷ 4 = 80 mm in both directions of the slice, 320 mm ÷ 64 = 5 mm along the body, 80 × 80 × 5 = 32,000 mm³; Ratio: 32,000 ÷ 4,096 = 7.8; Nodule of 6 mm: π ÷ 6 × 6³ = 113 mm³, or 2.8% and 0.35%

The slab changes the other findings of the constructed scan as well. Of the fullest cube of 16 mm, the pleural effusion fills 69% and the pericardial effusion 46%. Of the fullest slab they fill 9% and 34% . The pleural effusion is a layer of at most 12 mm at the back of the chest, and a slab of 80 mm contains mostly other tissue beside it. Its share therefore falls nearly as much as the volume of a token grows. The pericardial effusion also covers the top of the heart, where it lies nearly parallel to the flat slab.

> **Calculation.** Fluid in the fullest token of the constructed scan: Counted in the shapes of Lecture 1.1, in steps of 1 × 1 × 0.5 mm; Cubes of 16 mm: pleural effusion 69%, pericardial effusion 46%; Slabs of 80 × 80 × 5 mm: pleural effusion 9%, pericardial effusion 34%

These shares are no measure of performance. The encoder has seen patches of 10 × 10 × 5 mm before, and between its levels information flows in both directions [Wang et al. 2026a, Appendix 0.A Method Details, ‘0.A.1 Multi Scale Attention’], so that a token can carry details from the finer level. The shares only show how much one token has to carry. We found no test of how well a small nodule or a small effusion is recognised from the 1,024 tokens. The hospital can make it with a small classifier on the tokens, for nodules and effusions of different sizes.

The memory is another one. If the hospital wanted the grid of 1 mm with the same patches, the scan would have 110,592 tokens. The weights and the cache together would need 31 GB in use, before the temporary values, and a training step about 62 GB . This choice does not fit on its GPU. The hospital then has three options: a crop, which shows less of the body, a compression by the projector, or an encoder with larger patches (see Lecture 2.1 §6). Each of them returns to a decision that seemed to be settled. A second GPU helps only if the calculation of one scan is divided between the two (see Lecture 4.5 §6).

> **Calculation.** Grid of 1 mm with the same patches: 384 ÷ 8 = 48 patches along each side, 48³ = 110,592 tokens; Cache: 110,906 tokens × 131,072 bytes = 14.5 GB; Weights and cache in use: 30.6 GB; Intermediate results in training with recomputation: 44.5 GB; Training: 16.7 + 44.5 + 0.3 = 62 GB

A third example is the report itself. If the output begins with a list of findings, the labels for this list have to come from somewhere. For own scans they must be extracted from the reports, by a program or a language model that has its own licence and its own errors.

**To remember.** Test a design from both ends. Start with the licence and move forward to the memory, then start with the smallest finding that must be reported and move back to the encoder.

### Decisions that can wait

Some decisions hardly affect others, and they can be made late. The learning rate, the rank of LoRA, the weights for rare findings, the thresholds, and the wording of the report can be changed without touching the encoder or the grid. The order of the visual tokens and their positions lie between the two groups. They do not change the memory, but a change requires a new training of the language model.

This division says where a mistake is expensive. An error in the licence or the encoder is found late and costs the whole training. An error in a learning rate is found on the validation set after a day.

**To remember.** Spend the time for discussion on the use, the encoder, and the grid. For learning rates and thresholds, an experiment is faster than an argument.

## 4. The table of decisions

**In short.** Fifteen decisions describe a complete system. For eight of them, the evidence comes from one or two groups or points in different directions, and for four we found no comparison on chest reports. Many of the studies are preprints whose authors tested their own method. The best-supported default of the output is a list of findings before the text, for which four groups report a gain. The positions and the CT values belong to the decisions without a comparison. A default is a place to start and not a result.

### Grades

The evidence behind the defaults differs so much that a table without grades would mislead. We use six words. They describe how a default is supported and not how good it is.

- **Several groups.** At least three groups compared the options on chest CT, with the same direction.
- **One or two studies.** A comparison on chest CT exists, but from one or two groups only.
- **Mixed.** Comparisons exist and point in different directions, or they changed other things as well.
- **No comparison.** We found none for reports on chest CT in the held papers. The default is our judgement.
- **Calculated.** The default follows from the number of weights and tokens, and not from an experiment.
- **Terms.** The default follows from texts of licences.

In a comparison that counts for the first two grades, the option was the only thing that changed. Where the authors tested their own method, the lecture named in the last column says so.

**To remember.** Read the grade before the default. Two neighbouring lines can look equally definite and differ completely in what is behind them.

### Fifteen decisions

The decisions follow the order of §3: first the constraints, then the input, the language model, the training, and the checks.

| No. | Decision                 | Default                                                                                                              | Main alternative                 | Evidence                                                                                                                                                                                         | See                                            |
|:----|:-------------------------|:---------------------------------------------------------------------------------------------------------------------|:---------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------|
| 1   | Use and licences         | use first, then plan with the strictest statement                                                                    | performance first                | terms                                                                                                                                                                                            | §2                                             |
| 2   | Grid                     | the grid on which the encoder was trained                                                                            | finer grid                       | no comparison that changed the grid of a report generator alone                                                                                                                                  | Lecture 1.1 §5                                 |
| 3   | CT values                | the range of the encoder, fixed and checked                                                                          | several windows as channels      | no comparison for chest reports. On other tasks, windows were better than the full range                                                                                                         | Lecture 1.1 §3                                 |
| 4   | Crop                     | whole scan if the memory permits, crop to the lungs if tokens are scarce                                             | always crop                      | one or two studies: one, in which a crop to the lungs helped in 9 of 10 settings on CT-RATE, with the same number of tokens                                                                      | Lecture 2.1 §6                                 |
| 5   | Encoder                  | a finished one. A simple classifier on own labels excludes weak ones, and the best few are compared by their reports | own pretraining                  | one or two studies: weak and good encoders differ by about 0.15 in F1, good ones by little                                                                                                       | Lecture 2.1 §5, Lecture 1.3 §7                 |
| 6   | Projector                | no compression if the memory permits                                                                                 | average over blocks, or queries  | mixed: compression lowered the F1 with one good encoder and not clearly with another                                                                                                             | Lecture 2.1 §5                                 |
| 7   | Positions                | three axes                                                                                                           | order of the tokens only         | no comparison that isolates them                                                                                                                                                                 | Lecture 2.2 §2, Lecture 2.2 §5                 |
| 8   | Language model           | compare one with 4 and one with 8 billion weights, both already trained on images                                    | one large model                  | mixed: larger models were better in some studies and worse in others                                                                                                                             | Lecture 3.1 §2, Lecture 3.1 §3, Lecture 3.1 §7 |
| 9   | Adaptation               | frozen model first, then LoRA of rank 16                                                                             | full training                    | mixed: frozen was best with 1,287 cases, mostly of abdomen and pelvis, and we found no fair test on many                                                                                         | Lecture 3.2 §4, Lecture 3.2 §6                 |
| 10  | Reports for training     | those that the use permits, without statements that the scan cannot show, in one fixed form                          | all reports as they were written | one or two studies: in two, rewritten reports raised the F1 on CT-RATE, by 0.04 at most. One changed only their form, the other their content as well. For a list of findings first, see line 11 | Lecture 1.1 §7, Lecture 4.1 §2, Lecture 3.3 §6 |
| 11  | Output                   | findings first, then the text                                                                                        | text alone                       | several groups, with more findings recovered and mostly not fewer false ones                                                                                                                     | Lecture 3.3 §6                                 |
| 12  | Stages and rewards       | few stages, supervised only                                                                                          | additional stage with rewards    | mixed: seven studies on CT volumes report a gain, none against equally long supervised training                                                                                                  | Lecture 4.1 §5, Lecture 4.2 §6                 |
| 13  | Tools and agents         | one pass, or a fixed order of tools                                                                                  | an agent that chooses            | mixed: the best fixed use had the higher F1 in three of four chest studies                                                                                                                       | Lecture 4.3 §2                                 |
| 14  | Evaluation               | precision and recall for each finding, exchanged scans, radiologists                                                 | one score for the whole report   | no comparison. The list follows from known faults of the scores                                                                                                                                  | Lecture 4.4 §7                                 |
| 15  | Hardware of the training | one GPU with recomputation                                                                                           | several GPUs                     | calculated                                                                                                                                                                                       | Lecture 4.5 §3, Lecture 4.5 §6                 |

Four lines need a remark, because the short form hides something.

**Encoder (5).** The advice to exclude weak encoders with a simple classifier rests on studies of finished encoders. It does not say which objective an encoder should be trained with. The one held test of objectives by generated chest reports favoured alignment with reports together with masked modelling. It also changed the start, the scans, and the learning rate (see Lecture 1.2 §6). This is a reason to include such an encoder among the candidates, and not to prefer it unseen.

**Adaptation (9).** The grade is “mixed” although only few comparisons exist. The study in which the frozen model was best had mostly cases of abdomen and pelvis. For chest CT, two studies compared LoRA and full training and found differences of about 0.01 in macro F1. Our default rests on a practical reason: the projector has to be trained first in any case, and the frozen system is the comparison that LoRA has to beat.

**Reports for training (10).** This line contains three choices. Which collections may be used follows from §1 and §2. Which statements leave follows from the scan: a sentence about a region outside the crop, or a comparison with an earlier examination that the model does not see, teaches it to guess (see Lecture 1.1 §7). Only the form has been tested, and in one of the two studies not by itself. In the study Astra, a language model had rewritten the reports in one order, removed the negative statements, and reworded comparisons with earlier scans. The micro F1 rose clearly on CT-RATE and little on three other collections, one of them abdominal (see Lecture 4.1 §2). The authors of DCP-PD trained the same model on original reports and on reports that a language model had divided into sections [Wang et al. 2026a, Section 4.1 Experimental Setup]. The macro F1 rose from 0.427 to 0.440 on CT-RATE and from 0.381 to 0.395 on RAD-ChestCT [Wang et al. 2026a, Table 6], a data set of another hospital. Both groups tested their own method, and the gains are small. If a language model rewrites the reports, its licence and its errors enter the design too.

**Evaluation (14).** The list belongs to the design because it has to exist before the first training. The tests before a release are a separate subject (see Lecture 5.2 §2).

**To remember.** Use the column “Evidence” as a plan for your own experiments. A line with “no comparison” or “mixed” that matters for your findings deserves a test on your own scans, and a line with “calculated” needs a test run with the longest input instead.

#### How the grades were given (research level)

A grade depends on what is counted as a comparison. We counted a study if it gave the values of both options in one table, for reports on chest CT or, for the encoder, for findings in chest CT. Differences between published systems were not counted, because such systems differ in many parts at once.

Five lines were hard to decide. For the projector, a single controlled study tested many settings, and its two good encoders gave different answers. We chose “mixed” although only one group is behind it. For the language model, systems for radiology in which this part was exchanged mostly had a lower F1 with the larger model, whereas published families mostly rise with size. In both groups, more than the size differed. For the reports, we counted the two studies that changed only the text, apart from ORGANIC-3D, whose list of findings stands under line 11. The study Ker-VLJEPA also kept only some of the sentences, but it changed the loss as well (see Lecture 4.1 §2). For the stages, all four studies on CT reports favour several stages, but each also changed the data or the steps, or does not state them. For the agents, the best fixed use had the higher F1 in three studies and the lower one in the fourth, by up to 0.08.

For the list of findings, “several groups” holds for the direction and not for the size. The four groups tested different models with different lists, and each tested its own method.

**To remember.** Two readers can give different grades to the same studies. State the rule by which you count, so that others can disagree with a line and not with the whole table.

### Findings before the text

One default of the output stands out. Four groups let the model decide on the findings before it writes, and all four report a higher F1. Lee and colleagues let the model answer questions and write a list first. The authors of DeCAD tested a list in five models, and those of ULTRA in their own (see Lecture 3.3 §6). The fourth is ORGANIC-3D. In its last step, only the reports used for the training changed. They first list the findings that are present [Liu et al. 2026b, Section 3.3 ORGANIC-3D VLM, ‘Training’], so that the step belongs to line 10 as well. In a test by the authors, with one value for each version, it raised the F1 of the reports from 0.198 to 0.568 on CT-RATE and from 0.109 to 0.377 on the Merlin data [Liu et al. 2026b, Table 4]. The second data set contains abdominal scans.

The size of the last gain should not be transferred. The model without the list had been trained with two additional losses for answers to questions, and one of them had lowered the F1 of its reports from 0.274 [Liu et al. 2026b, Table 4] to 0.198 on CT-RATE. The comparison thus starts from a low value. The paper gives the F1 without precision and recall, so that the number of false findings remains unknown.

This points to the limit of the whole default. In the other three studies, the reports recovered more findings. In the first, the model that answered questions before the list, trained with a higher weight for missed findings (see Lecture 3.3 §6), had a precision of 57% and a recall of 71%, against 58 and 32% [Lee et al. 2026, Table 3] for the direct report. By our estimates in Lecture 3.3 §6, false findings fell in none of the five models of the second study, and stayed about equal in the third. With a list, the models of these two studies decide earlier and more often. The two studies do not show that the single decision becomes more accurate. A list also restricts the training to the findings that have a name in the list, which are 18 in most of these studies. Whatever is not on the list has to be written without this help.

**To remember.** Adopt the list of findings, and set the threshold for each finding on separate scans. Compare its false findings with those of a plain classifier before you count the higher F1 as progress.

## 5. Two designs

**In short.** The same hospital with the same GPU arrives at two different systems, and only the language model is the same. The study can start from parts that were trained on CT-RATE. It reads 13,824 tokens, and its calculated memory in training is below 48 GB only with recomputation. By our cautious rule, the product leaves these parts out. Its candidate encoder delivers 1,024 tokens, so that by calculation the memory is no longer the tightest limit. The limits are now the open licence question, the loss of detail, and the 2,200 own reports. Both designs are proposals of ours and have not been built.

### Assumptions

Both designs use the same language model, so that the comparison shows only what the licence changes. The candidates are the language parts of Qwen3-VL with 4 and with 8 billion weights [Bai et al. 2025b, Introduction]. They have already been trained on images, as line 8 of the table prefers, are offered under Apache 2.0 (§2), and number the positions along three axes [Bai et al. 2025b, Introduction]. As Lecture 3.1 §7 advises, the hospital starts with the smaller model and lets the larger one compete. We calculate with the larger one, because what fits for it also fits for the smaller.

Three things change when the encoder for photographs is replaced by one for CT. First, its projector leaves as well, because it joins 2 × 2 vectors of this encoder into one token [Bai et al. 2025b, Model Architecture]. The hospital trains a new one. Second, Qwen3-VL adds features from three depths of its encoder in the first three layers of the language model [Bai et al. 2025b, Section 2.2 DeepStack]. With one projector behind the last layer of another encoder, this additional entry remains unused (see Lecture 3.1 §4). The makers of Qwen3-VL measured a gain from 74.7 to 76.0 on average [Bai et al. 2025b, Table 9] with it, on the validation sets of benchmarks for general images and documents, with another language model and directly after the pretraining. In the one test on chest CT that we found, such an entry did not raise the F1 (see Lecture 3.1 §4). What our designs lose without it is therefore unknown. Third, the axes were made for time, height, and width [Bai et al. 2025b, Section 2.1 Interleaved MRoPE]. In a scan, the slices take the place of time. The study *Resolution Meets Reduction* used Qwen3-VL in this way [Suprijadi et al. 2026, Section 2.5 Language Models], also with another encoder, for projectors that keep the grid. We infer that the model has to learn in the training that steps along this axis are distances in the body.

The memory is calculated by the formulas of Lecture 2.4 §1, Lecture 3.2 §2, and Lecture 4.5 §3 with the sizes of Llama 3.1 8B, as in the whole series. The larger candidate is built on Qwen3 8B, which has 36 layers [Yang et al. 2025, Table 1] in place of 32. With the same widths, the cache would be an eighth larger, the intermediate results with recomputation 8% larger, and the training of the first design would still need about 23 GB . The further assumptions are the following.

> **Calculation.** The research design with 36 layers: Cache: 1.85 × 36 ÷ 32 = 2.08 GB; Weights and training values: 16.06 + 0.75 = 16.8 GB. Intermediate results with recomputation: 6.1 GB. Scores: 0.3 GB; Together 23.2 GB in training

- The request has 64 tokens and the report 250. One scan is processed at a time.
- Weights are stored in 16 bits, and a trained weight needs 16 bytes with its training values.
- LoRA has rank 16, a measure of its size, on all matrices. The first step, in which only the projector is trained, needs about 1.4 GB less in the research design with recomputation (see Lecture 3.2 §2).
- The attention is calculated in blocks. If the attention weights of a layer were stored instead, the research design would need 35.5 GB in 16 bits and 48 GB in 32 bits, even with recomputation (see Lecture 4.5 §3).
- The encoder is frozen. In training, its output is calculated once and stored, so that it occupies no memory of the GPU.
- The calculated values contain neither the projector nor temporary values. They are a lower limit, and how much a real program needs in addition cannot be derived from them (see Lecture 4.5 §3). A design can be excluded by calculation. That it runs is shown only by a test with the longest input.

**To remember.** Write the assumptions of a memory calculation beside its result. The number of tokens, the trained weights, and the number of scans per step change it more than any detail of the model.

### Research design

**A study inside the hospital.** The question of the study is whether a report generator that was trained further on own scans writes better drafts than a public one. The use is planned as research and not as commercial, which a lawyer has to confirm (§2), and no draft is used in the care of a patient.

- **Reference.** NV-Reason-CT, without any change. Its card permits research and excludes use in diagnosis. This system shows what is possible without own work, and it is tested first.
- **Encoder and grid.** COLIPRI, frozen, with 2 mm and 192 × 192 × 192 voxels, as its program prepares them [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. The constructed scan fills the cube in the plane and is filled up along the body.
- **Projector and language model.** A projector without compression and the language part of Qwen3-VL, with positions along three axes.
- **Data.** First the training part of CT-RATE, then the 2,200 own scans. All reports are brought into one form, and statements that the scan cannot show are removed.
- **Training.** Projector alone, then LoRA in comparison with an equally long training of the projector.
- **Output.** A list of findings, then the text. The threshold of each finding is set on the 400 validation scans.
- **Evaluation.** The list of Lecture 4.4 §7, on the 400 test scans of the hospital, which no part has seen. The composed system is scored before and after the training on own scans, because only this comparison shows what they contribute.

Lecture 3.2 §6 advises to start from a system that has already been trained on CT. NV-Reason-CT is such a system, and training it further is the second path of the study. We calculate the composed system, because its language model has about twice as many weights. We expect that it needs more memory than the other path.

In use, the language model needs about 27 GB for the weights, the cache, and a rest that is probably temporary values. The encoder and the projector, which have to process every new scan first, are not included. The 27 GB are the peak that was measured for 13,824 visual tokens [Liang et al. 2026c, Table 8] with Llama 3.1 8B on a larger GPU, and the 250 tokens of the report add little . In training with LoRA, the calculated values are 23 GB with recomputation . This leaves 25 of the 48 GB for the projector and the temporary values, whose size in training was not measured. With the same 9 GB as in use, the step would take about 32 GB. Without recomputation, 80 GB would be needed. Full training of all 8 billion weights is excluded as long as everything stays on the GPU, because the weights and training values alone need about 128 GB .

> **Calculation.** Memory in use, research design: Weights: 16.06 GB; Cache: 13,824 + 64 + 250 = 14,138 tokens × 131,072 bytes = 1.85 GB; Rest of the measured peak, probably temporary values, with the cache of 13,888 tokens: 27.1 − 16.06 − 1.82 = 9.2 GB; Together 16.06 + 1.85 + 9.2 = 27.1 GB

> **Calculation.** Memory in training, research design: Weights and training values with LoRA of rank 16: 16.7 GB; Intermediate results with recomputation: 14,138 tokens × (32 × 8,192 + 139,264) bytes = 5.7 GB; Scores of the output layer: 0.3 GB; Together 22.7 GB, 47% of 48 GB

> **Calculation.** Full training of 8 billion weights: 8.03 billion × 16 bytes = 128 GB

By this calculation the design can fit, but only with recomputation, one scan at a time, and an encoder that is not trained. A test with the longest input has to confirm it. If the hospital wished to train the encoder as well, its memory would come in addition, and a published encoder needed more than the whole GPU for this (see Lecture 4.5 §3).

**To remember.** In a design with all visual tokens, plan recomputation and a frozen encoder from the beginning. Without them the calculated memory exceeds 48 GB. Whether it stays below 48 GB with them is shown by a test with the longest input.

### Product design

**A product for other hospitals.** The system is sold. All parts whose terms exclude a commercial use leave the design, and with them the data of CT-RATE and the reference system.

- **Encoder and grid.** Pillar-0 for chest CT as the first candidate, on one condition: the text of its licence and the terms of access have to be read by the hospital and its lawyer first. The input is a cube of 256 voxels of 1.25 mm, thus 320 mm along each side, with the preparation that its makers describe. If the licence forbids the sale, this encoder leaves the design, and one of the paths below takes its place.
- **Projector and language model.** A projector without further compression and the same language model as in the study.
- **Data.** The 2,200 own scans with reports, if they may be used for a product, prepared as in the study. Scans of partner hospitals would be the most valuable addition.
- **Training.** Projector alone first. LoRA only if it recovers more findings on the validation scans at a similar number of false ones.
- **Output and evaluation.** As in the study, with labels extracted by a program whose licence permits it. A test in a second hospital is added, because the product is meant for others.
- **Before release.** The tests and conditions of Lecture 5.2.

By calculation, the memory is no longer the tightest limit. In use, weights and cache need about 16 GB , and the total should lie well below the 27 GB of the first design. In training with LoRA, the calculated values are 23 GB even without recomputation . For the 2,200 own scans, the stored output of the encoder shrinks from 53 to 1.7 GB. With the scans of CT-RATE, the research design has to store about 630 GB .

> **Calculation.** Memory in use, product design: Weights: 16.1 GB; Cache: 1,024 + 64 + 250 = 1,338 tokens × 131,072 bytes = 0.18 GB; Without temporary values: 16.2 GB

> **Calculation.** Memory in training, product design: Weights and training values with LoRA of rank 16: 16.7 GB; All intermediate results kept: 1,338 tokens × 32 layers × 139,264 bytes = 6.0 GB; Scores of the output layer: 0.3 GB; Together 23.0 GB without recomputation, 17.5 GB with it

> **Calculation.** Stored output of the encoder for 2,200 scans: Research design: 13,824 tokens × 864 numbers × 2 bytes = 23.9 MB for each scan, 53 GB together; Product design: 1,024 tokens × 384 numbers × 2 bytes = 0.79 MB for each scan, 1.7 GB together; Research design with the 24,128 scans of CT-RATE as well: 26,328 × 23.9 MB = 629 GB

Two other limits replace the memory. The first is detail. A token stands for a slab of 80 × 80 × 5 mm (§3), and the cube of 320 mm is 64 mm narrower than the constructed scan in the plane of the slices. The encoder also has a finer level with 65,536 tokens. We found no report generator that passes this level to its language model as tokens. It would bring the memory back as the limit, with 43 of the 48 GB by calculation, even with recomputation . The second limit is the amount of data. In the study, the projector and LoRA learn from CT-RATE before they see the own scans. In the product, 2,200 reports have to teach a language model that has never received a visual token of a CT. The studies on this amount of data disagree (see Lecture 3.2 §4).

> **Calculation.** Training with the finest tokens of Pillar-0: 32 × 32 × 64 = 65,536 tokens, with text 65,850; With recomputation: 16.7 + 26.4 + 0.3 = 43 GB

**The closest published system.** DCP-PD resembles this design (Wang et al. 2026a). It joins the frozen Pillar-0, a projector that reduces the 1,024 tokens to 256 [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.2 Training and Implementation Deta…], and Llama 3 with 8 billion weights [Wang et al. 2026a, Section 4.1 Experimental Setup] and LoRA. Its version without the findings of a classifier was trained on the reports of CT-RATE. Its authors measured a macro F1 of 0.440 on the validation scans of CT-RATE [Wang et al. 2026a, Table 1], and 0.395 on RAD-ChestCT (§4). A language model can thus write reports from these tokens that name a part of the findings. The result does not transfer to the product. The system was trained with about ten times as many reports, which the product cannot use by our rule. Its projector passes on only a quarter of the tokens, and its LoRA had rank 128 [Wang et al. 2026a, Appendix 0.B Training and Implementation Details, ‘0.B.2 Training and Implementation Deta…] in place of 16. The authors tested their own system and report no values by the size of a finding.

The encoder itself need not be the weaker one. In a test by a third group, a simple classifier on the output of Pillar-0 recognised the 18 findings on the validation scans of CT-RATE with a macro AUROC of 0.849, and one on COLIPRI with 0.841 [Ko et al. 2026, Table S12]. The intervals overlap. COLIPRI had even been trained on scans of CT-RATE, and Pillar-0 had not. The same paper also contains results in the other direction. On RAD-ChestCT, with classifiers for the 16 findings that both data sets share [Ko et al. 2026, S6 Foundation scale, ‘RAD-ChestCT protocol’], trained on scans of this data set and tested on 360 others, COLIPRI reached 0.792 and Pillar-0 0.784 [Ko et al. 2026, Table S15], again with overlapping intervals. When the findings were only named in short texts, without a trained classifier, COLIPRI was clearly ahead on CT-RATE, with 0.772 against 0.708 [Ko et al. 2026, Table S13]. These three tests use labels for whole scans. In a fourth one, classifiers on the output at the place of a nodule separated malignant from benign nodules with an AUROC of 0.820 for COLIPRI and 0.830 for Pillar-0 [Ko et al. 2026, Table S16], once more with overlapping intervals. The place was given, and the paper does not divide this result by the size of the nodules, so that it does not show whether small nodules are found. None of these four tests concerns the writing of reports. They show that an encoder trained without CT-RATE is not necessarily worse, and that such a test costs little.

**To remember.** When a licence removes a part, recalculate where the limit now lies. In our example it moves from the memory to the detail and the number of reports. More memory would help with the detail, if a finer level of the encoder is used, and not with the number of reports.

### If the first candidate fails

The product design depends on one open licence. A second path should therefore exist before work begins. There are three.

**Permission.** The hospital writes to the providers of CT-RATE and to the makers of the encoders. If a permission is granted, the first design could become the basis of the product. The answer may take time, so that the letter should be sent at the start.

**Another encoder.** VoxForge was trained only on data that permit commercial use [Anirudh and Thiagarajan 2026, Section 3.1 Pretraining data]. If its weights are released, their licence has to be read like every other. One cube of 160 voxels at 2 mm gives 8,000 tokens [Anirudh and Thiagarajan 2026, Section 3.2 Model, objective and staged pretraining]. LoRA would need 54 GB with all intermediate results and 20 GB with recomputation, so that recomputation would return to the design . The cube is as wide as that of Pillar-0. By the widths given in Lecture 1.1 §7, it holds both lungs in most scans and cuts off parts of the chest wall. The encoder was trained without reports. On CT, its authors tested whether it recognises COVID-19 and injuries of abdominal organs [Anirudh and Thiagarajan 2026, Section 5.1 VoxForge tops MRI classification and matches the CT specialists]. We found no test on the 18 findings of CT-RATE.

> **Calculation.** The product design with VoxForge: 8,000 + 64 + 250 = 8,314 tokens; All intermediate results kept: 16.7 + 37.1 + 0.3 = 54 GB; With recomputation: 16.7 + 3.3 + 0.3 = 20.3 GB; 160 voxels × 2 mm = 320 mm along each side, against 384 mm in the plane of the constructed scan: (384 − 320) ÷ 2 = 32 mm less on each side

**Own training.** The hospital trains an encoder on its own scans. With 3,000 scans this is not promising for a large network by itself. It can be an addition to a permitted encoder.

A fourth path leaves the language model out of the reading of the scan. A classifier on the permitted encoder gives a list of findings, and prepared sentences turn it into a draft. It needs few labels and little memory, and it is the comparison that every report generator has to beat (see Lecture 3.3 §6).

**To remember.** Prepare a second path for every part whose licence is open, and calculate its tokens and memory in advance. A replacement that is found only after a refusal can change the whole design.

### What the comparison shows

|                                                      | Research design                                           | Product design                                   |
|:-----------------------------------------------------|:----------------------------------------------------------|:-------------------------------------------------|
| Encoder                                              | COLIPRI, trained on CT-RATE and other scans               | Pillar-0, trained on a private collection        |
| Open question on terms                               | is the study “non-commercial”?, rights to the own reports | conditions of ECL-2.0, rights to the own reports |
| Visual tokens                                        | 13,824                                                    | 1,024                                            |
| Memory in use, language model alone                  | 27 GB, measured with Llama 3.1 8B                         | above 16 GB, calculated                          |
| Memory in training with LoRA, calculated lower limit | 23 GB with recomputation                                  | 23 GB without, 18 GB with it                     |
| Reports for training                                 | 24,128 of CT-RATE and 2,200 own                           | 2,200 own                                        |
| Tightest limit                                       | memory                                                    | reports and detail                               |

No line of this table comes from an experiment on reports. Whether the product design writes worse reports than the research design is the question that the hospital can answer best, because it can train both. It should do so with the same language model, the same 400 test scans, and three trainings of each design. The difference is the price of the licence, for the data and the encoder together. Whether the first design still counts as research when it serves a decision about a product is a question for the holders of the rights (§2). If the difference is large, asking for permission is worth more effort. If its interval excludes a loss that matters, the hospital can begin with the permitted parts. A small difference alone does not show this, because 400 scans contain few cases of a rare finding. Once these scans have served for the choice, the final test needs others (see Lecture 1.3 §5).

**To remember.** Measure the price of the strict licence early: train each design on all data that it may use, and compare their findings on the same scans. A clear difference is a reason to negotiate or to collect more reports. If none is seen, look at the interval before you call the licence free of cost.

## 6. Summary

- **Order.** Use, terms, own data, and hardware are fixed before the model. Decisions that are costly to change and that exclude many others come first (§1).
- **Licences.** We plan with the strictest statement among all parts. This is a rule of caution and no legal finding. CT-RATE may not be used commercially without permission. Makers who trained on it state different conditions for their weights, and the texts do not settle whether the terms of data bind the weights (§2).
- **Dependencies.** The licence limits the weights, the encoder brings its grid, the grid and the encoder determine the number of tokens, and the tokens determine a large part of the memory. The smallest finding that must be reported limits the chain from the other end (§3).
- **Defaults.** For eight of the fifteen decisions, the evidence comes from one or two groups or points in different directions, and for four we found no comparison. A list of findings before the text has the broadest support. It recovers more findings, and by our estimates the number of false ones mostly did not fall (§4).
- **Research design.** With COLIPRI, 13,824 tokens, and a language model of 8 billion weights, use needs about 27 GB for the language model alone, as measured with Llama 3.1 8B, and training with LoRA 23 GB with recomputation. The second value is calculated and is a lower limit. Both are below 48 GB, without room for a training of the encoder (§5).
- **Product design.** With Pillar-0 and 1,024 tokens, the calculated value for LoRA is 23 GB even without recomputation. A token then stands for a slab of 80 × 80 × 5 mm. The limits are then the open licence, the detail for small findings, and the 2,200 own reports (§5).

**To remember.** A design is complete when each part has a permitted use, a calculated place in the memory, and a grade for the evidence behind it. A missing entry shows what to clarify next.

## 7. Open questions

We searched the held papers. Other publications may have answered some of these questions.

- **What does a permitted set of parts cost in quality?** We found no comparison of a chest CT report generator made only of parts that allow a sale with one made of all public parts.
- **Do the terms of training data bind the weights?** The texts that we hold do not answer this, and the makers of models act differently. It is a legal question.
- **How do the choices act together?** The studies change one or two parts at a time. We found no test of whether the best encoder of one study remains the best with another language model, a list of findings, and rewards.
- **What happens to an encoder outside its grid?** We found no report generator for chest CT that was trained on several grids with everything else equal.
- **Does a nodule survive in 1,024 tokens?** The tests with Pillar-0 cited in §5 used labels for whole scans, whole reports, or nodules whose place was given. A test by size of the nodule would answer it.

**To remember.** Any group that can train two systems can give a first answer to the first question. Such a result would help every project that is meant to leave research.

## 8. Check yourself

**Explain**

1.  Why should the use of a system be decided before the encoder, although the encoder has more influence on the reports?
2.  A system consists of five parts, four of them under MIT or Apache 2.0. Why is it not a permissive system?
3.  Why does another encoder change the memory of the language model, although the language model stays the same?

**Estimate**

4.  The projector of the research design compresses the 13,824 tokens by a factor of 4. Can LoRA fit on 48 GB without recomputation? Use 139,264 bytes for each token and layer, 32 layers, 314 tokens of text, 16.7 GB for weights and training values, and 0.3 GB for the scores of the output layer.
5.  The hospital receives a GPU with 24 GB in place of 48 GB. Follow the change through the research design. What remains possible?
6.  The smallest finding that must be reported is changed from a nodule of 6 mm to an effusion. Follow the change through the product design.

**Diagnose**

7.  A start-up plans a product with the following parts: SPECTRE as encoder, Qwen3 4B, own scans of two partner hospitals, and TotalSegmentator with its main task for the crop. It argues that the encoder is fine because its code has the licence MIT. Find the conflict.
8.  A group writes: “Our system is free for commercial use, since we release it under Apache 2.0.” It was trained on the reports of CT-RATE. What is missing in this sentence?
9.  A design contains COLIPRI, a grid of 1 mm “because small nodules matter”, a projector without compression, 8 billion weights, and one GPU with 48 GB. Which two decisions contradict each other, and which ways out exist?
10. A paper reports that a list of findings before the text raised the F1 from 0.20 to 0.57. A colleague expects the same gain for your system. What do you ask?

**Decide**

11. A university wants to publish a report generator together with its weights. It has no plan to sell it. Which of the three uses in Figure 1 applies, and which terms matter most?
12. The makers of an encoder answer that a sale is permitted for a yearly fee. Before you pay, which experiment do you run?
13. (Research) You have time for one comparison from the table in §4. Which line do you choose for a hospital whose main concern is small nodules, and what do you keep equal?

Answers

1.  The use excludes parts for good, whatever their quality. An encoder that may not be used in the product contributes nothing to it, and a later replacement costs the projector and all training that was fitted to its tokens (§1).
2.  The fifth part belongs to the system as well. By the cautious rule of §2, the system is planned with the strictest statement, and the permissive parts do not relax it. What holds in law for the whole is a question for a lawyer.
3.  The encoder determines how many tokens the language model has to read. Each token occupies a place in the cache and in the intermediate results (§3).
4.  The scan has 3,456 tokens, with text 3,770. The intermediate results are 139,264 × 3,770 × 32 = 16.8 GB. Together 16.7 + 16.8 + 0.3 = 34 GB. This is below 48 GB and leaves 14 GB for the projector and the temporary values, whose size in training is not known. A test with the longest input has to decide. Recomputation is the safer way and gives about 19 GB (§5).
5.  With 8 billion weights, the calculated 23 GB of a training step nearly fill the 24 GB, before the projector and the temporary values are counted. This will hardly run. The candidate with 4 billion weights remains, with about 8 GB for the weights (see Lecture 3.1 §7) and less than 6 GB for the intermediate results with recomputation, because the model is smaller. It has to be tested as well. For a model of this size and a much shorter input, a peak of about 21 GB was measured (see Lecture 4.5 §3). There are two other ways: weights of 8 billion parameters in 4 bits, with an untested effect on the reports, or a projector that compresses by a factor of 4, with about 19 GB by calculation (answer 4) and a loss of detail. In use, the temporary values have to be measured, since the measured peak of the larger model lay about 9 GB above its weights and cache. With 13,824 visual tokens, Llama 3.1 8B did not run on a GPU with 24 GB [Liang et al. 2026c, Table 8] even in use. The encoder must be frozen and its output stored. The licence and the grid are not affected.
6.  Each token still stands for a slab of 80 × 80 × 5 mm, but an effusion fills more of it. In the constructed scan it is up to 9% for the pleural and up to 34% for the pericardial effusion, against 0.35% at most for the nodule (§3). By this measure the detail is a less severe limit, and the finer level of the encoder is less important. We found no measurement of how well effusions of different sizes are recognised from these tokens, so that this has to be tested, above all for small ones. The licence question and the small number of reports remain. The list of findings and the thresholds have to be made for the new aim (§3, §5).
7.  The code of SPECTRE has the licence MIT, but the weights have CC BY-NC-SA, and models that contain them are not cleared for commercial use. The start-up would use the weights. It needs another encoder or a permission. The other parts do not solve the conflict. The start-up also has to settle with the partner hospitals whether their scans may be used for a product (§2).
8.  The licence of the group concerns its own work. The sentence does not say under which terms the training data were used, and these forbid commercial use without permission. Whether this binds the weights is a question for a lawyer. The user should at least be told about it (§2).
9.  The grid of 1 mm with patches of 8 voxels gives 110,592 tokens, and a training step then needs about 62 GB by calculation. Grid and memory contradict each other. Moreover, COLIPRI would receive another grid than the one planned for it. Ways out are a crop to one region, a compression by the projector, or 2 mm with a separate detector for nodules. A second GPU helps only if one scan is divided between the two (§3).
10. From which value the comparison starts and what else was trained, how precision and recall changed, how many false findings were added, and what a plain classifier on the same encoder reaches. In this case the model without the list had been weakened by an additional loss (§4).
11. Publication with the weights. Share-alike and the ban on passing on the data matter most. The university plans with the strictest statement among the encoder, the data, and the language model. Whether the weights are bound, and which licence the university may give, are questions for a lawyer (§2).
12. Train the design with this encoder and the one with the best permitted encoder on the same own scans, with the same language model, and compare the findings on the same test set. A classifier on both encoders gives a first answer within days. It can exclude a clearly weaker encoder but not choose between two good ones (see Lecture 1.3 §7). Ask the makers first whether this test is permitted (§5).
13. The grid or the projector is a good choice, since both determine what remains of a nodule and neither is settled. Keep the encoder with its further training, the language model, the steps, and the search for the learning rate equal, repeat the training with three seeds, and score nodules by size (§3, §4).

## 9. Limits of the evidence

This lecture joins results that were obtained separately, and three limits follow from it.

- **The designs are untested.** They follow from the defaults, the licences, and a calculation. We found no study that built either of them with these parts and these data. DCP-PD resembles the product design, but it was trained on the reports of CT-RATE (§5). How good the reports of our two designs would be is unknown.
- **The licences are read by non-lawyers and at a date.** We state what our copies say. The terms may have changed since, and other texts, such as contracts or the law of a country, may matter more.
- **The memory is a lower limit.** The calculated values leave out the projector, temporary values in training, and the programs. The one measured value concerns use and was obtained on another GPU.

What each main statement rests on

| Statement                                                                        | Kind                           | Source                                                                    | Limit                                                                                                                                                                                                                                                                                                                |
|:---------------------------------------------------------------------------------|:-------------------------------|:--------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| CT-RATE excludes commercial use without permission                               | text of the providers          | page of the data set, 30 Nov 2026 (ibrahimhamamci/CT-RATE)                | can be changed at any time                                                                                                                                                                                                                                                                                           |
| Six models trained on it state different terms                                   | texts of the makers            | cards and repositories, 30 Nov to 4 Dec 2026                              | for CT-CHAT we hold no statement                                                                                                                                                                                                                                                                                     |
| Licence of Pillar-0                                                              | entry in a record              | record of 8 Dec 2026 (Pillar-0 chest CT model record)                     | text of the licence not held                                                                                                                                                                                                                                                                                         |
| Apache 2.0 for Qwen3-VL                                                          | text of the makers             | technical report, copy of 2 Dec 2026 (Bai et al. 2025b)                   | licence file itself not read                                                                                                                                                                                                                                                                                         |
| No weights of VoxForge                                                           | blog of a company              | 20 Nov 2026 (PYCAD blog on VoxForge)                                      | may be outdated                                                                                                                                                                                                                                                                                                      |
| 1,024 tokens from Pillar-0                                                       | stated by users of the encoder | DCP-PD (Wang et al. 2026a) and Rad-VL-JEPA (Wang et al. 2026d), preprints | the middle one of three levels                                                                                                                                                                                                                                                                                       |
| Pillar-0 reads a cube of 320 mm                                                  | stated by another group        | ULTRA (Yu et al. 2026), preprint                                          | not found in the texts of the makers                                                                                                                                                                                                                                                                                 |
| 27 GB in use                                                                     | measured by the authors        | ORCA (Liang et al. 2026c), preprint                                       | model of 8 billion weights on another GPU                                                                                                                                                                                                                                                                            |
| 23 GB in training                                                                | calculated by us               | structure of Llama 3.1 (Grattafiori et al. 2024)                          | without projector and temporary values                                                                                                                                                                                                                                                                               |
| Pillar-0 and COLIPRI, 0.849 and 0.841 on CT-RATE, 0.784 and 0.792 on RAD-ChestCT | measured by a third group      | JECT (Ko et al. 2026), preprint                                           | labels of whole scans, overlapping intervals                                                                                                                                                                                                                                                                         |
| 0.440 with Pillar-0 and a language model                                         | measured by the authors        | DCP-PD (Wang et al. 2026a), preprint                                      | trained on CT-RATE, 256 tokens after the projector. Macro F1, findings read from the reports by a language model [Wang et al. 2026a, Section 4.1 Experimental Setup], on RAD-ChestCT 16 instead of 18 [Wang et al. 2026a, Appendix 0.D Additional Experimental Results, ‘0.D.1 Additional Results of DCP1 and DCP2’] |
| 0.198 to 0.568 with findings first                                               | measured by the authors        | ORGANIC-3D (Liu et al. 2026b), preprint                                   | low starting value, false findings not given. Mean over the findings [Liu et al. 2026b, Section 3.4 Alignment metrics], on 3,002 volumes of CT-RATE, and 5,109 abdominal scans for the second pair of values [Liu et al. 2026b, Section 4.1 Datasets]. We found no name of the program that reads the findings       |

**To remember.** The statements on licences are exact but can become outdated. The statements on memory last longer and are incomplete. Check the first before a release and measure the second before a purchase.

The grades in §4 count studies and do not weigh them. Two studies of one group, or two preprints with the same data set, are less independent than the number suggests. Nearly all studies behind them used CT-RATE, so that even “several groups” means mostly one hospital.

**To remember.** Treat both designs as worked examples of a method. Repeat the steps with your own parts, terms, and numbers of tokens, and do not copy the result.

## Further reading

- Creative Commons: *Attribution-NonCommercial-ShareAlike 4.0*, legal text. The definitions at its beginning are short and worth reading in full (Creative Commons, CC BY-NC-SA 4.0 legal code).
- Page of the CT-RATE data set with its terms of access (ibrahimhamamci/CT-RATE).
- Anirudh and Thiagarajan (2026): *VoxForge*. Its appendix describes how a group checked the licences of a large collection (Anirudh and Thiagarajan 2026).
- Terms of the Health AI Developer Foundations, an example of terms that follow a model into its derivatives (Health AI Developer Foundations Terms of Use).
- Myronenko et al. (2026): *NV-Reason-CT*, a complete public system whose choices can be compared with the table in §4 (Myronenko et al. 2026).
- Wang et al. (2026): *DCP-PD*, the closest published system to the product design of §5 (Wang et al. 2026a).
- Suprijadi et al. (2026): *Resolution Meets Reduction*, the most extensive comparison of encoders, projectors, and language models in the held papers (Suprijadi et al. 2026).

## References

- 5C Network report 2026. From Slices to Reports: The State of AI in Cross-Sectional Medical Imaging. https://www.5cnetwork.com/research/from-slices-to-reports-2026.pdf
- Agrawal et al. 2025b. Pillar-0: A New Frontier for Radiology Foundation Models. https://arxiv.org/abs/2511.17803
- Anirudh and Thiagarajan 2026. VoxForge: A Unified Foundation Model for Dense 3D Features Across MRI, CT and PET. https://arxiv.org/abs/2611.25309
- Bai et al. 2025b. Qwen3-VL Technical Report. https://arxiv.org/abs/2511.21631
- COLIPRI model card. microsoft/colipri. https://huggingface.co/microsoft/colipri/raw/main/README.md
- Creative Commons, CC BY-NC-SA 4.0 legal code. Attribution-NonCommercial-ShareAlike 4.0 International. https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en
- Curia model card. raidium/curia. https://huggingface.co/raidium/curia/raw/main/README.md
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Health AI Developer Foundations Terms of Use. Health AI Developer Foundations Terms of Use. https://developers.google.com/health-ai-developer-foundations/terms
- ibrahimhamamci/CT-RATE. ibrahimhamamci/CT-RATE. https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/raw/main/README.md
- Jiang et al. 2025. Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding. https://arxiv.org/abs/2510.08668
- Khlaut et al. 2026a. Jolia: Concept-Level Vision-Language Alignment for 3D CT Contrastive Learning. https://arxiv.org/abs/2606.24570
- Ko et al. 2026. JECT: Addressing the Context Shortcut in Joint-Embedding Predictive Learning for Chest CT. https://arxiv.org/abs/2611.31849
- Lee et al. 2026. Closing the Perception-Report Gap in Chest CT Reporting through Autoregressive Finding Decisions. https://arxiv.org/abs/2611.36668
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Liu et al. 2026b. ORGANIC3D: Grounding 3D CT Vision Language Models in Organ Level Image Text Coupling. https://arxiv.org/abs/2611.23529
- MedGemma 1.5 model card. google/medgemma-1.5-4b-it. https://huggingface.co/google/medgemma-1.5-4b-it/raw/main/README.md
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- NV-Reason-CT model card. nvidia/NV-Reason-CT. https://huggingface.co/nvidia/NV-Reason-CT/raw/main/README.md
- ORGANIC3D repository. lzl199704/organic3d. https://github.com/lzl199704/organic3d
- Pillar-0 chest CT model record. huggingface.co/api/models/YalaLab/Pillar0-ChestCT. https://huggingface.co/api/models/YalaLab/Pillar0-ChestCT
- PYCAD blog on VoxForge. VoxForge: Frozen 3D Foundation Model for MRI, CT, PET. https://pycad.co/blog/voxforge-frozen-3d-encoder-mri-ct-pet/
- Qwen3 repository. QwenLM/Qwen3. https://github.com/QwenLM/Qwen3
- SPECTRE repository. cclaess/SPECTRE. https://github.com/cclaess/SPECTRE
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- TotalSegmentator repository. wasserth/TotalSegmentator. https://github.com/wasserth/TotalSegmentator
- VISTA3D model card. MONAI/VISTA3D-HF. https://huggingface.co/MONAI/VISTA3D-HF/raw/main/README.md
- Wang et al. 2026a. Enhancing Fine-Grained Spatial Grounding in 3D CT Report Generation via Discriminative Guidance. https://arxiv.org/abs/2604.10437
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- Yang et al. 2025. Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
- Yu et al. 2026. ULTRA: A Unified Lifted Transformer for 3D CT Vision-Language Pretraining with 2D X-rays. https://arxiv.org/abs/2612.00288
- ZJU-AI4H/Hulu-Med-7B. ZJU-AI4H/Hulu-Med-7B. https://huggingface.co/ZJU-AI4H/Hulu-Med-7B/raw/main/README.md
