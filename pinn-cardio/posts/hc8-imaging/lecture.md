# Cardiovascular imaging: what is recorded and what is inferred

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc8-imaging/ · Version 0.11 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Bennett et al. 2021, Study selection and description of included studies], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains which part of a medical image of the heart was recorded and which part was calculated. It follows a made-up patient with a weak heart whose MRI scan was shortened and completed by a network, and calculates what happens to a small spot that the network has left out. Shorter parts treat MRI of the blood flow, the blood supply of the heart muscle, ultrasound, and computed tomography. In each, methods with physical laws are compared with a classical method and with networks without these laws. It helps to have read Lecture 1, which introduces the levels of evidence and the limits of agreement. Other medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

An image of the heart looks like a photograph, and it is a calculation. The scanner records radio waves, echoes, or shadows of X-rays, and a program turns them into a picture. If the recording is short, much of the picture has to be filled in. More and more often this is done by a network that has learned from other people what hearts look like. This lecture asks what in such an image comes from the patient, and what does not.

**Running example.** A man of 68 years has heart failure. His heart pumps weakly, and his ECG shows that the two sides of the heart are activated one after the other. His doctors consider a special pacemaker that stimulates both sides. An MRI scan is to measure the ejection fraction, the share of the blood in the left ventricle that leaves it with each beat. The complete scan requires one long breath-hold after another, and he cannot manage them. The scanner therefore records only a small part of the data, a network completes the images, and the result is 37%. **The patient is made up,** and nothing in this lecture is advice for the treatment of a real patient.

| Line              | For this patient                                                                                                |
|:------------------|:----------------------------------------------------------------------------------------------------------------|
| **Decision**      | Recommend the pacemaker or not                                                                                  |
| **Measured**      | A small part of the values that a complete MRI recording contains, and the ECG                                  |
| **Assumed**       | That his heart resembles the hearts from which the network learned, and that it moved regularly during the scan |
| **Computed**      | The images, the volumes of the ventricle, and from these the ejection fraction                                  |
| **Compared with** | Complete recordings of other people                                                                             |

The decision depends on the image because studies of this pacemaker select patients by a limit. A review of 2021 lists nine studies, and all nine selected patients by the same two conditions, an ejection fraction of 35% or less [Bennett et al. 2021, Study selection and description of included studies] and an activation of the ventricles that takes at least 120 ms. For the ECG, the same review reports that the newer guidelines ask for more than 130 ms [Bennett et al. 2021, D\<span class="smallcaps"\>ISCUSSION\</span\>] with a certain form of the curve. The treatment is called cardiac resynchronisation therapy (see Lecture 2 §6). Our patient’s 37% lies two points above the limit. Two questions follow. How far can the value from the shortened scan be from the value of a complete one? And could the network have changed something in the image that nobody notices?

One limit has to be stated at once. We found no test of the ejection fraction in patients who cannot hold their breath. The study of 2026 that scanned patients both ways, and that we could read in full, left out those who were not expected to complete the usual scan [Kochav et al. 2026, Limitations], and also those who needed an anaesthetic. The group for whom the shortened scan would matter most was thus not tested there.

One question returns in every section: how far would one get without the learned model, with the same measurements? The simple rival is therefore named each time before the result. For images there are usually two, a classical calculation and a network that does not use the physical law.

**Outline.** §1 separates what is recorded, assumed, and computed in an image, and names four kinds of reference. §2 treats shortened MRI scans of the beating heart and contains the main calculation. §3 turns to MRI that measures the velocity of the blood, §4 to the blood supply of the heart muscle, §5 to ultrasound, and §6 to computed tomography. The levels of evidence are defined in Lecture 1 §4.

**To remember.** For every medical image, ask what the scanner recorded and what was calculated. A number read from the image rests on both, and the image does not show how much on each.

## 1. Recorded, assumed, inferred

**In short.** In most examinations, the scanner does not record the quantity that the doctor finally reads. Physical laws connect the two, and they are used in three ways: as a description of the measurement, as a penalty in the training, or built in exactly. A completed image can be tested against four kinds of reference, and most tests use one that is weaker than it sounds. A better-looking image, a better measurement, and a better decision are three different results.

### What a scanner records

Figure 1 compares five kinds of examination. In MRI the scanner receives radio signals, each of which contains contributions from the whole slice. In ultrasound it receives echoes, and their changes show how fast the blood moves towards the probe or away from it. In computed tomography (CT) it measures how much X-ray light is absorbed along straight lines through the body. The image, the volume of a ventricle, or the blood flow in the muscle are calculated from these values.

**Figure 1.** In all of these examinations, the quantity of interest is at least partly computed. Each block shows what the scanner records, what is computed, and which knowledge connects the two. *Try:* compare the two examinations with velocities, flow MRI and ultrasound. The first records three directions of the velocity, the second only one, although both are used to draw the flow. *Simplified:* only the examinations of this lecture, with one typical use for each.

The content of a completed image therefore has three sources.

- **This patient:** the recorded values.
- **Physics:** the known relation between image and signal, and sometimes a law of the flowing blood.
- **Other people:** whatever a network learned from its training images. A classical program has a counterpart to this, for example the assumption that images are smooth.

The first source is a measurement, the other two are assumptions about the patient. They can be very good assumptions. They are nevertheless not observations of him, and the finished image does not show which part comes from where.

**To remember.** A completed image mixes data of the patient with knowledge about other people. Ask for the share of the recorded values, and who the other people were.

### Three uses of physics

The word “physics-informed” covers different things in imaging. Three uses have to be distinguished, because they guarantee different things.

| Use                                | What it means                                                                                | Example in this lecture                                            | What it does not guarantee                                     |
|:-----------------------------------|:---------------------------------------------------------------------------------------------|:-------------------------------------------------------------------|:---------------------------------------------------------------|
| **Physics of the measurement**     | The image, recorded once more by calculation, must give the values that the scanner received | Data consistency in MRI (§2), projections in CT (§6)               | Anything about the values that were not recorded               |
| **Law of the object as a penalty** | The training punishes images that violate a law, such as the conservation of mass            | Flow MRI (§3), perfusion (§4), ultrasound (§5)                     | That the law is satisfied exactly, or that it is the right law |
| **Law built in exactly**           | The form of the calculation permits only results that satisfy the law                        | Removal of impossible flow (§3), a wall that no blood crosses (§5) | That the result is accurate                                    |

The first use concerns the scanner and holds for every patient. The other two concern the body. They can be wrong for a particular patient, for example if the wall of a vessel moves and the calculation assumes that it is rigid. pn4 §1 in the series on physics-informed networks compares penalties with exact constraints, and pn4 §3 shows for the conservation of mass that a law which holds exactly does not make a velocity field correct.

The description of the measurement can be incomplete too. A review of 2024 names motion during the recording [Review: deep learning for accelerated MRI reconstruction, Image formation and forward model] as a case in which the relation between image and signal is only partly known. For a heart this is the normal case.

**To remember.** Ask which law was used, the law of the scanner or a law of the body, and whether it holds as a wish or exactly. Neither answer tells you whether the image is correct.

### Four kinds of reference

If a network completes images, they have to be compared with something. Papers use four kinds of reference.

| Reference                               | What is compared                                                            | What it can show                              | What stays hidden                                                          |
|:----------------------------------------|:----------------------------------------------------------------------------|:----------------------------------------------|:---------------------------------------------------------------------------|
| **Simulation**                          | A calculated flow or heart, from which the recording was calculated as well | The error for a known truth                   | Everything that the simulation leaves out                                  |
| **Complete recording of the same scan** | Images from all data against images from a part of them                     | The loss due to the missing data              | Effects of a scan that is really faster, and errors that both images share |
| **Judgement of readers**                | Marks for sharpness and disturbances                                        | Whether doctors accept the image              | A plausible structure that is wrong                                        |
| **Separate examination**                | A second scan or another method in the same patient                         | Whether the measured value agrees in practice | Which of the two is right when they differ                                 |

The second reference is the most common one for shortened MRI scans. Somebody is scanned completely, a computer deletes most of the data, and the network has to restore the image. The patient held his breath for the full time, and the heartbeats were the same in both images. In the levels of Lecture 1 §4 this is a technical reference, one level below a separate examination that doctors use for the same purpose.

**To remember.** “Compared with the complete scan” usually means that nobody was scanned faster. Look for studies in which the short and the long examination were both really carried out.

### Better image, better measurement, better decision

A sharp image with little noise is pleasant to look at. It proves less than one would think, because three results are easily confused.

1.  **The image looks better.** This is shown by marks from readers or by measures of similarity, such as the PSNR, which compares two images point by point.
2.  **A measurement becomes more accurate, or stays as accurate in a shorter scan.** This is shown by the ejection fraction or a blood flow in single patients, against a reference that the network did not see.
3.  **The decision becomes better.** This is shown by treatments or outcomes that differ because the new image was used.

The first does not imply the second. In a competition for heart MRI, a better similarity of the images did not guarantee better measured values [Lyu et al. 2024, Section 5.2 Quantitative and Qualitative Comparisons] of the tissue. The review of 2024 adds that such measures do not correlate well with the judgement of radiologists [Review: deep learning for accelerated MRI reconstruction, Benchmarking challenges], since a lesion covers few points of the image. The second does not imply the third either. A more accurate value changes nothing if it lies on the same side of the limit as before.

The studies of this lecture reach the first or the second result. In the material that we hold (December 2026), we found none that tested the third for an image completed by a network.

**To remember.** Sort every claim about a new imaging method into one of three groups: image, measurement, or decision. Evidence for one of them does not count for the next.

## 2. Faster heart MRI

**In short.** A shortened MRI scan records a part of the usual values, and a network supplies the rest. The result is then adjusted to the recorded values. This removes contradictions to the measurement, but it does not bring back what the network left out. In our example with one receiver coil, an erased spot returns with 36% of its height, exactly as strong as in an image without any network. In tests, the ejection fraction agreed well with complete scans on average. For single patients near a limit, for people who cannot hold their breath, and for rare diseases, the tests leave much open.

### How the scan becomes shorter

An MRI scanner does not record an image point by point. Each recorded value belongs to a wave pattern that extends over the whole slice, and it says how strongly this pattern occurs in the image. Coarse patterns describe the large shapes, fine ones the edges and small details. The table of all these values is called k-space, and it is filled line by line. A calculation, the Fourier transform, turns the full table into the image.

Each line takes time. For moving images of the heart, called *cine* images, the lines are collected over several heartbeats while the patient holds his breath. If only every eighth line is recorded, the scan is shorter, but the table has gaps. The *acceleration factor*, here eight, says how many times fewer lines are recorded than for a complete table. The largest study described below does not count the additional lines in the middle of the table [Wang et al. 2025c, Database preparation], and neither do we. In our example, eightfold acceleration therefore means 24 of 128 lines and not 16. The acceleration factor is also not the factor by which the examination becomes shorter. That factor is smaller in the study described below.

The simplest solution is to fill the gaps with zeros. The image then contains blurred edges and false copies of the heart, shifted sideways. The background module M3 §11 explains this.

There are better solutions, and each uses another kind of knowledge.

- **Several coils.** Receiver coils surround the chest, and each sees the body from another place. From their differences, missing lines can be calculated without any network. The method in the largest study described below is called SENSE. According to that study it typically supports only up to about threefold acceleration [Wang et al. 2025c, Compared methods].
- **A simple assumption.** Classical programs for larger gaps assume that a series of images changes in a simple way over time. They need no other persons. One of them, L+S, appears in the last box of this section.
- **A trained network.** It has seen many complete images and learned what the false copies look like and what the heart looks like. It removes the copies and supplies the missing lines. In between, the recorded lines are put back again and again, so that the image keeps fitting the measurement. This step is called data consistency.

We first ask what the step of putting back the recorded lines achieves, because it is often presented as the protection against invented content.

**To remember.** A shortened scan has gaps in its data. Coils can fill small ones. Large ones need an additional assumption, which a trained network takes from other people.

### What the recorded lines cannot correct

Suppose the network has never seen a patient with a certain small structure. It returns a clean image of a heart in which the structure is missing. Then the recorded lines are put back. Does the structure reappear?

A small example can be calculated by hand. An image consists of eight points in a row, and one of them is bright, with the height 1. The table of its wave patterns has eight entries, and for a single bright point all of them have the same size. The scanner records every second entry. The network returns an empty image. If the four recorded entries are put back, the point returns with half of its height, and a second point of the same height appears four places further, where nothing was. The image now agrees with every recorded value. It is nevertheless wrong in two places.

> **Calculation.** One spike and eight points: The spike of height 1 has eight coefficients of size 1, and its height is their sum divided by 8; Recorded: every second one, four of eight; Returned at the right place: 4 ÷ 8 = 0.5; Four points further: +4 ÷ 8 = 0.5, the false copy

The same calculation can be done for a line through our patient’s heart. It has 128 points, with the blood in the middle and the muscle on both sides. In the muscle there is a small bright spot, about 3 points wide, which stands for a small lesion. The scanner records every eighth line and additionally the nine lines in the middle of the table, which carry the coarse shapes. These are 24 of 128 lines.

> **Calculation.** Net acceleration of the example: Every 8th line of 128 gives 16, and the 9 in the middle add 8 new ones: 24 lines; 128 ÷ 24 = 5.3

The network has learned hearts without such spots and returns a perfect image of this heart without the spot. After the recorded lines are put back, 36% of the height of the spot is visible again.

> **Calculation.** How strongly the erased spot returns: Profile of 128 points, 24 of 128 lines recorded, one coil, no noise; The network returns the profile without the spot, height 0.4 above the muscle; After the recorded lines are put back, 0.14 of 0.4 is there: 36%; The spot in the image filled with zeros: 36%

The image filled with zeros, which needs no network, shows the spot with exactly the same strength. This is no coincidence. Putting back the recorded lines adds that part of the spot which the recorded lines contain, and this is the part that the image filled with zeros contains as well.

**Figure 2.** Putting back the recorded lines returns only a part of a structure that the network has erased. Above are the lines of the table, with the recorded ones coloured. Below is the profile through the heart: the truth, the image of the network without the spot, and the image after the recorded lines were put back. *Try:* set the spacing to 2. Even with 68 of 128 lines, only 62% of the spot returns, and a false spot appears at another place. *Simplified:* one line through the heart, one receiver coil, a single replacement of the lines, no noise, and a network that is perfect except for the spot.

The network’s own contribution must be stated with equal weight. In the image filled with zeros, false copies of the heart disturb the whole line, and the largest disturbance is as strong as what is left of the spot. The network removes them. A radiologist could hardly recognise the spot among the disturbances, and might recognise the remaining 36% in the clean image. The danger is that the remainder now looks like a harmless irregularity.

> **Calculation.** Disturbances in the image filled with zeros: Heart without the spot, 24 of 128 lines, zeros elsewhere; Largest deviation from the truth: 0.14; What is visible of the spot: 0.36 × 0.4 = 0.14

The 36% belong to this example and are no property of such networks. They depend above all on the size of the spot. A single bright point returns with 19% of its height, and a spot about 7 points wide with 56%, because the lines in the middle of the table carry the coarse shapes. The box describes the influence of several coils.

> **Calculation.** Spots of other sizes, same scan: A single point: 19% of the height returns; About 3 points wide: 36%; About 7 points wide: 56%

The opposite error is just as possible. A network can add a structure that does not exist. If the addition consists of wave patterns that the data leave open, the comparison with the recorded lines does not notice it at all. In both directions, therefore, a good fit to the recorded data is necessary and does not suffice.

**To remember.** Agreement with the recorded lines proves that the image does not contradict the measurement. Whatever the data of all coils together leave open comes from the network, and there no comparison with the data can find an error.

What changes with several coils, a softer correction, and a real network

**Coils.** Real scanners have many receiver coils, and each sees the missing patterns mixed with recorded ones. We repeated the calculation with four coils. If the lines of each coil are only replaced once, 36% of the spot returns as before. If the image is corrected until it fits all four coils together, clearly more returns. We give no number for this, because in our trials it depended strongly on the assumed number and form of the coils, on the noise, and on the precision at which the program stops. A classical calculation from the coils would show this part as well. An error of the network that contradicts the coils can thus be found.

**Softer correction.** Many networks do not insert the recorded lines exactly, because these contain noise. The network of the largest study weighs them against its own values [Wang et al. 2025c, Section 2.4 Physics-informed data consistency module]. By our reasoning, less of a structure that the network leaves out then returns in a single step.

**The network.** We assumed that it erases the spot completely. A real network may keep a part of it. The example shows what the correction can achieve and not how often such errors occur.

**To remember.** More independent data leave less room for the network. Ask how many coils were used and at which acceleration, and not only whether the image was corrected by the data.

### What comes from other patients

Do such errors occur in practice? A first answer comes from a competition for faster MRI outside the heart, fastMRI, whose public data show knees and brains. The organisers found, as the review of 2024 reports, that many of the best networks invented structures, and that the measures of image quality did not show it [Review: deep learning for accelerated MRI reconstruction, Hallucinations]. Some of these errors made abnormal structures look normal [Review: deep learning for accelerated MRI reconstruction, Hallucinations]. Such invented or altered structures are called hallucinations. For the heart we hold no study that counts them.

The reason lies in the training. A network fills the gaps with what was usual among its training persons. For a patient with a usual heart this is close to the truth. For a patient with an unusual one, the filled part can tend towards a heart that he does not have. The organisers of the competition for heart MRI name the same danger: if the training does not contain a disease, the performance can fall considerably [Lyu et al. 2024, Section 1.2 Challenges of Cardiac MRI Reconstruction]. Their own data came from 300 healthy volunteers [Lyu et al. 2024, Section 3.1 Dataset, ‘3.1.1 Dataset Information’].

For a rare disease one can estimate how many patients a network has seen. The largest study trained with 789 persons. Suppose that a condition occurs in one of 1,000 examined persons. Then 0.8 patients are to be expected among them, and with a probability of 45% there is none at all. A test group of this size has the same problem, and its average will not reveal the gap. The authors write themselves that further tests are needed for rare diseases, children, and patients with implants [Wang et al. 2025c, Discussion and conclusion].

> **Calculation.** Patients with a rare condition in the training: Condition in 1 of 1,000 examined persons, 789 persons in the training; Expected: 789 ÷ 1,000 = 0.8 persons; Chance of none at all: 0.999⁷⁸⁹ = 45%

A classical program has no training patients and therefore no preference for their hearts. If it only combines the coils, its errors are mainly noise and false copies, which usually look like errors. A program that assumes smooth or simple images can also remove a small, faint lesion without a visible trace. An image full of disturbances warns the reader, and a clean image with a missing lesion does not.

**To remember.** For a rare disease, ask how many patients with it were in the test. If the answer is none or unknown, the method has not been tested for them, however many were in the training. A few cases without a fault are weak evidence.

### A large test with shortened recordings

The largest study that we hold is a preprint of 2025 on the network CardioMM (Wang et al. 2025c). fm2 §3 in the series on foundation models explains how it works. Here we ask what its tests mean for patients. The database contains 1,504 persons from 13 centres [Wang et al. 2025c, MMCMR-427K is a comprehensive CMR k-space database], healthy ones and patients with 17 groups of heart disease.

All fast scans were made afterwards from complete recordings [Wang et al. 2025c, Database preparation], so nobody was scanned faster. For our patient, the ejection fraction matters. It was compared at eightfold acceleration in 355 healthy persons and patients [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support]. The mean difference between the network’s images and the complete recording was 0.6 points, with limits of agreement from −6.5 to +7.6 points [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support].

The study also asked whether this value recognises heart failure. With the network’s images at eightfold acceleration, the ejection fraction separated 79 patients with heart failure from 70 healthy persons [Wang et al. 2025c, Supplementary Table 8 \| Diagnostic performance (AUCs) of three cardiac phenotypes derived…] about as well as with the complete recordings. The area under the curve was 0.957, against 0.977 [Wang et al. 2025c, Supplementary Table 8 \| Diagnostic performance (AUCs) of three cardiac phenotypes derived…], where 1 is a perfect separation and 0.5 is chance. The difference was not significant. A program that always shows an average heart would fail this test, because it gives both groups the same value. The test separates two groups, however, and does not decide at a limit of 35%.

How good are the rivals? With the classical method SENSE, the limits for the ejection fraction were −10 and +42 points [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support]. This comparison is very uneven, because SENSE was used far beyond the threefold acceleration for which it is suited. A classical program made for large gaps was not among the methods. The fairer rival is PromptMR, another network with the same training. Its limits were −7.7 and +9.3 points [Wang et al. 2025c, Supplementary Table 6 \| PCCs (r) of 10 representative cardiac imaging phenotypes derived…], a little wider than those of CardioMM.

All networks of the study contain the correction by the recorded data [Wang et al. 2025c, Compared methods]. How well a network without this physics of the measurement would have done, the study does not report.

Three further limits matter for a patient. Recordings with obvious motion were excluded [Wang et al. 2025c, Database preparation] at the hospitals of the authors. The paper does not say whether the 355 persons were all separate from the training. Five radiologists gave the images between good and excellent marks [Wang et al. 2025c, Reader study for qualitative assessment], but they judged the quality of the images and not whether a lesion was missing.

What does this mean for the 37% of our patient? The study excluded recordings with obvious motion and gives no limits of agreement for weak hearts alone, so its numbers can only be tried out. If they applied, the complete scan would lie between about 29 and 43% in 95 of 100 such patients, or between 31 and 45%, since the paper does not say which value was subtracted from which.

> **Calculation.** Range for the complete scan of the patient: Difference between the two values: −6.46 to +7.62 points in 95% of the persons; 37 − 7.62 = 29%, 37 + 6.46 = 43%; With the opposite order of subtraction: 37 − 6.46 = 31%, 37 + 7.62 = 45%

Under these assumptions, the complete scan would give 35% or less, on the other side of the limit, in about a quarter to one half of the cases. The published average difference gives 24 or 35%, again depending on the order of subtraction. The upper end rests on our example of a network that adds 2 points on average in weak hearts, because it makes them look more usual. The paper does not report the differences for weak hearts alone. Lecture 1 §5 derives the standard deviation of 3.6 points used here. Since a second complete scan would differ from the first as well (§10), his doctors would consider the other findings, or measure the ejection fraction with a second method.

> **Calculation.** Chance that the complete scan gives 35% or less: Differences follow a bell curve with mean 0.58 and standard deviation 3.6 points; At least 2 points lower: 35%, or 24% with the opposite order of subtraction; If the network adds 2 points on average in weak hearts: 50%; Assumed: the spread of the whole group also in weak hearts, and every complete value near 37% equally likely

**To remember.** A shortened scan can be good enough for a patient far from a limit and not for one close to it. Compare the distance to the limit with the limits of agreement, and ask whether they were also measured in patients with weak hearts. A program that always shows an average heart can agree well in a mostly healthy group. It fails as soon as it has to separate patients with heart failure from healthy persons, so look for such a test too.

The size of scars, and the test at other hospitals

The size of a scar after a heart attack, as a share of the muscle, was compared in 26 patients [Wang et al. 2025c, Clinical applicability of quantitative myocardial biomarkers for diagnostic support]. Even at 24-fold acceleration the mean difference was −0.8 points, with limits from −4.1 to +2.5 [Wang et al. 2025c, Clinical applicability of quantitative myocardial biomarkers for diagnostic support]. Lecture 3 §3 treats scars.

The network was trained with 789 persons of the internal centres [Wang et al. 2025c, Database preparation] and also tested with 321 persons from four other centres [Wang et al. 2025c, Generalization capability across external centers]. By the similarity of the images it was better there than the four methods with which it was compared. At the European centre it was ahead of PromptMR by 0.57 decibels of PSNR [Wang et al. 2025c, Generalization capability across external centers], a small step, and a small network was even worse than the classical method [Wang et al. 2025c, Generalization capability across external centers].

The small network had been trained with the same persons [Wang et al. 2025c, Universal reconstruction across internal scenarios], so a large and mixed training alone does not protect against such a failure. The authors attribute it to the size of the network. One condition weakens both results. The European centre supplied only finished images, and its raw data were calculated from them [Wang et al. 2025c, Database preparation], with artificial coils and noise. The other three centres supplied real recordings.

**To remember.** A test at other hospitals is worth more than one at home, provided that these hospitals supplied real recordings. Ask for this, and for the measured values as well as the similarity of the images.

### Scans that were really faster

Newer studies scan the same person twice, once in the usual way and once with the short method. This is a separate examination, and it includes the breathing, the motion, and the scanner. We hold two such studies.

| Study                        | Persons                                                                         | Compared                                                                      | Result                                                                                                                                            | Not shown                                                                       |
|:-----------------------------|:--------------------------------------------------------------------------------|:------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|
| Kochav et al. 2026           | 50 patients under 18 years [Kochav et al. 2026, Study population], one hospital | Usual cine scan against three fast ones, acceleration 6 and 12                | Mean ejection fraction 57.0% against 57.8, 55.0, and 55.5%                                                                                        | Small children, a single ventricle, patients not expected to complete the scans |
| Kübler et al. 2026, abstract | 42 persons [Kübler et al. 2026 (abstract), ¶4], one centre                      | Usual cine scan against a scan in one breath-hold, acceleration 8, 16, and 24 | Limits of agreement inside margins fixed in advance for nearly all values [Kübler et al. 2026 (abstract), ¶4], but not for the mass of the muscle | The margins and limits in numbers, in the abstract                              |

Kochav and colleagues examined patients with a program that is sold with scanners [Kochav et al. 2026, Cardiovascular magnetic resonance imaging protocol], in a study that was funded by the manufacturer [Kochav et al. 2026, Funding] and had four of its employees among the authors.

*The gain.* At acceleration factor 6, the median time for these images, which are one part of the examination, fell from 8 minutes 30 seconds to 2 minutes 54 seconds [Kochav et al. 2026, Image acquisition time], by a factor of 2.9. At factor 12 with free breathing it was 54 seconds, 9.4 times less. At sixfold acceleration, two readers gave the images about the same marks as the usual ones [Kochav et al. 2026, Image quality], 4.0 against 4.25 of 5.

> **Calculation.** Time in the study of children and adolescents: 8 min 30 s = 510 s, 2 min 54 s = 174 s, 54 s; 510 ÷ 174 = 2.9, 510 ÷ 54 = 9.4

*The price.* At twelvefold acceleration the marks fell to 3.5 and 3.25, and six of 50 examinations were not usable for a diagnosis [Kochav et al. 2026, Image quality], compared with two of 50 for the usual scan and for sixfold acceleration. The mean ejection fractions differed by at most 2 points [Kochav et al. 2026, Comparison of ventricular volumetric measurements] from the usual scan, and all three differences were statistically significant.

*Who took part.* Apart from those named in the introduction, patients who had an irregular heartbeat at the start [Kochav et al. 2026, Study population] were left out, because the usual scan would have failed in them. The network had learned from 156 recordings of healthy adults [Kochav et al. 2026, Cardiovascular magnetic resonance imaging protocol].

**To remember.** A scan that was really faster is a stronger test than a thinned one. Read at the same time who could not take part, because these are often the patients for whom the fast scan is intended.

The spread of single patients behind a p-value, and patients with an inborn heart disease

The text of Kochav and colleagues gives the limits of agreement only in a picture. They can be estimated from the numbers. At sixfold acceleration the mean ejection fractions were 57.0 and 57.8%, with p = 0.02 [Kochav et al. 2026, Comparison of ventricular volumetric measurements]. In the test that the authors used, the p-value depends on the mean difference, on the number of patients, and on the spread of the single differences. The first two are known, so the third can be calculated. The standard deviation is about 2.3 points, and the limits of agreement are about −4 and +5 points. We assume that the test includes the 49 patients whose fast images could be outlined.

> **Calculation.** Spread of the single differences behind a p-value: Paired t-test in 49 patients: p = 0.02 belongs to t = 2.4; Standard deviation: 0.8 × √49 ÷ 2.4 = 2.3 points; Limits of agreement: 0.8 ± 1.96 × 2.3 = −4 to +5 points; With the rounding of 0.8 and 0.02: standard deviation 1.9 to 2.7 points

The limits are about a third narrower than those of CardioMM. The groups differ, however, and so do the acceleration and the analysis, which was done here by a person and there by a program. The comparison does not rank the two networks.

In seven of the 50 the heartbeat was irregular during the examination [Kochav et al. 2026, Population characteristics]. More than half of the patients had an inborn heart disease. Most values agreed as well in them as in the others. For complex malformations the results, as the authors state, cannot establish the reliability [Kochav et al. 2026, Limitations].

In patients with an inborn heart disease, the ejection fraction of the right ventricle was at sixfold acceleration overestimated by 2.4 points more [Kochav et al. 2026, Bland-Altman and subgroup analyses] than in the others. With another way of outlining the ventricle, the difference was 2 points and not significant [Kochav et al. 2026, Bland-Altman and subgroup analyses].

**To remember.** A mean difference of less than one point can go together with differences of several points in single patients. Calculate the spread if a paper gives only the p-value.

The same product with thinned recordings

Ma and colleagues tested the same product in 2025 with 18 healthy volunteers [Ma et al. 2025, 2.3. Evaluation with Healthy Volunteers], and measured the function of the heart in 6 of them. Nobody was scanned faster. The complete recordings were thinned afterwards, at acceleration 4, 8, and 12. Up to 8, no significant differences were found, and at 12 three of the values differ [Ma et al. 2025, 3. Results]. The study contains no patients, and all its authors are employees of the manufacturer [Ma et al. 2025, Conflicts of Interest].

**To remember.** Without a significant difference in six volunteers, a method can still err in patients. Ask for the limits of agreement and for the persons.

### Patients who cannot hold their breath

The available training data for the heart were typically recorded during breath-holds and with a regular heartbeat [Vornehm et al. 2024, Section 1 Introduction]. One way out does without training patients. In a preprint of 2024, Vornehm and colleagues fit a network to the recorded lines of a single scan, from the beginning for each new scan [Vornehm et al. 2024, Section 1 Introduction]. The structure of the network and the assumption that breathing and heartbeat mainly shift and deform one common image replace the knowledge from other people. The method is called M-DIP. All scans were really shortened. The 27 patients of the moving images breathed freely [Vornehm et al. 2024, Section 2.4 Experiments and data, ‘2.4.2 Real-time cine’]. Scar images came from 20 patients in whom the usual scan was not possible because of an irregular heartbeat or breathing [Vornehm et al. 2024, Section 2.4 Experiments and data, ‘2.4.3 Single-shot LGE’].

The images of M-DIP received good marks from two readers, but neither a true image nor a measured value existed for comparison.

For our patient both ways have a gap. The trained networks have no published test of the ejection fraction in people who cannot hold their breath, as far as we hold them. The network without training was tested on patients who breathed freely, but only by the impression of the readers. A sensible study would scan such patients with the fast method and measure the ejection fraction with a second method that does not need a breath-hold.

**To remember.** A network without training patients cannot prefer the hearts of others. It has other assumptions, and without a second examination its images can be judged only by their appearance.

The test of M-DIP

Two readers gave marks for the sharpness of the moving images. M-DIP received 4.78 of 5, a network trained on other persons 4.59, and the classical program L+S 4.22 [Vornehm et al. 2024, Table 2]. The comparison with the trained network was not even, because that network had learned only from recordings with breath-holds [Vornehm et al. 2024, Section 4 Discussion]. In freedom from noise, the two networks were equal. For images of the blood supply, from 12 patients [Vornehm et al. 2024, Section 2.4 Experiments and data, ‘2.4.4 First-pass perfusion’], M-DIP was no better than its predecessor. For the scar images, it received 4.59, its predecessor 3.59, and L+S 3.47 [Vornehm et al. 2024, Table 2].

A true image did not exist for these patients [Vornehm et al. 2024, Section 4 Discussion], so the readers could judge the appearance and not the correctness. Volumes and ejection fractions are not reported. The calculation takes about 30 minutes for one series of moving images [Vornehm et al. 2024, Section 3.2 In-vivo study]. One author works for a manufacturer of scanners [Vornehm et al. 2024, Conflict of interest statement], and another receives research money from it.

**To remember.** Marks for sharpness compare impressions. Ask whether the rival was trained for the same kind of recording, and whether a value was measured.

## 3. Flow MRI

**In short.** MRI can also measure the velocity of the blood, but coarsely and with noise. The conservation of mass removes at most a third of the energy of random noise in space, and the rest looks like flow. In a preprint of 2026, a network with the equations of motion found the direction of the flow somewhat better than a similar network without them. The error of the velocity as a whole hardly changed, and the calculation took about 80 times as long. The reference was a simulation that used the same equations.

### Velocities from an MRI scan

A special MRI scan marks moving blood by a shift of the received wave. The shift grows with the velocity along one direction. Three such recordings, one for each direction of space, and their repetition over the heartbeat give the velocity of the blood in a whole volume. The method is called 4D flow MRI, three dimensions of space and one of time. M3 §12 explains the shift and the highest velocity that can be read without ambiguity.

The velocity is thus close to a direct measurement. Two weaknesses remain. The image points are coarse, so that a thin jet or the layer near the wall is blurred. The values also contain noise. Quantities that depend on small differences between neighbouring points suffer most. Pressure and the friction at the wall are not measured directly and inherit the errors of the velocity [Shone et al. 2023 (IPMI), Section 1 Introduction]. Lecture 5 §1 calculates what can be said about the pressure, and Lecture 6 §3 treats the friction.

Methods to sharpen and clean such data fall into the same classes as in §2. The simple rival is interpolation, which calculates values between the measured points without any knowledge of blood. Networks can be trained on simulated flows of other vessels. Or a network is fitted to one scan alone, with the equations of the flow as a penalty or without them. The last pair answers the question of this lecture directly, because both see the same data.

**To remember.** Flow MRI records velocities, coarsely and with noise. Pressure and wall friction are calculated from them and are less certain than the picture of the flow suggests.

### What the conservation of mass can remove

Blood is practically incompressible. What flows into a small volume has to flow out of it. Noise does not know this law, so it produces points at which blood seems to appear or vanish. Such parts of the measured field are certainly wrong and can be removed exactly. The calculation is called a projection, and the background module M5 §9 explains it.

How much noise disappears in this way? Any noise can be written as a sum of waves. In each wave, the velocity can point in any direction, in space three independent ones. The law forbids the direction in which the wave runs, because only there does blood pile up. One of three directions is removed, and two remain. The remaining noise obeys the law and cannot be distinguished from real flow by it.

The error therefore falls to 82% in space, and to 71% in a flow in the plane, where one of two directions is removed. This is the largest possible gain from this law alone for noise that is equally strong in all directions and independent from point to point. A network that uses the law only as a penalty removes less.

> **Calculation.** Noise removed by the conservation of mass: Each wave of the noise has 2 directions in the plane and 3 in space, and the law forbids 1 of them; Plane: ½ of the energy remains, the error falls to √½ = 0.71; Space: ⅔ remain, the error falls to √⅔ = 0.82

**Figure 3.** The conservation of mass removes a part of the noise, and what remains looks like flow. The three pictures show the true flow, the same flow with noise, and the result after everything that violates the law was removed. *Try:* increase the noise to 0.6. The third picture no longer contains any violation of the law, and it is still visibly wrong. *Simplified:* a flow in the plane without walls, independent noise at each point. In the plane half of the noise energy disappears, in space only a third.

If a network with the conservation of mass cleans a flow field much better than this, the additional gain comes from elsewhere. It can come from the assumption that the flow is smooth, from the equations of motion, or from its training examples. These assumptions are sensible, but they are also the ones that can erase a small jet.

**To remember.** In space, the conservation of mass alone lowers the error due to independent random noise by about 18%. A field that satisfies the law can still be wrong.

A penalty instead of an exact law

With a penalty, the program looks for a field that is close to the measured one and violates the law little. In each wave with the wave number $k$, the forbidden part is then divided by $1 + \lambda k^2$, where $\lambda$ is the weight of the penalty. The exact law corresponds to an infinite $\lambda$. Coarse waves have a small $k$, so their forbidden part remains almost completely. A penalty thus acts mainly on fine noise.

The same reasoning shows a limit of both. They change only the part of the field that violates the law. An error that obeys it, for example a flow that is too slow everywhere by 10%, is left untouched.

**To remember.** A penalty for the conservation of mass corrects fine noise more than coarse errors. It never corrects an error that conserves the mass.

### With and without the equations of motion

The closest comparison that we hold was published as a preprint in 2026 by Odeback and colleagues, for the arteries of the brain (Odeback et al. 2026). They used the vessels of nine persons, three healthy ones and six with a narrowing [Odeback et al. 2026, Section 2.2 Study cohort and MRI acquisitions] of 50 or 70%. The flow in these vessels was simulated, made coarser by a factor of two, and covered with noise. They fitted one network of their own to these data alone. A second one additionally had to satisfy the conservation of mass and the equations of motion of the blood.

| Method                                         | Uses equations of flow | Trained on other vessels | Mean error (m/s)                                                                                                        |
|:-----------------------------------------------|:-----------------------|:-------------------------|:------------------------------------------------------------------------------------------------------------------------|
| Interpolation                                  | no                     | no                       | 0.143 [Odeback et al. 2026, Section 3.2 Implicit neural representations recover cerebrovascular flow structure across…] |
| 4DFlowNet                                      | no                     | yes                      | 0.145                                                                                                                   |
| GAN-Gen                                        | no                     | yes                      | 0.113                                                                                                                   |
| Network fitted to one scan                     | no                     | no                       | 0.100                                                                                                                   |
| Network fitted to one scan, with the equations | yes                    | no                       | 0.098 [Odeback et al. 2026, Table 4]                                                                                    |

The value in the last row is our mean of the three groups in the paper. The network fitted to one scan was thus, without any equation, better than interpolation and than both networks trained on other vessels. The two trained networks were used as published. They had been trained for somewhat different recordings, which puts them at a disadvantage. The network fitted to one scan had an advantage, since its settings were chosen with the reference [Odeback et al. 2026, Section 2.11 Spectral bias selection, robustness analyses, and in-vivo fitting] of the same nine vessels. A classical smoothing with settings chosen in the same way was not compared.

> **Calculation.** Mean error of the network with equations: 0.104, 0.079, and 0.111 m/s in the three groups of three persons; (0.104 + 0.079 + 0.111) ÷ 3 = 0.098 m/s

What did the equations add? The relative error of the velocity fell from 33.5 to 32.6%, and the error of the direction from 5.3 to 3.9% [Odeback et al. 2026, Section 3.2 Implicit neural representations recover cerebrovascular flow structure across…]. The two measures have different scales. The error of the direction is calculated from the cosine of the angle between the two velocities without its sign, so that an exactly reversed velocity would count as correct. Its values correspond to angles of about 19 and 16°, a reduction by about 14%. These angles only translate the two average errors and are not averages of the angles themselves. The error of the velocity describes the whole difference between two velocities, so it contains errors of size and of direction. It became smaller by 3% of its value. The price was a calculation of 125 to 182 minutes instead of about two [Odeback et al. 2026, Section 3.2 Implicit neural representations recover cerebrovascular flow structure across…], about 80 times as long on the same kind of graphics processor [Odeback et al. 2026, Section 2.8 Training and optimization].

> **Calculation.** Angles behind the error of the direction: The error is 1 minus the cosine of the angle between the two velocities, taken without its sign; 1 − 0.053 = 0.947: 19°, 1 − 0.039 = 0.961: 16°; Smaller by 14%

> **Calculation.** Cost and gain of the equation: Error of the direction: 5.3 → 3.9%, smaller by 26%; Relative error of the velocity: 33.5 → 32.6%, smaller by 3%; Time, from the means of the three groups in minutes: 129 ÷ 1.6 = 81, 134 ÷ 1.8 = 74, and 147 ÷ 1.8 = 82 times as long

The two networks also differed in their settings and in the last stage of the training, so not every difference is due to the equations.

Two features of the design favoured the equations. The reference was a simulation with the same equations [Odeback et al. 2026, Section 2.3 CFD reference simulations] and, as we read the paper, the same density and viscosity of the blood. A law that has produced the data has to help in reconstructing them. Moving walls are not mentioned in the paper. Real vessels move, and real blood deviates from the simple law. In real vessels the gain may therefore be smaller at the same noise.

In the real scans of the nine persons, the authors could compare only by eye, because no reference exists [Odeback et al. 2026, Section 3.5 Implicit neural representations enable direct in-vivo cerebrovascular reconst…]. In the three persons whom the paper itself shows, both networks produced smoother fields. In the severe narrowing, where the velocity matters most, the recovery remained limited [Odeback et al. 2026, Section 3.5 Implicit neural representations enable direct in-vivo cerebrovascular reconst…], because the scan contained too few points there. This is the finding of §2 again: where nothing was recorded, the law does not replace the measurement.

**To remember.** In this comparison, a network without equations already reached most of the gain over interpolation. Ask every study with a physics-informed method for the same network without the physics, with equally careful settings.

Strong noise and short calculations

With strong noise, tested in three of the nine persons, the network with the equations was further ahead: the relative error was 36.0% with them and 38.4% without [Odeback et al. 2026, Section 3.3 Implicit neural representations improve robustness to noise and VENC-dependen…]. If the calculation has to end after a few minutes, the order is reversed. With a good starting point from other patients and 500 steps, the network without the equations was more accurate in all three test persons [Odeback et al. 2026, Table 5] by the relative error. The direction was still more accurate with the equations [Odeback et al. 2026, Table 5] in the two persons with a narrowing.

**To remember.** Which network is ahead can depend on the noise and on the time of the calculation. These results rest on three persons each.

## 4. Blood supply of the heart muscle

**In short.** MRI can follow a contrast agent on its way into the heart muscle. The blood flow is calculated from the curves by a model. Several combinations of values fit the same curve, so a good fit does not prove a correct blood flow. In a simulation, a physics-informed network was better than the classical fit on average over four values and worse for the one that gives the blood flow, with an error about twice as large. A newer network was better for this value too, again only in simulations. In patients there was only a comparison with one doctor’s view.

### From a curve to a blood flow

Narrowed coronary arteries can limit the blood supply of the heart muscle, the perfusion. To examine it, a contrast agent is injected into a vein. Images taken once per heartbeat show the muscle becoming brighter, and regions with little supply lag behind. Usually a doctor judges this by eye. A technical paper of 2022 reports that for decisions about coronary arteries this was not inferior to a measurement with the pressure wire [van Herten et al. 2022, Introduction], but the eye compares regions with each other. If several arteries are narrowed, the disease can be underestimated [van Herten et al. 2022, Introduction], since no healthy region is left for the comparison. We do not hold the medical studies behind these two statements.

A number for the blood flow, in millilitres per minute and gram of muscle, would solve this. It is calculated from two curves, the brightness in the muscle and the brightness of the blood that arrives, called the arterial input function. In between stands a model of the exchange. In a common version it has four unknowns: the flow of the plasma into the tissue, two volumes, and the speed with which the agent leaks through the wall of the small vessels.

One curve does not determine four unknowns well. A higher flow and a faster leakage, for example, can both make the curve rise earlier. The authors of the study described below give two reasons, this one and a search that stops at a wrong solution, why the fitted values can be far from the true ones although the curve fits [van Herten et al. 2022, Introduction]. According to them, reliable values were so far obtained only with simpler models [van Herten et al. 2022, Introduction]. The same difficulty appears wherever a hidden quantity is estimated from its effects (see pn5 §2).

**To remember.** A model with many unknowns can fit a curve well and still give a wrong blood flow. The quality of the fit is no test of the quantity.

### A network against the classical fit

Van Herten and colleagues tested in 2022 whether a physics-informed network finds the four values better than the classical least-squares fit. Both use the same model of the exchange and the same curves. The test used 144 simulated curves with known values [van Herten et al. 2022, Generation of the digital phantom] and added noise.

| Squared error, normalised     | Average of the four values                           | Plasma flow                                          |
|:------------------------------|:-----------------------------------------------------|:-----------------------------------------------------|
| Classical fit                 | 0.17                                                 | 0.03 [van Herten et al. 2022, Digital phantom study] |
| Best physics-informed network | 0.11 [van Herten et al. 2022, Digital phantom study] | 0.12                                                 |

On average the network was better, mainly because of the speed of leakage, with 0.26 against 0.55. For the plasma flow, from which the blood flow is calculated, the classical fit was better. The squared error of the network was four times as large, which means an error about twice as large. The simulated curves were arranged as a test pattern of squares, not as a heart. In this pattern, the map of the plasma flow was, however, more similar to the true one with the network, 0.80 against 0.62 [van Herten et al. 2022, Digital phantom study] on a scale up to 1. Which method is better therefore depends on the question. For the blood supply of the muscle, the average of the four values is the wrong summary.

> **Calculation.** From the squared error to the error: 0.12 ÷ 0.03 = 4, and √4 = 2

A newer network, which Tsepas and colleagues proposed and tested in a preprint of 2026, also uses the fact that neighbouring points of the muscle have similar values. In the same kind of simulation its squared error for the plasma flow was 0.01, with an average of 0.09 [Tsepas et al. 2026, Table 1]. The classical fit had 0.03 and 0.17. For the volume of the plasma it was worse than the others, with 0.26. In a second simulation, a beating heart with disturbances of the recording, its median squared error over the four values was 0.21, against 0.88 for the classical fit [Tsepas et al. 2026, Section 3.2 CMRsim]. There is no test in patients. A classical fit with the same smoothing across neighbours would be the obvious rival, and it was not tested.

In patients, the study of 2022 calculated the blood flow of eight persons [van Herten et al. 2022, Patient data study] during stress produced by a drug. In regions that a cardiologist had marked as poorly supplied, the median was 1.11 mL per minute and gram, in the others 1.60 [van Herten et al. 2022, Patient data study]. The direction is right. The middle halves of the two groups overlap, however, between 1.29 and 1.45, and the comparison was made with the judgement by eye that the number is meant to improve. The classical fit was not evaluated in the patients. The network needed about an hour for each slice on a graphics processor, the classical fit three minutes [van Herten et al. 2022, Discussion] on a computer that the paper does not name.

**To remember.** Look at the error of the quantity that the doctor uses and not at an average over all calculated values. The two can rank the methods in opposite order.

A convention that changes the blood flow by a factor of 1.82

The contrast agent stays in the liquid part of the blood, the plasma, and does not enter the red cells. If the cells occupy 45% of the volume, the plasma contains the agent in a concentration that is higher by the factor 1 ÷ 0.55 = 1.82 than the average of the blood. The model needs the concentration in the plasma. The image of the blood in the ventricle shows the average.

Suppose that someone forgets this conversion but converts the plasma flow into a blood flow at the end. (If both conversions are left out, the two errors cancel.) The arriving curve is then too small by this factor. To explain the same brightening of the muscle, the model must assume a flow that is 1.82 times too large. A region with a true flow of 1.1 would then show 2.0 and look healthy.

> **Calculation.** Factor for a curve that was not converted: The contrast agent stays in the plasma, a share of 1 − 0.45 = 0.55 of the blood; Plasma concentration ÷ blood concentration = 1 ÷ 0.55 = 1.82; The fit keeps inflow × concentration, so an input that is 1.82 times too small gives a flow 1.82 times too large

The fit is equally good in both cases, so neither a classical program nor a network notices the error. The share of the cells is moreover often assumed and not measured. The study of 2022 assumed 45% for all patients [van Herten et al. 2022, Patient data study].

**To remember.** Before blood flows from two programs are compared, ask whether both treat the arriving curve in the same way and with which share of red cells.

## 5. Ultrasound of the ventricle

**In short.** Colour Doppler ultrasound records only the part of the velocity that points along the beam. The other part is calculated from the conservation of mass and from the movement of the wall. A classical method does this in 0.2 seconds per image. In one study, physics-informed networks were not more accurate and needed about 100 seconds. A network trained on examples, also with a penalty for the physics, works where a part of the wall is not visible. In patients the comparison was with the classical method and not with a true flow.

### One recorded direction

An ultrasound probe sends short pulses along a beam. Blood that moves towards the probe or away from it changes the returning echoes, and the scanner calculates a velocity from the change. Blood that crosses the beam at a right angle changes nothing. If blood flows at 0.6 m/s, the scanner records 0.3 m/s at an angle of 60° to the beam, and only 0.1 m/s at 80°.

> **Calculation.** Velocity seen along the beam: 60°: 0.6 m/s × 0.5 = 0.30 m/s; 80°: 0.6 m/s × 0.17 = 0.10 m/s; 90°: 0

In the filling ventricle the blood forms a large vortex, and in many places it crosses the beam. The coloured picture shows only a part of the movement. To see the vortex, the missing direction has to be calculated.

The conservation of mass helps here in another way than in §3. If the blood slows down along the beam and nothing disappears, it must move sideways. Thus the missing direction follows from the recorded one, provided that one knows it at one end of each line, for example at the wall of the ventricle, which can be seen in the ordinary ultrasound image. Two assumptions enter. The flow is treated as if it stayed in the plane of the image [Ling et al. 2024, A. Intraventricular Vector Flow Mapping], and no blood crosses the wall [Ling et al. 2024, A. Intraventricular Vector Flow Mapping]. A real ventricle is three-dimensional, and blood leaves the plane. The classical method built on this is called iVFM, for *intraventricular vector flow mapping* (Ling et al. 2024).

**To remember.** In a flow map from colour Doppler, the velocity along the beam is recorded and the velocity across it is calculated. The calculated part rests on the wall and on the assumption of a flow in one plane.

### Classical method, physics-informed network, trained network

Ling and colleagues proposed two kinds of networks in 2024 and compared them with the classical method on the same data. The truth was a simulation of the flow in the ventricle of one patient [Ling et al. 2024, IV. EXPERIMENTAL SETUP AND RESULTS A. Dataset], from which 100 images over one heartbeat [Ling et al. 2024, IV. EXPERIMENTAL SETUP AND RESULTS A. Dataset] were calculated. The table shows how well the calculated direction, the one across the beam, agreed with it.

| Method                                                                | Agreement across the beam ($r^2$)                                                        | Time per image                                   |
|:----------------------------------------------------------------------|:------------------------------------------------------------------------------------------|:-------------------------------------------------|
| Classical method (iVFM)                                               | 0.694                                                                                     | 0.2 s, on a laptop [Ling et al. 2024, TABLE III] |
| Two physics-informed networks, fitted to each image                   | 0.659 and 0.669 [Ling et al. 2024, 2) NN-Based Approaches Aligned With the Original iVFM] | about 100 s, on a graphics processor             |
| Network trained on examples, with a penalty for the physics (nnU-Net) | 0.744                                                                                     | 0.05 s after 12 h of training                    |

The physics-informed networks solve the same task as the classical method, with the same laws. They reach about the same result 500 times more slowly. Here the simple rival wins. For the direction along the beam, which was recorded, all networks had larger errors than the classical method [Ling et al. 2024, 2) NN-Based Approaches Aligned With the Original iVFM].

The trained network was the most accurate one across the beam. Its training contained a penalty for violations of the conservation of mass [Ling et al. 2024, F. Physics-Guided nnU-Net] too, so it is no rival without physics. The authors explain its accuracy in part themselves: the training contained simulations with exactly the same shape of the heart [Ling et al. 2024, A. PINNs Versus Physics-Guided nnU-Net] and other settings of the valve. The test therefore does not show what the network does in another heart. Its speed alone is no reason to use it either. Compared with the classical method, the training would pay only after 288,000 images, or about 10,000 recordings of the size in this study, although the times come from different computers.

> **Calculation.** Images after which the trained network pays: Training: 12 h = 43,200 s. Saved for each image: 0.2 − 0.05 = 0.15 s; 43,200 ÷ 0.15 = 288,000 images; The study has 2,668 images from 92 recordings, 29 each: about 10,000 recordings

**To remember.** If a network and a classical program use the same equations and the same data, the network has no additional information. Their results can still differ, as in §4, so compare the errors first and the time second. In this study the errors were similar, and the classical program was far faster.

### Where the wall is not visible

The advantage of the trained network lies elsewhere. Most recordings in practice do not show the whole ventricle [Ling et al. 2024, A. PINNs Versus Physics-Guided nnU-Net], so the image can end before the wall. The authors write that in this case the classical method and the physics-informed networks cannot be applied directly [Ling et al. 2024, A. PINNs Versus Physics-Guided nnU-Net]. The trained network does not need the wall as an input [Ling et al. 2024, TABLE III]. When up to half of the lines were cut away, its results in the remaining part stayed stable [Ling et al. 2024, TABLE III]. When nine of ten lines were removed between the edges, it lost the least of all methods [Ling et al. 2024, TABLE III]. It had been trained with lines left out, and the other methods had no such preparation.

This is a real advantage and at the same time the situation of §2. What the network adds at the hidden wall comes from its training. The training rested on simulations of one heart with three forms of an artificial valve [Ling et al. 2024, IV. EXPERIMENTAL SETUP AND RESULTS A. Dataset] and on most of the recordings of 37 patients [Ling et al. 2024, IV. EXPERIMENTAL SETUP AND RESULTS A. Dataset], whose “correct” flow had been calculated by the classical method. With simulations alone, it had difficulties in real recordings [Ling et al. 2024, A. PINNs Versus Physics-Guided nnU-Net]. In patients, the network was also tested against the classical method, on eight recordings [Ling et al. 2024, IV. EXPERIMENTAL SETUP AND RESULTS A. Dataset]. Such a test shows that it imitates the method, including its errors.

**To remember.** A network that works without a visible wall replaces the missing measurement with its training. Ask for a test in patients in whom another method has recorded the hidden part.

Pressure from the same images

If the velocity is known at each moment, the equations of motion give differences of the pressure between two places in the ventricle. A physics-informed network for this exists. As a preprint of 2026 reports, the pressure fluctuations at the peak come out too small [Guglietta et al. 2026, I Introduction], because the network smooths the flow. We know this work only from such reports. Lecture 5 §1 explains why images give differences and no level of the pressure.

**To remember.** Pressure from ultrasound images inherits the smoothing of the calculated flow. Ask how peaks were tested.

## 6. Computed tomography

**In short.** A CT scanner records shadows of the body from many directions during one turn. If blood with contrast agent moves on during this turn, the calculated image contains errors, and a flow calculated from the image inherits them. In a simulation, a network that was fitted to the recorded shadows avoided this. In the left atrium, a classical method from contrast curves agreed better with a simulation than a physics-informed network, in seconds instead of hours. Both studies are preprints without a measured flow.

### Images of something that moves

In CT, an X-ray tube turns around the patient. Each position gives a *projection*, a shadow picture that shows how much the body absorbs along each ray. An image is calculated from the projections of one turn, on the assumption that nothing changes during the turn.

Blood with contrast agent does change. At an assumed velocity of 0.1 m/s, it moves 50 mm during half a second. With a turn of a quarter of a second it is still 25 mm. The two scanners of a study of 2026 needed 275 and 250 milliseconds [Peters et al. 2026, Invasive coronary angiography assessments] for a turn. The front of the contrast agent is thus at different places in the first and in the last projection. How much this harms depends on how gradually the brightness changes along the vessel.

> **Calculation.** Way of the blood during one turn: 2 turns per second: 0.5 s × 0.1 m/s = 50 mm; 4 turns per second: 0.25 s × 0.1 m/s = 25 mm

This matters for the attempt to calculate the blood flow from the moving contrast agent. The equation for this, which links the change of the brightness to the velocity, is treated in the lectures on physics-informed networks (see pn1 §3). It says something about the velocity only where the brightness changes from place to place. In a vessel that is evenly filled, the blood can move at any speed without a trace.

**To remember.** A CT image of moving contrast agent is made of shadows from different moments. Quick turns and a gradual front of the agent keep the error small.

### Fitting the shadows instead of the image

Guo and colleagues compared in a preprint of 2025 two networks with the same equations of flow (Guo et al. 2025). The first was fitted to the finished images. The second, which the authors propose, calculated from its own flow and contrast agent which shadows the scanner would have to record, and was fitted to the recorded shadows [Guo et al. 2025, III . D . Physics-informed Neural Network Architecture, ‘III . D . 2 . SinoFlow’]. This is the first use of physics from the table in §1, the physics of the measurement. The blood was allowed to move during the turn.

The test vessel divides into two branches, and one of them is narrowed outside of the image [Guo et al. 2025, III . A . Generation of Flow Fields]. Slightly more blood therefore flows into the other, in the ratio 1.086 to 1. Nobody can see the reason in the shape of the vessel, so only the movement of the contrast agent can reveal it.

- From the shadows, the network found a ratio of 1.092 [Guo et al. 2025, IV . A . Impact of GRS on flow estimation], with much less variation between the speeds of rotation than from the images.
- From the images, it found 1.036 with four or more turns per second [Guo et al. 2025, IV . A . Impact of GRS on flow estimation], less than half of the true imbalance, and nothing usable with slower turns. [Calculation: Share of the imbalance that was found: Truth 1.086, so 0.086 above equal flow; From the images: 0.036 ÷ 0.086 = 42%; From the projections: 0.092 ÷ 0.086 = 107%]

The second half of the result is less favourable. In very noisy recordings, as they arise with a low dose of radiation, all methods had about the same error in the contrast agent [Guo et al. 2025, IV . B . Impact of imaging noise on flow estimation]. Slow flow was found more accurately from the images at every noise level [Guo et al. 2025, IV . B . Impact of imaging noise on flow estimation]. In the other measures of the velocity, the network fitted to the shadows remained ahead [Guo et al. 2025, IV . B . Impact of imaging noise on flow estimation].

The study is a calculation with one simple vessel in the plane of the image [Guo et al. 2025, V . Discussion]. The agent was injected in pulses, so that the brightness varied strongly along the vessel. The authors write that this may be difficult to achieve in practice [Guo et al. 2025, V . Discussion]. Data and network used the same equations, as in §3. A rival without equations of flow, for example the time at which the agent arrives in the two branches, was not among the methods.

**To remember.** A model that is fitted to what the scanner recorded avoids the errors of an image calculated before. In this one simulated vessel it helped for most values and not for slow flow. Noise remains, and in a real scanner also errors in the description of the recording.

### Slow blood in the left atrium

In atrial fibrillation the atria no longer contract regularly. Blood can stay for a long time in a small pouch of the left atrium, the *appendage*, and form a clot there. A measure of this is the residence time, which states how long the blood has already been in the atrium. CT with contrast agent shows how the atrium fills and empties, but it does not give this time directly [Maidu et al. 2026 (preprint), Abstract].

The authors of a preprint of 2026 propose two ways to calculate it and compare them (Maidu et al. 2026 (preprint)). The first builds on a classical method, indicator dilution. It compares, at each point, the brightness curve with the curve of the arriving blood and derives the delay and the spread. It needs no equation of motion. The other is a physics-informed network that calculates velocity, pressure, and residence time together, from the same contrast curves. The shapes came from six patients [Maidu et al. 2026 (preprint), Abstract], three of them with a clot or a passing stroke. The contrast curves, however, were simulated [Maidu et al. 2026 (preprint), Section 2.2 Computational fluid dynamics analysis], and so was the reference.

| Method                   | Correlation with the simulated residence time in the appendage                                     | Time                                                                                                                                                                                                                                   | Typical error           |
|:-------------------------|:---------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------|
| Indicator dilution       | 0.81 to 0.94 [Maidu et al. 2026 (preprint), Section 3.2 Statistical Validation of Inferred LAA TR] | seconds, computer not named                                                                                                                                                                                                            | times rather too long   |
| Physics-informed network | 0.51 to 0.82                                                                                       | 10 to 15 hours for each patient [Maidu et al. 2026 (preprint), Section 2.3.2 Patient-specific training and validation], on a graphics processor [Maidu et al. 2026 (preprint), Section 2.3.2 Patient-specific training and validation] | longest times too short |

For the question of slow blood, the dilution method was thus better and far faster. The network errs in the unfavourable direction, since it underestimates the longest times [Maidu et al. 2026 (preprint), Abstract], and these are the dangerous ones. The error was larger in the three patients without a clot or a passing stroke [Maidu et al. 2026 (preprint), Section 3.2 Statistical Validation of Inferred LAA TR]. It has one advantage: it also gives the velocities, which the dilution method cannot. Their direction was found better than their size, which came out too small [Maidu et al. 2026 (preprint), Section 3.4 Left Atrial FlowReconstruction Using PINN]. In both methods the mean residence time in the appendage was longer in the three patients with a clot or a passing stroke [Maidu et al. 2026 (preprint), Section 3.2 Statistical Validation of Inferred LAA TR]. Six patients are far too few to conclude that it predicts a stroke.

A true test will be difficult, because no clinical method measures the residence time [Maidu et al. 2026 (preprint), Section 4 Discussion]. An earlier form of the dilution method has already been applied to real CT scans [Maidu et al. 2026 (preprint), Section 4 Discussion] in another work.

**To remember.** If only one quantity is needed, include a method that calculates only this one in the comparison. In these six simulated cases it was faster than the network with all equations, and closer to the reference.

## 7. Summary

**In short.** Medical images are calculated from recorded signals, and part of a shortened scan comes from what a network learned from other people. Agreement with the recorded data does not show whether the completed part is right. Where the equations of the flow were compared with a classical method or with a similar network without them, they added little or cost much time. For the blood supply of the muscle, a newer network with a physical model was better than the classical fit in simulations. No study that we hold tested a decision.

- **Three sources.** A completed image contains recorded values of the patient, physical laws, and knowledge from the training persons. The finished picture does not show which part comes from where.
- **Three results.** A better-looking image, a more accurate measurement, and a better decision need three different tests.
- **The erased spot.** With 24 of 128 lines, one receiver coil, and a single replacement of the recorded lines, a spot about 3 points wide returns with 36% of its height, as much as an image without any network shows. For other sizes it was 19 to 56%. The network’s own contribution is the removal of the false copies.
- **Rare diseases.** Among 789 training persons, a condition of one in 1,000 would be expected 0.8 times, and with a probability of 45% it would be missing. What counts is whether the test contained it. For the heart, we hold no study that counts invented or erased structures.
- **Ejection fraction from thinned recordings.** In 355 persons, the mean difference at eightfold acceleration was 0.6 points, with limits of agreement of −6.5 and +7.6. The value separated patients with heart failure from healthy persons about as well as with complete recordings. For a patient with 37% and a limit of 35%, the shortened scan alone does not decide, and patients who cannot hold their breath were not tested for this value.
- **Really faster scans.** In 50 patients under 18 years, an acceleration factor of 6 shortened the recording of the cine images from 8.5 to 3 minutes, with similar marks. At factor 12, 12% of the examinations were not usable, compared with 4% for the usual scan.
- **Flow MRI.** The conservation of mass removes a third of the energy of random noise in space, and the error falls by 18%. In one preprint, the equations of motion reduced the average error of the direction from 5.3 to 3.9%, which corresponds to angles of about 19 and 16°, and the relative error of the velocity from 33.5 to 32.6%, in about 80 times the time.
- **Blood supply.** In simulated curves, a physics-informed network had the smaller average squared error over four values, 0.11 against 0.17, and the larger one for the plasma flow, 0.12 against 0.03. A newer network reached 0.09 and 0.01. Neither of the two studies compared a network with the classical fit in patients.
- **Ultrasound.** The classical method calculates the missing direction of the flow in 0.2 seconds. Physics-informed networks reached about the same result in 100 seconds. A trained network, with a penalty for the physics, also worked where the wall was cut off.
- **CT.** Fitting the recorded shadows avoids errors of the image from moving blood. For slow blood in the left atrium, the indicator dilution method agreed better with the simulation than a physics-informed network, with correlations of 0.81 to 0.94 against 0.51 to 0.82.

## 8. Open questions

- **How often does a network erase or invent a structure in heart images?** The problem was observed in a competition with images of other organs. For the heart one would need scans of patients with known small lesions, recorded both completely and in a shortened form, and readers who search for the lesions instead of judging the quality.
- **Can the image show where it is uncertain?** The authors of the largest study call for this themselves [Wang et al. 2025c, Discussion and conclusion]. A map that marks which parts rest on recorded values would help the reader. For the unrecorded part, its reliability would have to be tested in patients with unusual hearts.
- **How accurate are fast scans in the patients for whom they are intended?** People who cannot hold their breath or whose heartbeat is irregular are mostly missing in the training and in the tests of measured values. For them the usual scan is no reference, because it fails.
- **What does the physics of the measurement contribute?** In the largest study, all networks contain the correction by the recorded data. The same network without it, with the same training, would show its value.
- **Do the equations of motion help more in real vessels or less?** So far they were tested on simulations that satisfy them. A measurement in a printed model with pulsating flow, recorded coarsely and finely, would be a harder test.
- **Does any of this change a treatment?** This requires patients in whom the decision is made with and without the new image, and an outcome that is fixed in advance.

## 9. Check yourself

**Explain**

1.  A network completes a shortened MRI scan, and the result agrees with every recorded value. Why can a lesion still be missing?
2.  The physics of the measurement and the conservation of mass are both called physics. What does each of them guarantee for an image?
3.  Why does a colour Doppler image need the wall of the ventricle to show a vortex?

**Estimate**

4.  An image has eight points in a row, and one of them is bright, with height 1. The scanner records only two of the eight entries of the table, every fourth one. The network returns an empty image, and the recorded entries are put back. How high is the bright point then? What else appears?
5.  A network was trained with 156 persons, drawn at random from the patients of a hospital. A certain malformation occurs in one of 200 patients. How many cases do you expect in the training, and how likely is none? How does the answer change if the 156 persons are healthy volunteers?
6.  Blood flows at 0.3 m/s through a vessel in the plane of the CT image. The scanner needs a third of a second for one turn. How far does the blood move in this time?

**Diagnose**

7.  A paper reports: “Five radiologists gave the reconstructed images 4.4 of 5 points. Hence no diagnostic information is lost.” What do you answer?
8.  A network halves the error of noisy flow images in space. The authors attribute this to the conservation of mass. What do you calculate, and what do you ask?
9.  A physics-informed network has a smaller average error over five calculated values than the classical fit. A hospital wants to use it for the blood flow in the muscle. What is missing?

**Decide**

10. For the patient of our example, a colleague says: “37% is above 35%, so he does not need the pacemaker.” What do you reply? Would your answer be different for a patient with 55%?
11. A manufacturer offers your hospital a program for heart MRI with eightfold acceleration. Which four questions do you ask before you buy it?
12. You want to find patients with slow blood in the left atrium from CT scans with contrast agent. Would you start with a physics-informed network?

**Research**

13. Design a study that shows whether a network for shortened heart MRI erases small lesions. Name the patients, the reference, the rival, and what has to be fixed in advance.

Answers

1.  The recorded values contain only a part of the lesion. If the network leaves it out, putting back the recorded values restores this part and no more. The rest belongs to entries that were not recorded. As far as the data of the other coils do not determine them, the comparison with the data cannot find an error there.
2.  The physics of the measurement guarantees that the image fits the recorded values, if they are put back exactly. It says nothing about the others. The conservation of mass, built in exactly, guarantees that no blood appears or vanishes. It does not guarantee that the flow is the true one. As a penalty, it does not even guarantee the first.
3.  The scanner records only the velocity along the beam. The velocity across it follows from the conservation of mass, by adding up along a line across the beam. The sum needs a starting value, and the wall supplies it, because no blood crosses it. A trained network replaces this information by its examples.
4.  Two of eight equal entries give 2 ÷ 8 = 0.25. Three false points of the same height appear, two, four, and six places further (counted in a circle). The fewer entries are recorded, the weaker the point and the more copies.
5.  156 ÷ 200 = 0.8 cases are to be expected, and the chance of none is 0.995¹⁵⁶, about 46%. With healthy volunteers there is practically none, provided that the malformation would have been noticed. The program that Kochav et al. tested was trained with such volunteers.
6.  0.3 m/s × 0.33 s = 0.1 m, or 100 mm. The front of the contrast agent has then left the image region of many vessels before the turn is complete. Whether the image suffers depends on how gradually the brightness changes along the vessel.
7.  The marks measure the appearance. A missing lesion leaves a clean image, and an image without disturbances receives high marks. In a competition with images of other organs, measures of image quality did not show invented structures. One needs readers who search for known lesions in both images.
8.  The conservation of mass alone lowers the error due to random noise in space by at most 18%, to 82%. The remaining gain must come from elsewhere, from smoothing, from knowledge of the wall, from the equations of motion, or from training examples. Ask for the same network without the law, and whether small jets were preserved.
9.  The error of the blood flow itself. In §4 one network was better on average, and its error for the plasma flow was about twice as large. Also missing are a comparison in patients with an independent measurement and the statement how the arriving curve was converted.
10. The limits of agreement of the shortened scan are about 7 points on each side. The complete scan could give 35% or less with a chance between about a quarter and one half, under assumptions that were not tested in patients who cannot hold their breath. The value should be confirmed with a second method, and the decision also depends on the ECG and on his complaints. With 55% the distance to the limit is 20 points, and the shortened scan suffices for this question, provided that the network also shows weak hearts as weak.
11. For example: Was the program tested with scans that were really faster, at hospitals that did not take part in the training? How large are the limits of agreement for the values that we use, at eightfold acceleration and in patients with weak or unusual hearts? Which patients were excluded, and how many examinations were not usable? Which diseases were in the training and in the test, and in how many patients? One can also ask by how much the time of the examination falls, which in the study of children and adolescents in §2 was by less than the acceleration factor, and who paid for the study.
12. No. The indicator dilution method calculates the wanted quantity from the same curves in seconds, and in the comparison of §6 it agreed better with the simulation. For finding patients the network showed no advantage: both methods gave longer times in the three patients with a clot or a passing stroke. The network becomes interesting if the velocities are needed as well. In both cases, a test with real contrast curves and with clots observed later is still missing.
13. One possible design: patients who receive a heart MRI for another reason and in whom small scars or clots are known or excluded by a method that is independent of the MRI. Each is scanned in the usual way and, in random order, really faster. The complete recording is also thinned afterwards and completed by the network, which separates the effect of the network from that of a second scan. Readers who do not know the method and the diagnosis search for lesions in all images. Some usual images are read twice, because a lesion can also be missed by chance. The rival is a classical reconstruction at the acceleration for which it is suited, and, if possible, a network without training patients. The size of the lesions, the smallest loss of detected lesions that matters, and the number of patients are fixed beforehand. The main results are the lesions found with one method and missed with the other, and the falsely reported ones, counted by patient. Patients with rare diseases and with an irregular heartbeat are recruited as separate groups, and their results are reported separately.

## 10. Limits of the evidence

**In short.** The main calculation is a simple example with one receiver coil and an assumed error of the network. The largest study of shortened scans and most studies of flow are preprints, and one study is known to us only as an abstract. Most tests used simulations or thinned recordings. None examined a decision or the course of a disease.

- **The calculation is an illustration.** It shows what putting back recorded values can achieve. It does not say how often networks erase a structure. The share depends on the size of the structure, on the coils, and on how the data are put back.
- **The patient with 37%.** The range and the chance use differences from a mixed group of healthy persons and patients, in which recordings with obvious motion were excluded at the hospitals of the authors. For heart failure, the paper reports only how well the value separates patients from healthy persons. The assumed excess of 2 points in weak hearts is an example. We hold no source for the variation between two complete scans.
- **Preprints.** The studies of Wang et al., Vornehm et al., Odeback et al., Tsepas et al., and Guo et al. and the study of the left atrium had no completed peer review in the version that we read.
- **Abstract only.** Of the study of Kübler et al. we hold the abstract. It gives neither the margins nor the limits of agreement in numbers.
- **Interests.** Nearly all studies test a method of their own authors. The study of Kochav et al. was paid by the manufacturer of the program, and the authors of Ma et al. work there.
- **Simulated references.** The comparisons for flow MRI, for CT, and for the four values of the perfusion model rest on simulations with the same equations as the networks. The settings of the networks for flow MRI were chosen with the reference. In the ultrasound study, the test heart had the same shape as the training hearts.
- **Medical limits.** We do not hold the guidelines for the pacemaker. The limit of 35% is quoted from a review of 2021. All nine studies in its table selected their patients by it. The newer guidelines ask for a longer activation in the ECG and may contain further conditions.
- **Not treated.** Nuclear imaging, the dose of radiation in CT, networks that measure volumes automatically, and the stiffness of tissue from ultrasound are missing here. For the official clearance of programs for faster MRI we hold no source. We know only that one of them is sold.

**To remember.** The numbers of this lecture describe single programs in single groups. For another program, another scanner, or another disease, the questions carry over and the numbers do not.

Table of evidence

| Result                                              | Source                        | Kind of evidence                                                                               | Cases and check                                                                                             |
|:----------------------------------------------------|:------------------------------|:-----------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------|
| Ejection fraction and scar, shortened MRI           | Wang et al. 2025, preprint    | network against complete recordings of the same scan, thinned afterwards                       | 355 and 26 persons, not stated whether all were separate from the training                                  |
| Heart failure recognised from the ejection fraction | Wang et al. 2025, preprint    | as above                                                                                       | 79 patients and 70 healthy persons, two groups and no limit                                                 |
| Similarity of images at other hospitals             | Wang et al. 2025, preprint    | as above                                                                                       | 321 persons, four centres that were not in the training, one of them with recordings calculated from images |
| Faster cine scan in children and adolescents        | Kochav et al. 2026            | network against a separate usual scan, planned in advance                                      | 50 patients, one hospital                                                                                   |
| Cine scan in one breath-hold                        | Kübler et al. 2026, abstract  | network against a separate usual scan                                                          | 42 persons, one centre                                                                                      |
| The same product in volunteers                      | Ma et al. 2025                | complete recordings, thinned afterwards                                                        | 18 volunteers, function in 6                                                                                |
| Free breathing, scars, blood supply                 | Vornehm et al. 2024, preprint | marks of two readers, no true image                                                            | 27 patients for moving images, 20 for scars, 12 for the blood supply                                        |
| Competition for heart MRI                           | Lyu et al. 2024               | networks against complete recordings                                                           | 300 volunteers, 120 for the test                                                                            |
| Invented structures                                 | review of 2024                | report on a competition with other organs                                                      | no numbers for the heart                                                                                    |
| Flow in brain arteries                              | Odeback et al. 2026, preprint | networks with and without equations against a simulation                                       | vessels of 9 persons                                                                                        |
| Blood supply, four values                           | van Herten et al. 2022        | network against a classical fit, simulated curves                                              | 144 curves                                                                                                  |
| Blood supply in patients                            | van Herten et al. 2022        | network against the judgement of a cardiologist                                                | 8 patients                                                                                                  |
| Blood supply, newer network                         | Tsepas et al. 2026, preprint  | two simulations                                                                                | the same kind of curves, and a simulated heart with motion                                                  |
| Flow in the ventricle                               | Ling et al. 2024              | networks and a classical method against a simulation, in patients against the classical method | 1 simulated heart, 8 recordings of patients                                                                 |
| Flow from CT                                        | Guo et al. 2025, preprint     | two networks against a simulation                                                              | 1 simple vessel                                                                                             |
| Residence time in the left atrium                   | Maidu et al. 2026, preprint   | network and classical method against a simulation                                              | shapes of 6 patients                                                                                        |

**To remember.** Two rows contain a scan that was really faster and compared with a separate examination. All rows about flow rest on simulations or on another calculation.

## Further reading

- Kochav et al. (2026): a clear report on a fast scan in real patients, including the examinations that failed (Kochav et al. 2026).
- Review of networks for faster MRI (2024): the methods in order, with sections on invented structures and on differences between hospitals (Review: deep learning for accelerated MRI reconstruction).
- Wang et al. (2025): the largest database and test for heart MRI, with a list of its own limits (Wang et al. 2025c).
- Ling et al. (2024): a classical method and two kinds of networks on the same data (Ling et al. 2024).
- Odeback et al. (2026): a network with and without the equations of flow (Odeback et al. 2026).
- Related lectures: fm2 §3 for the method of CardioMM, M3 §11 for k-space and coils, M3 §12 for velocity from the phase, M8 §2 for agreement, pn4 for exact constraints, pn5 §2 for what data determine, Lecture 3 §3 for stiffness from the motion of the heart, and Lecture 5 §1 for pressure from velocity.

## References

- Bennett et al. 2021. Septal Flash as a Predictor of Cardiac Resynchronization Therapy Response: A Systematic Review and Meta-Analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC8893106/
- Guglietta et al. 2026. Augmentation of cardiovascular flow measurements with generative diffusion models. https://arxiv.org/abs/2611.27917
- Guo et al. 2025. Computed Tomography (CT)-derived Cardiovascular Flow Estimation Using Physics-Informed Neural Networks Improves with Sinogram-based Training: A Simulation Study. https://arxiv.org/abs/2511.03876
- Kochav et al. 2026. Accelerated cardiac magnetic resonance imaging using deep learning cine imaging: Validation in pediatric patients both with and without congenital heart disease. https://pmc.ncbi.nlm.nih.gov/articles/PMC13850353/
- Kübler et al. 2026 (abstract). Clinical Evaluation of A-LIKNet: Deep Learning-accelerated Single-breath-hold CINE Magnetic Resonance Imaging for Cardiac Function Assessment. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/41105739?resultType=core&format=json
- Ling et al. 2024. Physics-Guided Neural Networks for Intraventricular Vector Flow Mapping. https://imag.umontpellier.fr/~yales2bio/PDF/Ling_2024.pdf
- Lyu et al. 2024. The state-of-the-art in Cardiac MRI Reconstruction: Results of the CMRxRecon Challenge in MICCAI 2023. https://arxiv.org/abs/2404.01082
- Ma et al. 2025. Qualitative and Quantitative Evaluation of a Deep Learning-Based Reconstruction for Accelerated Cardiac Cine Imaging. https://pmc.ncbi.nlm.nih.gov/articles/PMC11939508/
- Maidu et al. 2026 (preprint). Left atrial flow and thrombosis risk from 4D CT contrast dynamics by physics-informed neural network and indicator dilution theory. https://www.biorxiv.org/content/10.64898/2026.03.31.715623.full.pdf
- Odeback et al. 2026. Spectrally optimized implicit neural representations mitigate acquisition-related image quality trade-offs in intracranial 4D Flow MRI. https://arxiv.org/abs/2610.33124
- Peters et al. 2026. Diagnostic performance of a coronary CT angiography-based deep learning model for the prediction of vessel-specific ischemia. https://link.springer.com/content/pdf/10.1007/s00330-025-12048-4.pdf
- Review: deep learning for accelerated MRI reconstruction. Deep learning for accelerated and robust MRI reconstruction. https://pmc.ncbi.nlm.nih.gov/articles/PMC11316714/
- Shone et al. 2023 (IPMI). Proceedings Paper:. https://eprints.whiterose.ac.uk/id/eprint/197135/1/Deep_4DFlow_SR.pdf
- Tsepas et al. 2026. Physics-Informed Implicit Neural Representations for Improved Myocardial Perfusion MRI Quantification. https://arxiv.org/abs/2608.11282
- van Herten et al. 2022. Physics-informed neural networks for myocardial perfusion MRI quantification. https://pmc.ncbi.nlm.nih.gov/articles/PMC9051528/
- Vornehm et al. 2024. Multi-dynamic deep image prior for cardiac MRI. https://arxiv.org/abs/2412.04639
- Wang et al. 2025c. Enabling Ultra-Fast Cardiovascular Imaging Across Heterogeneous Clinical Environments with A Generalist Foundation Model and Multimodal Database. https://arxiv.org/abs/2512.21652
