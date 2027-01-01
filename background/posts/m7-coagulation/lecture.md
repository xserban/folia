# Coagulation and thrombosis

Source: https://xserban.github.io/folia/background/posts/m7-coagulation/ · Version 0.13 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Fogelson and Neeves 2015, 2. PLATELET MARGINATION IN FLOWING BLOOD], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how the body stops a bleeding, how the same process makes a dangerous clot, and how its steps are written as equations. It follows a cut in a finger from the first seconds to the healed vessel. No biology and no biochemistry are needed beforehand.*

## Introduction

A knife slips in the kitchen and cuts a fingertip. The finger bleeds, and after a few minutes the bleeding stops. Under the finger that presses on the cut, the liquid blood has turned into a small solid plug. A healthy person needs no help for this. The blood carries everything that is required, in a form that does nothing until a vessel is opened.

The same ability is a danger. If blood turns solid inside a vessel that nobody has cut, the plug blocks the flow, or a piece of it travels on and blocks a vessel elsewhere. Heart attacks, many strokes, and blocked vessels in the lung arise in this way. A solid plug inside a vessel is called a thrombus, and its formation is thrombosis. The arrest of a bleeding is called haemostasis. Both use the same cells and the same reactions.

This lecture explains these cells and reactions, and it shows how they are written as equations. It is meant for readers who will build models of clotting or judge them, and it assumes neither biology nor biochemistry. The mathematics stays within differential equations of first order. The lectures of the thrombosis series build on it, and links in the text lead to them.

**Running example.** The cut in the fingertip accompanies the whole lecture. It is a simple case, and nearly every mechanism of the lecture takes part in it. Platelets, which are small cells of the blood, stick to the opened wall. A protein in the wall starts a chain of reactions. The chain ends in a burst of one enzyme, and this enzyme makes the fibres that hold the plug together. Then the plug shrinks, and later it is dissolved again. Section 1 then asks what happens if the same steps take place in a vein of the leg, without any cut.

**Outline.** The background introduces the blood, the wall of a vessel, and the names of the clotting factors. Section 1 follows the cut from the first seconds to the healed vessel and compares it with a thrombus. Section 2 explains the chain of reactions, called the cascade, with its two ways to start, its slow beginning and sudden burst, and its brakes. Section 3 writes the reactions as rates and shows how a threshold arises. Section 4 treats the curve by which a laboratory measures the burst. Section 5 asks how platelets hold on while the blood pulls at them. Section 6 describes the fibres, the finished clot, and its shrinking. Section 7 treats the dissolving of a clot, the blood test D-dimer, and the points at which drugs act. Section 8 lists what typical models leave out, and it gives six questions with which a model can be examined.

**To remember.** While reading, note for each mechanism whether a model that you know computes it, replaces it by a fixed number, or omits it. Section 8 returns to this list, and with it you can judge a model that you have not seen before.

## Background: blood, the vessel wall, and the names of the factors

**In short.** Blood is a liquid, the plasma, with red cells and platelets in it. The inner lining of a healthy vessel prevents clotting, and the tissue beneath it starts clotting when blood touches it. The proteins of clotting circulate in an inactive form. They carry Roman numerals, and an added “a” marks the active form. Four of them need vitamin K in order to work, and so do two of the proteins that restrain clotting.

### The parts of blood

The liquid part of blood is the plasma. It is water with salts and proteins, and the proteins of clotting are among them. The red blood cells carry oxygen. Their share of the volume is the haematocrit, and in humans it lies between 0.35 and 0.5 [Fogelson and Neeves 2015, 2. PLATELET MARGINATION IN FLOWING BLOOD]. White blood cells serve the defence against infections. They also influence clots, and this lecture leaves their part out.

The platelets build the plug. A platelet is a small cell without a nucleus. At rest it is a flat disc, about 2 µm wide and 0.5 µm thick [Fogelson and Neeves 2015, 1. INTRODUCTION], and one microlitre of blood holds between 150,000 and 400,000 of them [Fogelson and Neeves 2015, 1. INTRODUCTION]. Inside, it carries small stores, the granules, whose contents it can release. While it is at rest, a platelet does not stick to a healthy vessel.

### The wall of a vessel

The inside of every vessel is lined by a single layer of cells, the endothelium. This lining actively keeps the blood liquid. It carries and releases substances that restrain the platelets, that restrain coagulation, and that help to dissolve fibrin [Palta et al. 2014, PRIMARY HAEMOSTASIS]. The tissue directly beneath it has the opposite effect: it promotes clotting strongly, and it contains collagen and von Willebrand factor [Palta et al. 2014, PRIMARY HAEMOSTASIS].

Two proteins outside the lining matter most. Collagen forms the tough fibres of the wall, and platelets can bind to it. Tissue factor sits in the membranes of cells of the deeper wall and starts the chain of reactions. Blood does not meet it as long as the wall is intact [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)]. A cut therefore gives two signals at the same moment, one to the platelets and one to the chemistry.

**To remember.** If a paper states that clotting “was triggered”, look up which material the blood touched. Collagen acts on platelets, tissue factor acts on the reactions, and an artificial surface acts in a third way (§2). A model that contains only one of these signals cannot be used for the others.

### Enzymes, and proteins that wait

Clotting is a sequence of reactions between proteins, and most of the active ones are enzymes. An enzyme is a protein that speeds up one particular reaction and is not used up by it. Most enzymes of clotting cut other proteins, and each of them cuts only at particular places. Factor XIIIa does the opposite and ties proteins together.

Such enzymes would be dangerous if they were active all the time. The body therefore stores them in an inactive form. An inactive precursor of an enzyme is a zymogen. A cut at the right place makes it active, and then it can cut the next protein. A chain in which each enzyme activates the next one amplifies a signal, because one molecule of enzyme can activate many molecules of the next kind.

The proteins of this chain are the clotting factors. Most of them are zymogens, and a small “a” behind the Roman numeral marks the active form [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)]. Factor X is thus the waiting protein, and factor Xa is the enzyme that is made from it. The numbers follow the order in which the factors were discovered [OpenStax, Anatomy and Physiology 2e, Coagulation, ‘Clotting Factors Involved in Coagulation’] and say nothing about the order in which they act. There is no factor VI, because it turned out to be the same protein as factor V [OpenStax, Anatomy and Physiology 2e, Coagulation, ‘Clotting Factors Involved in Coagulation’].

Four of the substances are usually called by their names [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)]. Many lists count them as the factors I to IV, in the order fibrinogen, prothrombin, tissue factor, and calcium, although the review says that they are given no numerals [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)]. The active form of prothrombin, factor IIa, is called thrombin. It is the most important enzyme of this lecture.

| Factor                                  | Part in the process                                                 |
|:----------------------------------------|:--------------------------------------------------------------------|
| I, fibrinogen (active form: fibrin)     | material of the fibres                                              |
| II, prothrombin (active form: thrombin) | makes fibrin, activates platelets, and speeds up its own production |
| III, tissue factor                      | starts the reactions at an injury                                   |
| IV, calcium                             | attaches factors to a membrane                                      |
| V and VIII                              | helpers, without which two of the enzymes are slow                  |
| VII, IX, X, XI, XII                     | enzymes of the chain                                                |
| XIII                                    | links the finished fibres with each other                           |

### Vitamin K and calcium

The most effective steps of the chain take place on the surface of cells, and calcium attaches the factors there. Several factors can bind calcium only after a chemical change that needs vitamin K [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)]. Without vitamin K the liver makes these proteins in a form that cannot take its place on the membrane. A lack of vitamin K, or a drug such as warfarin that works against it, therefore slows clotting [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)].

The factors concerned are II, VII, IX, and X. Two proteins that restrain clotting, protein C and protein S, belong to the same group (§2). Protein S is described as dependent on vitamin K [Palta et al. 2014, Protein C pathway], and a shortage of both proteins has been observed under warfarin and in vitamin K deficiency [Palta et al. 2014, THROMBOTIC DISORDERS]. The lecture on drug doses of the thrombosis series (**t11**, section 1) names all six with their source. Vitamin K thus serves both sides, the clotting and its restraint.

### Units and a few further words

A receptor is a protein on the surface of a cell that binds one particular partner. The partner is called its ligand. A substance that activates a platelet through a receptor is an agonist.

The amount of a protein is given as a concentration. One mole is about $6 \times 10^{23}$ molecules, and a concentration of one nanomolar, 1 nM, means $10^{-9}$ moles in a litre. The mass of a protein is given in kilodaltons. One kilodalton corresponds to 1,000 grams per mole. A shear rate, written $\dot\gamma$ and measured in s⁻¹, describes how fast the velocity of the blood rises with the distance from the wall. **M5**, section 1, introduces it, together with the shear stress $\tau$, the force of the flow per area. The first lecture of the thrombosis series recalls both (**t1**, Background).

**To remember.** Read an active factor by its “a” before you read a reaction scheme. Xa and X are two species with two concentrations, and a scheme that contains only one symbol for both has left out the step that makes the enzyme.

## 1. From a cut to a healed vessel

**In short.** After a cut the vessel narrows, platelets form a loose plug, and a mesh of fibrin makes the plug firm. The clot then shrinks, and after the repair it is dissolved. The steps overlap, and they last from seconds to hours or longer. A thrombus arises from the same steps without a wound that needs closing. Clots in fast blood tend to contain more platelets, and clots in slow blood more fibrin and red cells, but this is a tendency and not a rule.

### The order of events

**The first minutes.** The knife has opened many small vessels in the fingertip. Four things now happen, partly at the same time.

*The vessel narrows.* The muscle in the wall of an injured vessel contracts strongly [OpenStax, Anatomy and Physiology 2e, Vascular Spasm]. This reduces the loss of blood. It usually lasts up to half an hour and sometimes for hours [OpenStax, Anatomy and Physiology 2e, Vascular Spasm].

*Platelets form a plug.* The cut has exposed collagen. Passing platelets stick to it, change their shape, become sticky, and gather more platelets, with the help of von Willebrand factor from the plasma [OpenStax, Anatomy and Physiology 2e, Formation of the Platelet Plug]. The plug closes a small opening, but it is loose.

*Fibrin makes the plug firm.* Tissue factor from the wall has started the chain of reactions. Its product is fibrin, a protein that forms long fibres. The fibres make a mesh that does not dissolve in blood and that holds platelets and other blood cells [OpenStax, Anatomy and Physiology 2e, Coagulation].

*The clot shrinks.* The platelets in the mesh pull at its fibres and draw the clot together [OpenStax, Anatomy and Physiology 2e, Fibrinolysis]. This presses out a little clear liquid, which is plasma without the clotting factors [OpenStax, Anatomy and Physiology 2e, Fibrinolysis]. The liquid is called serum.

The bleeding has now stopped, and the vessel can heal beneath the clot.

Textbooks count the first three as the steps of haemostasis: narrowing, plug, and coagulation. Coagulation is the name for the chain of reactions together with the formation of fibrin. A last step follows when the vessel has healed. The clot has to be removed so that the blood can flow normally again [OpenStax, Anatomy and Physiology 2e, Fibrinolysis], and an enzyme breaks its fibrin down gradually [OpenStax, Anatomy and Physiology 2e, Fibrinolysis]. This is fibrinolysis, the subject of §7.

Figure 1 shows the four main states of the wound.

**Figure 1.** A platelet plug alone is loose, and the fibrin between the platelets makes it firm. The four drawings show the same opened vessel wall at four moments. First, the blood touches collagen and tissue factor in the wall. Second, platelets cover the opening. Third, fibres of fibrin run between the platelets and hold red cells. Fourth, the platelets have pulled the fibres together, and the clot is smaller and denser. *Simplified:* a drawing that is not to scale. The stages overlap in reality, since fibrin begins to form while platelets are still arriving. The narrowing of the vessel and the flow of the blood are not drawn.

The textbook adds a limit that is easily overlooked: this system copes well with small and simple wounds [OpenStax, Anatomy and Physiology 2e, Learning Objectives]. A large opened artery is beyond it.

**To remember.** Learn the order plug, fibrin, shrinking, dissolving, and treat the steps as overlapping processes. A model that runs them strictly one after the other needs a reason for this choice, because fibrin forms and platelets pull at the same time (§6).

### How long the steps take

The steps last very different times, and the sources give them for very different situations. Figure 2 collects them on one axis. The chain of reactions can start in two ways, which §2 explains. A textbook states that the steps started by tissue factor are finished within seconds [OpenStax, Anatomy and Physiology 2e, Coagulation, ‘Extrinsic Pathway’], and those started by contact with a foreign material such as glass within a few minutes [OpenStax, Anatomy and Physiology 2e, Coagulation, ‘Intrinsic Pathway’]. Both times end where factor X is activated. The thrombin that follows can take longer, and with a small amount of tissue factor it rises and falls over minutes (§4). In blood that flows over a surface with collagen and tissue factor, the experiments look at the fibrin after five minutes [Okorie et al. 2008, Discussion]. The shrinking of a clot takes between 20 and 90 minutes [Pancaldi et al. 2022 (fibrin network modelling review), Table 1]. A fragment that is released when a clot dissolves, D-dimer, disappears from the blood with a half-life of about eight hours [Wauthier et al. 2022, 1. Introduction].

**Figure 2.** The steps last from seconds to hours, so that a method made for one of them rarely covers the others. Each bar shows the time that a source states. A bar that fades to the left has only an upper limit in the source, such as “up to 30 minutes”. The dot marks a half-life. *Simplified:* the times come from separate experiments, in a tube, in a flow chamber, and in the body, and they are not measurements of one wound. The axis is logarithmic, so that each step to the right is a multiple of time.

The range has a practical consequence. A calculation that follows the reactions needs time steps far below a second. Continued over a day, it becomes expensive, and the thrombosis series works out the cost (**t1**, section 5). Most models therefore cover one part of the axis.

**To remember.** Find out for every model of clotting which span of time it computes, and compare it with the span of the question. A model of the first ten minutes does not compute whether a clot is still there on the next day. It bears on that question only through whether a clot forms at all and how much thrombin was present while the mesh formed, which affects how fast the clot dissolves (§6).

### The same steps without a wound

A thrombus can form in a vessel that is intact or only slightly damaged [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting]. In a large vessel it usually sits on the wall and narrows the channel [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting], and in a small vessel it can close the channel completely [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting]. A part can also break off. A piece of a thrombus that travels with the blood is an embolus [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting]. It stops where the vessels become too narrow for it. In this way a clot from a deep vein of the leg, a deep vein thrombosis, can block a vessel in the lung, which is called pulmonary embolism. The two together are called venous thromboembolism. In the brain an embolus can cause a stroke, and in the heart a heart attack [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting]. The word embolus thus describes a clot by its movement and not by its composition.

What makes a thrombus likely? For slow blood the classical answer is Virchow’s triad, named after a pathologist of the nineteenth century. It consists of a damaged wall, blood that stands still or nearly so, and blood that clots more readily than usual [Tuna et al. 2024, 1. Introduction]. For fast blood, as in a narrowed artery or a pump, a review sets a second triad beside it: the long protein von Willebrand factor, a high shear rate, and a surface to which it can bind [Tuna et al. 2024, 1. Introduction]. The two lists differ because platelets are held by different molecules in slow and in fast blood (§5).

For a model, the parts of the two triads belong to three kinds of input. Slow or fast blood is a matter of the calculated flow. Damage and surface are conditions at the wall. The readiness of the blood to clot is given by concentrations and rate constants. This assignment is ours, and it helps to see which kind of input a model has left at a standard value.

**To remember.** Ask of a model of thrombosis which part of the triad varies between its patients. If only the vessel shape comes from the patient, and the blood and the wall have the same values for everybody, then the model can explain differences between shapes and no others.

### What a clot consists of

Clots in veins are often called red and clots in arteries white. The reason is their composition. A review of clotting in flow describes clots of slow venous blood as mainly fibrin with trapped red cells, and clots of fast arterial blood as mainly platelets [Fogelson and Neeves 2015, 1. INTRODUCTION]. A second review connects the difference with the cause. In arteries, the usual start is a deposit in the wall that breaks open [Memtsas et al. 2021, 1. Introduction], so that tissue factor and collagen meet fast blood. In veins, the likely start is a lining that is intact but works poorly, together with slow blood that clots readily [Memtsas et al. 2021, 1. Introduction].

Both reviews describe what is common, and neither gives a measured share of platelets for a given shear rate. The thrombosis series compares several sources on this point (**t1**, section 1) and finds that they disagree about ordinary arteries. We treat the statement as a tendency. The words “arterial” and “venous” name a vessel, and the speed of the blood at the site can differ much within the same vessel.

**To remember.** Take the composition of a clot as an expectation that needs a check. For a model, the shear rate at the site says more than the name of the vessel, because it decides which bonds can hold a platelet (§5).

Clots in veins, in arteries, and on devices

Three places of clotting return in the thrombosis lectures, and they differ in the start, the speed of the blood, and the open questions.

**Veins.** Thrombi in veins, for example deep in the leg, consist largely of fibrin and trapped red cells and can slowly reach a length of several centimetres [Fogelson and Neeves 2015, 1. INTRODUCTION]. How they begin is not clear. Slow blood behind the valves may act together with a lining that is irritated by a lack of oxygen or by inflammation [Fogelson and Neeves 2015, 1. INTRODUCTION]. The thrombosis series treats models for this case (**t6**, section 6), and also the left atrial appendage, a pouch of the heart in which blood moves slowly.

**Arteries.** A deposit in the wall, a plaque, breaks open and exposes collagen and tissue factor to fast blood. The flow then dilutes the enzymes and pulls at the platelets at the same time. The thrombosis series follows one narrowed artery (**t1**, sections 2 and 3).

**Devices.** Artificial heart valves, blood pumps, and oxygenators have surfaces that are foreign to the blood. No tissue factor is needed there, because a foreign surface activates factor XII (§2). In devices with a low shear rate, such as oxygenators and catheters, fibrin appears to dominate the clotting, and platelets play a secondary role [Méndez Rojano et al. 2022 (fibrin-enhanced device thrombosis model, PLoS Comput Biol), Abstract]. A lecture of its own treats devices (**t7**).

**To remember.** State the place first: vein, artery, or device. It determines how clotting starts and how fast the blood is, and a model that was tested in one of the three has not been tested for the other two.

## 2. The cascade

**In short.** The cascade is a chain of enzymes that ends in thrombin and fibrin. It can be started by tissue factor at an injury or by contact with a foreign surface. In a wound, tissue factor first produces only a trace of thrombin. This trace activates platelets and the helpers of two enzymes, and then thrombin is produced in a burst. Three brakes restrain the chain: one blocks the start, one catches enzymes in the plasma, and one is switched on by thrombin itself on the healthy lining. Routine clotting tests see the end of the slow phase and little of what follows.

The number of names makes the cascade look harder than it is. It has one product, thrombin, two ways to begin, two places where the speed arises, and three brakes. Figure 3 shows them together, and the text goes through them in this order.

### Two enzymes with helpers, on a membrane

Most enzymes of the cascade are slow when they float alone in the plasma. They become fast when three conditions are met: a helper protein is bound, calcium is present, and the pair sits on a membrane. A helper that makes an enzyme fast and is not an enzyme itself is a cofactor. Factors V and VIII, in their active forms, are the two cofactors of the later chain.

Two such pairs do most of the work.

- Tenase activates factor X (ten). It consists of the enzyme IXa and the cofactor VIIIa on a membrane [Palta et al. 2014, Intrinsic pathway].
- Prothrombinase makes thrombin from prothrombin. It consists of the enzyme Xa and the cofactor Va, with calcium, on a membrane [Palta et al. 2014, Common pathway].

Where the enzymes IXa and Xa come from is the subject of the next two parts. The membrane is supplied mainly by activated platelets (§5). In this way the platelets determine where thrombin is made. An enzyme on a platelet stays at the wound, whereas an enzyme in the plasma is carried away by the flow.

How much a cofactor can achieve is known for the first enzyme of the chain. Tissue factor is itself a cofactor, and its enzyme is factor VIIa. In a membrane, tissue factor makes the activation of factor X by VIIa about 100,000 times as fast [Okorie et al. 2008, Introduction].

**To remember.** Check whether a model of the cascade contains the surface on which its enzymes work. Without it, the number of platelets cannot influence the production of thrombin, and the effect of the surface is hidden in a rate constant that was adjusted to one experiment.

### Two ways to start

The cascade has two starts, which older books call the extrinsic and the intrinsic pathway. Both lead to factor Xa, and from there on they share one common path: Xa with Va makes thrombin, and thrombin makes fibrin.

The extrinsic pathway is the start at an injury. Tissue factor from the wall binds factor VIIa, of which a little is present in the blood, about 1% of all factor VII [Okorie et al. 2008, Introduction]. The pair activates factor X, and also factor IX.

The intrinsic pathway needs nothing from the wall. It usually begins when factor XII touches a foreign material, for example the glass of a test tube [OpenStax, Anatomy and Physiology 2e, Coagulation, ‘Intrinsic Pathway’]. Then XIIa activates XI, XIa activates IX, and tenase activates X. It is also called contact activation. In medicine the foreign material is often a device.

Which of the two matters in a wound? Two observations give the answer. Persons without factor XII do not bleed more than others [Palta et al. 2014, COAGULATION CASCADE], so the contact start is not needed there. Persons without factor VIII or IX, however, have haemophilia, and they bleed even from small wounds [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting]. Both factors belong to the intrinsic pathway. If the start by tissue factor led straight to enough thrombin, their absence would do no harm. The picture of two separate pathways cannot explain this [Palta et al. 2014, COAGULATION CASCADE]. The next part gives the explanation that is accepted today.

**To remember.** Match the start in a model to its use. A wound or a broken plaque starts through tissue factor, and a device starts through factor XII. A model with the wrong start can still be adjusted to a clotting time, but it will react wrongly to a change of the material that the blood touches.

### A slow start and a burst

The current picture, the cell-based model, describes what happens at a wound in three phases. The membranes of cells take a leading part in it.

**Initiation.** Tissue factor and VIIa activate some factor X and some factor IX [Palta et al. 2014, Initiation]. The Xa makes a trace of thrombin. This production is weak, and it can be stopped by the first brake [Palta et al. 2014, Initiation].

**Amplification.** The trace is too small to make much fibrin, but it prepares the burst. It activates the cofactors V and VIII, factor XI, and platelets [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS]. The platelets react through two receptors, called PAR1 and PAR4 [Litvinov and Weisel 2023, Blood Composition Affects Clot Contraction], which belong to the protease-activated receptors. Now the cofactors are ready, and there is a surface for them.

**Propagation.** Tenase and prothrombinase assemble on the activated platelets. Together they produce thrombin in large amounts [Palta et al. 2014, Propagation]. This sudden production is the thrombin burst, and with it the formation of fibrin sets in [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS].

Now haemophilia can be understood. The factor IXa made at the start needs factor VIII to form tenase, and tenase is what supplies the Xa for the burst. Without VIII or IX, initiation still works, but the burst is lacking.

The burst comes from feedback. Thrombin activates V, VIII, XI, and platelets, and each of these leads to more thrombin. In Figure 3 these are the four positive loops. A chain without loops would only pass a signal on, enlarged by a fixed factor. With loops, a small amount can grow by itself. The same loops explain why there is a threshold, which §3 derives.

**The amount at the wall.** Is a tiny scratch enough to start the cascade? Okorie and colleagues tested this with human blood that flowed over spots of collagen with tissue factor, while the contact start was blocked. Between about 2 and 25 molecules of tissue factor per square micrometre, the fibrin after five minutes went from almost none to the maximum [Okorie et al. 2008, Surface TF titration]. Half of the maximum needed 3.6 molecules at a wall shear rate of 100 s⁻¹, 8.4 at 500 s⁻¹, and 10.2 at 1,000 s⁻¹ [Okorie et al. 2008, Abstract]. The faster the blood, the more tissue factor is necessary, because the flow carries the first enzymes away. A review suggests a benefit of such thresholds: vessel walls are probably always slightly damaged somewhere, and only a larger or deeper injury starts coagulation [Fogelson and Neeves 2015, 5.1. Mass Transfer Regulation of Surface Coagulation Reactions and Fibrin Polymerization]. The cut in the finger is such an injury.

**To remember.** Separate the start of the process from its amount. The start depends on tissue factor and the first brake, and the amount of thrombin depends on the loops and the platelets. A drug, a disease, or an error of a model can change one of them and leave the other as it was.

### Three brakes

Without brakes, the feedback would turn the whole blood solid. The brakes differ in the place where they act.

**At the start.** Tissue factor pathway inhibitor, TFPI, blocks the pair of tissue factor and VIIa [Palta et al. 2014, Tissue factor plasminogen inhibitor]. Initiation therefore ends soon, and the burst depends on tenase.

**In the plasma.** Antithrombin circulates everywhere. It binds thrombin and the factors IXa, Xa, XIa, and XIIa and makes them inactive [Palta et al. 2014, Antithrombin], and one molecule of it is used for each molecule of enzyme [Palta et al. 2014, Antithrombin]. Heparin makes antithrombin more active [Palta et al. 2014, Antithrombin], and this is how the drug heparin works. A related molecule on the healthy lining has the same effect [Palta et al. 2014, Antithrombin]. A review describes antithrombin as a collector: it does not enter the clot, but it catches the enzymes that escape from it [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS].

**On the healthy lining.** The third brake is the protein C pathway, and thrombin itself switches it on. The lining carries a receptor called thrombomodulin. Thrombin that is bound to it can hardly cut fibrinogen or activate platelets any more [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS], and its specificity for protein C, that is its preference for this partner, rises more than a thousandfold [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS]. Activated protein C, with protein S as its helper, makes the cofactors Va and VIIIa inactive [Palta et al. 2014, Protein C pathway]. Both fast enzymes then lose their helpers.

The third brake makes the effect of thrombin depend on the place. In the wound, where the lining is missing, thrombin drives its own production. A few micrometres further, on the healthy lining, it drives the brake. How much this brake can do for the clot itself is disputed. In flowing blood, activated protein C is probably made downstream, so that its effect on the growth of the clot is questionable, and it may mainly remove what the flow has carried away [Fogelson and Neeves 2015, 5.1. Mass Transfer Regulation of Surface Coagulation Reactions and Fibrin Polymerization]. Depasse and colleagues write, by contrast, that it enters the forming clot [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS].

The flow is a further restraint, although it is no inhibitor. It thins out the enzymes, and it also brings new precursors. At wall shear rates below 600 s⁻¹, the production of Xa by tissue factor and VIIa rises with the flow, because the supply of factor X limits it [Fogelson and Neeves 2015, 5.1. Mass Transfer Regulation of Surface Coagulation Reactions and Fibrin Polymerization]. Flow can thus promote the first step and hinder the later ones.

**Figure 3.** Thrombin acts back on the chain that produces it, and three brakes act at different places. The solid arrows show which factor activates which. The dashed arrows from thrombin are the positive loops. The boxes with a red frame are the brakes, and their lines end at what they stop. *Try:* choose one part of the network and see it highlighted, first the start at a wound, then the loops, and then each brake. *Simplified:* the map shows who acts on whom, without rates and amounts. Calcium and the parts of contact activation before factor XII are not drawn.

**To remember.** List the brakes in a model before you believe its amount of thrombin. If the protein C pathway is missing, a model cannot show a difference between wound and healthy lining in this respect. If antithrombin is missing, enzymes that leave the clot stay active for as long as the calculation runs.

The clotting times PT, INR, and aPTT

Two routine tests measure how long a sample of plasma takes to clot after a starter has been added, and each of them covers a part of the cascade.

The prothrombin time, PT, uses tissue factor as the starter. It covers the extrinsic start and the common path. The INR is a normalised form of it, which makes results from different laboratories comparable. The activated partial thromboplastin time, aPTT, starts through contact activation and covers the intrinsic pathway and the common path. For this reason the aPTT is usually prolonged in haemophilia A, where factor VIII is low [Depasse et al. 2021, DISCUSSION]. The two old pathways have survived in these tests. A review calls the classical scheme a reasonable model of the tests in a tube [Palta et al. 2014, COAGULATION CASCADE] and prefers the three phases for the body.

The tests have two limits that matter for models. They stop when the first fibrin appears, and by then about 5% of all the thrombin has been formed [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS]. And both are insensitive to defects of the natural brakes [Depasse et al. 2021, DISCUSSION].

For which drug the aPTT is the usual test is stated in none of the texts held for this lecture. The thrombosis series treats the INR under warfarin (**t11**, Background).

**To remember.** Treat a clotting time as the duration of initiation in a tube. A model that reproduces clotting times has been tested on the first few percent of the thrombin, and its burst and its brakes are still untested.

## 3. Reactions written as rates

**In short.** A reaction scheme becomes a set of differential equations, one for each substance. The simplest law makes the rate proportional to the concentrations of the partners. Enzyme steps are often written in the shorter Michaelis-Menten form, which is accurate if the concentration of the enzyme is small compared with the Michaelis constant. A production that rises faster than in proportion, together with a loss, creates a threshold. Below it a small amount of thrombin disappears, and above it the amount grows by itself. A loss that saturates can create a threshold too. Removal by the flow raises the threshold.

The arrows of Figure 3 say who acts on whom. A model needs more: how fast each arrow works at a given concentration. This section builds up the usual laws from the simplest one, applies them to the last step of the cascade, and ends with the feedback.

### Mass action

Two molecules can react only if they meet. If the concentration of one of them is doubled, meetings become twice as frequent. The law of mass action therefore sets the rate of a reaction $A + B \to C$ to

$$
\text{rate} = k\,[A]\,[B],
$$

where the brackets stand for concentrations and $k$ is the rate constant. The rate has the unit concentration per time, so $k$ here has the unit $\mathrm{M^{-1}\,s^{-1}}$, with M for moles per litre. If a single molecule falls apart, the rate is $k\,[A]$, and $k$ has the unit $\mathrm{s^{-1}}$. The unit of a constant thus shows how many partners the authors had in mind.

For every substance one then adds up what the reactions produce and what they consume. The rate of change of an amount equals the sum of the rates of all events in which it takes part, including transport [Leiderman et al. 2021, How Is the Model Built?]. This gives one ordinary differential equation for each substance. One published model of clotting under flow has 86 such equations and computes 20 minutes of clotting within seconds on an ordinary computer [Leiderman et al. 2021, How Is the Model Built?].

Rate constants of clotting differ by many powers of ten. Such a system is called stiff, and simple methods then need very small time steps. **M2**, section 5, explains why, and the thrombosis series shows the consequence with an example (**t1**, section 5).

**To remember.** Check the units of the rate constants first. In a law of mass action, a constant in $\mathrm{s^{-1}}$ for a step that needs two partners means that the concentration of one partner has been fixed and hidden in the constant, and the model is valid only as long as this concentration does not change. A $k_{cat}$ carries the same unit for a different reason, since it counts the conversions of one occupied enzyme, and the partner stands in $K_M + S$.

### The Michaelis-Menten form

An enzyme first binds its partner, the substrate, and then releases the product. With enzyme $E$, substrate $S$, the complex $C$ of both, and product $P$, the scheme is

$$
E + S \underset{k_{-1}}{\overset{k_1}{\rightleftharpoons}} C \xrightarrow{\;k_{cat}\;} E + P .
$$

The complex is the reason why an enzyme can be saturated. If there is little substrate, the enzyme mostly waits, and twice as much substrate gives twice the rate. If there is much substrate, nearly all enzyme molecules are occupied, and more substrate changes little. The usual formula for this behaviour is Michaelis-Menten kinetics:

$$
\text{rate} = \frac{k_{cat}\,E_0\,S}{K_M + S}, \qquad K_M = \frac{k_{-1} + k_{cat}}{k_1}.
$$

Here $E_0$ is the total amount of enzyme. The constant $k_{cat}$ is the number of substrate molecules that one occupied enzyme molecule converts per second. The Michaelis constant $K_M$ is the concentration of substrate at which the rate reaches half of its maximum. Far below $K_M$ the formula turns into mass action with the constant $k_{cat}/K_M$.

The formula is an approximation. It assumes that the complex adjusts quickly to the present amount of substrate, so that its own equation can be left out. This step is the quasi-steady-state approximation. It is often justified by saying that there is much less enzyme than substrate. A sufficient condition with a proof is another one: the enzyme has to be small compared with the Michaelis constant [Srivastava et al. 2025, Section 2.3 The Open Problem: Identifying the Predominant Reduction]. The box at the end of this section tests it.

**To remember.** Compare the concentration of the enzyme with the $K_M$ of the step in question wherever a model uses the Michaelis-Menten form. For thrombin on fibrinogen the margin is wide, because $K_M$ is 3,160 nM, whereas a step whose $K_M$ is of the order of the enzyme loses the condition as soon as the enzyme accumulates near a clot.

### From fibrinogen to fibrin, in numbers

The last step of the cascade is a good exercise, because it uses one enzyme, thrombin, and one substrate, fibrinogen.

**How fast can the mesh form?** Suppose that the burst has raised the thrombin at the cut to 10 nM and that it stays there. We take the constants of a published model of a clot in a leg vein (**t6**, section 6). It describes the step from fibrinogen to fibrin by the Michaelis-Menten form [Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model), Section 2.1 Model Development Methods, ‘2.1.2 Biochemical Reactions’] with 3,540 per minute for $k_{cat}$, which is 59 per second [Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model), Section 2.1 Model Development Methods, ‘2.1.2 Biochemical Reactions’], 3,160 nM for $K_M$ [Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model), Section 2.1 Model Development Methods, ‘2.1.2 Biochemical Reactions’], and 7,000 nM for fibrinogen at the inlet [Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model), Section 2.2 Model Development and Implementation, ‘2.2.4 Patient-Specific Model’]. They are the settings of one model and stand here as an example. The enzyme is about 300 times smaller than $K_M$, and the Michaelis-Menten form can be used. The enzyme works at 69% of its maximum, and about 400 nM of fibrin form per second . In three models of that paper, the clot begins where the fibrin reaches 1,000 nM [Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model), Section 2.2 Model Development and Implementation, ‘2.2.2 Three-Dimensional Model’]. At the rate above, this amount is reached after about two and a half seconds.

> **Calculation.** Rate of fibrin formation at 10 nM thrombin: Enzyme against K_M: 10 ÷ 3,160 = 0.003; Share of the maximum: 7,000 ÷ (3,160 + 7,000) = 0.689; Rate: 59 per second × 10 nM × 0.689 = 406.5 nM per second; Time for 1,000 nM at this rate: 1,000 ÷ 406.5 = 2.46 s

Is the assumed fibrinogen realistic? It can be converted into a mass. Fibrinogen has a molecular mass of 340 kilodaltons [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)], so that 7,000 nM are about 2.4 grams per litre . In plasma, 1.5 to 3.0 grams per litre are found [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin], and the assumption lies within this range.

> **Calculation.** Fibrinogen as a mass: 7,000 nM = 7.0 × 10⁻⁶ mol per litre; 7.0 × 10⁻⁶ mol/L × 340,000 g/mol = 2.38 g/L

The fibrinogen is used up on the way, and the rate falls. If this is taken into account, the time to 1,000 nM changes only from 2.46 to 2.52 seconds, because only a seventh of the fibrinogen has been converted by then . The conversion of nearly all of it takes about a minute. Fibrin thus continues to form long after the first fibres have appeared.

> **Calculation.** The same step while the fibrinogen is used up: With S for fibrinogen, separating the variables gives K_M ln(S₀ ÷ S) + S₀ − S = k_cat × thrombin × t; Until 1,000 nM are converted: (3,160 × ln(7,000 ÷ 6,000) + 1,000) ÷ 590 = 2.52 s; Until 1 nM is left: 59.3 s; With 5 nM thrombin 5.04 s, with 20 nM 1.26 s

Half the thrombin doubles these times, and twice the thrombin halves them. The time from thrombin to fibrin is therefore short in comparison with the time that the cascade needs to produce the thrombin. In a test tube, where nothing has to be transported, the wait lies in the initiation.

**To remember.** Estimate the time of a single step by hand before you trust a simulation of all steps. If the last step takes seconds and the simulated clot takes minutes, the slow part lies further up in the cascade or in the transport of the substances. Estimate the time of the transport as well before you change a rate constant.

### Feedback and the threshold

Why does a tiny injury cause nothing and a larger one a burst? The smallest model that shows it has one variable, the level of thrombin. We call it $u$, because $T$ is needed for the temperature in §5 and for a span of time in the thrombosis lectures. The model is ours. It measures $u$ in multiples of the level at which the production reaches half of its ceiling, because the pattern matters here and not the amount:

$$
\frac{\mathrm{d}u}{\mathrm{d}t} = \underbrace{\frac{a\,u^{2}}{1+u^{2}}}_{\text{production}} - \underbrace{k\,u}_{\text{loss}}, \qquad k = k_i + k_{out}.
$$

The production stands for the four loops of §2. It uses a Hill function with the exponent 2: a small amount of thrombin has very little effect, a medium amount has much, and at large amounts the production reaches a ceiling. The exponent expresses that several things have to come together, for example an activated cofactor and an activated platelet. The loss has two parts. The brakes remove thrombin at the rate $k_i$, and the flow carries it away at the rate $k_{out}$, which is called washout. We set $a = 1$ and $k_i = 0.4$ per second.

What happens depends on which of the two terms is larger. For very small $u$, the production grows with the square of $u$ and is therefore smaller than the loss. The thrombin disappears. At $u = 0.5$ both terms are equal. Above this level the production wins, and $u$ rises by itself until the two terms meet again at $u = 2$ . The level 0.5 is a threshold. A start at 0.49 dies out, and a start at 0.51 ends in a burst. Figure 4 shows both.

> **Calculation.** Levels at which production and loss are equal: u² ÷ (1 + u²) = k u, so u = 0 or k u² − u + k = 0; k = 0.4 per second: u = 0.5 and u = 2.0; k = 0.45 per second, with washout: u = 0.627 and u = 1.60; The two solutions meet at k = 0.5 per second, u = 1

**Figure 4.** A small difference at the start decides between no clot and a burst, and washout moves the border. In the first drawing, thrombin grows wherever the production lies above the loss. The open circle marks the threshold, and the filled circle marks the high level. The second drawing shows two starts, one slightly below and one slightly above the threshold. *Try:* increase the washout. The loss becomes steeper, and the threshold moves up until it meets the high level. Beyond this point no start leads to a burst. *Simplified:* one variable instead of dozens, with rates chosen by us, a store of prothrombin that never runs out, and brakes that are never used up. The level has no unit.

Three lessons can be transferred to larger models.

**Washout raises the threshold.** With an additional loss of 0.05 per second, the threshold rises from 0.5 to 0.63, and a start at 0.51 now dies out. This is the pattern of the experiment in §2, where faster blood needed more tissue factor. At a total loss of 0.5 per second, the threshold and the high level meet, and above it no burst is possible. A point at which two such levels merge and vanish is called a saddle-node bifurcation. The ratio $a/k_{out}$ compares the speed of the reaction with the speed of the transport. Such a ratio is called a Damköhler number, and here, with a washout of 0.05, it is 20. **M5**, section 10, forms the same number as the rate of the reaction times the time that the blood stays, which is $1/k_{out}$ here.

**A curve in one of the two terms is necessary.** If both the production and the loss rose in proportion to $u$ at small levels, then either every trace of thrombin would grow or none would. A threshold needs the production to overtake the loss somewhere above zero. A production that rises faster than in proportion can do this, and so can a loss that saturates, for example because antithrombin is used up. Whether the crossing exists depends on the rates, as the first lesson shows. With a production of $0.5\,u$ and a loss of $u/(1+u)$, the threshold lies at $u = 1$ . Our model uses the first way.

> **Calculation.** A threshold from a loss that saturates: Production 0.5 u, loss u ÷ (1 + u); Equal where 0.5 = 1 ÷ (1 + u), so u = 1; At u = 0.9: 0.45 against 0.474, the level falls; At u = 1.1: 0.55 against 0.524, the level rises

**A lasting supply also has a threshold.** At an injury, tissue factor delivers new thrombin all the time. If a constant supply is added to the equation, the low level survives only up to a supply of about 0.04, and above it the burst starts from zero . The measured threshold in tissue factor is of this second kind.

> **Calculation.** A constant supply s added to the feedback model: du/dt = s + u² ÷ (1 + u²) − 0.4 u; The low level exists as long as s is below the largest value of 0.4 u − u² ÷ (1 + u²) between 0 and 0.5; This value is 0.0418 per second

The model has one obvious fault. Its high level lasts for ever, whereas real thrombin is made from a store of prothrombin that runs out. If the store is added and the start lies clearly above the threshold, the level rises, reaches a peak, and falls . A start just above the threshold does not burst with this store, because the store drains while the level creeps up . The laboratory measures the same rise, peak, and fall (§4), and before them a lag, which this model does not contain.

> **Calculation.** The feedback model with a limited store: Production multiplied by the share of prothrombin that is left; Store 20 units, start at u = 1, loss 0.4 per second; Peak u = 1.34 after 6.0 s, then a fall to zero

> **Calculation.** A start just above the threshold with a limited store: Same model, store 20, loss 0.4 per second; Start at u = 0.51: peak u = 0.512 after 1.3 s, then a fall to zero; Start at u = 0.6: peak u = 0.893 after 11.7 s

**To remember.** If a model reports that a clot forms or does not form, ask how far the case lies from the threshold and what sets the loss. Close to the threshold, a small error of the washout or of the stimulus reverses the answer. Repeat the calculation with slightly changed values, and do not rely on a single run.

#### Derivation of the Michaelis-Menten form (research level)

With $C$ for the complex, the free enzyme is $E_0 - C$, because enzyme is neither made nor lost. Mass action gives

$$
\dot S = -k_1 (E_0 - C) S + k_{-1} C, \qquad
\dot C = k_1 (E_0 - C) S - (k_{-1} + k_{cat})\, C, \qquad
\dot P = k_{cat}\, C .
$$

If the complex adjusts quickly, its rate of change is small compared with the two terms that make it up. Setting $\dot C = 0$ gives $k_1 (E_0 - C) S = (k_{-1} + k_{cat}) C$, and solved for the complex

$$
C = \frac{E_0\,S}{K_M + S} .
$$

The product then appears at the rate $k_{cat} C$, which is the Michaelis-Menten form. In the reduced model the substrate disappears at the same rate, although in the full model a part of it is bound in the complex. The error of the reduction is largest while the complex is being filled at the beginning, or as long as the complex holds a noticeable share of the substrate.

For a whole network the same bookkeeping is written with a table of numbers. If $c_i$ is the concentration of substance $i$ and reaction $r$ has the rate $v_r$, then

$$
\frac{\mathrm{d}c_i}{\mathrm{d}t} = \sum_r \nu_{ir}\, v_r , \qquad v_r = k_r \prod_j c_j^{\,m_{jr}} .
$$

The number $\nu_{ir}$ tells how many molecules of $i$ the reaction $r$ makes, and it is negative if the reaction uses them. The exponent $m_{jr}$ tells how many molecules of $j$ take part. A mass-action model of any size consists of this table, the constants $k_r$, and the concentrations at the start.

**To remember.** Write down the full equations before you use a reduced one. The step from three equations to one shows what was given up, here the substrate that is bound to the enzyme, and it shows which conserved amount must be large or small for this loss to be harmless.

A test of the condition for the Michaelis-Menten form

A small constructed example shows how the error depends on the amount of enzyme, and why an accurate formula can still describe the wrong mechanism.

All rate constants are 1, and the substrate starts at 2, so that $K_M$ is 2 as well. The full equations and the reduced one start from the same substrate. With half as much enzyme as substrate, the largest difference between the two curves of the substrate is 13.5% of the starting amount. With one hundredth of a unit of enzyme, it is about 0.2% .

> **Calculation.** Error of the Michaelis-Menten form: k₁ = k₋₁ = k_cat = 1, substrate 2 at the start, K_M = 2; Enzyme 1, half of K_M: largest difference of the substrate 13.5% of its start; Enzyme 0.01, a two-hundredth of K_M: 0.19%

Accuracy is not everything. Other reductions of the same scheme exist, and in some cases they fit better. A small ratio of enzyme to Michaelis constant alone does not guarantee that the usual reduction is the best one [Srivastava et al. 2025, Section 2.3 The Open Problem: Identifying the Predominant Reduction]. The authors find that the enzyme should also be small compared with $k_{cat}/k_1$, the Van Slyke-Cullen constant [Srivastava et al. 2025, Section 6 Discussion]. In our example this constant is 1. The larger amount of enzyme violates the condition, and the smaller one meets it.

**To remember.** Report the ratio of enzyme to $K_M$ together with a fitted Michaelis-Menten constant. If the ratio is not small, the fitted number describes the curve of one experiment and is not the constant of the reaction.

## 4. The thrombin generation curve

**In short.** A laboratory can follow the burst itself. It adds a little tissue factor to plasma and records the active thrombin over time. The curve waits, rises, reaches a peak, and falls again. It is described by the lag time, the time to the peak, the height of the peak, and the area under the curve. The first three do not determine the area, so a model that was adjusted to them can still be wrong about the total. The test is made in a tube, without flow and without a vessel wall.

### How the curve is measured

A clotting time ends when the first fibrin appears. The thrombin generation assay continues. Small amounts of tissue factor and phospholipids are added to the plasma, and a substance that thrombin cuts produces a signal that is recorded continuously [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS]. The signal is a colour or a fluorescence. It grows as long as thrombin is active, and its rate of growth shows how much is active at the moment. A comparison with a known amount of thrombin turns the signal into a concentration in nanomolar [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS]. The version that this review follows is the calibrated automated thrombogram, which appeared in this fluorescent form in 2003 [Depasse et al. 2021, Substrate].

### The parts of the curve

The curve shows the phases of §2 one after the other. At first almost nothing is seen, because the cascade is in its initiation. Then prothrombin is converted faster than thrombin is removed [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS], and the curve rises. In the end the inhibitors remove thrombin faster than it is made [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS], and the curve falls to zero. The toy model of §3 with its limited store has the rise, the peak, and the fall. It lacks the lag, because its starting level is given and the initiation is left out.

Laboratories summarise the curve by a few numbers.

| Number                             | What it is                                  | What it tells                            |
|:-----------------------------------|:--------------------------------------------|:-----------------------------------------|
| Lag time                           | time until thrombin first appears           | length of the initiation                 |
| Time to peak                       | time until the highest value                | initiation and rise together             |
| Peak                               | highest concentration                       | strength of the burst against the brakes |
| Velocity index                     | slope between lag time and peak             | speed of the propagation                 |
| Endogenous thrombin potential, ETP | area under the curve                        | total activity of thrombin over time     |
| Start tail                         | time at which all the thrombin is inhibited | end of the process                       |

The definitions follow the review by Depasse and colleagues, which defines the lag time from the start of the reaction to the first thrombin [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS] and the ETP as the area under the curve [Depasse et al. 2021, BIOCHEMISTRY OF THROMBIN GENERATION ASSAYS]. The last column is our reading.

**To remember.** Match the number to the question. The lag time answers when the burst begins, and the peak and the area answer how strong it is. A drug or a disease can change one of them and leave the others almost as they were.

### What the numbers leave open

Lag time, peak, and time to peak are often used as input of a learned model or as target of a fit. They describe the left part of the curve, up to its top. The right part, the fall, can still differ.

Figure 5 shows this with a constructed curve. For times $t$ after the lag time $t_{lag}$ it is

$$
c(t) = c_{peak}\; x^{m}\, e^{\,m(1-x)}, \qquad x = \frac{t - t_{lag}}{t_{peak} - t_{lag}} .
$$

The three numbers $t_{lag}$, $t_{peak}$, and $c_{peak}$ have their usual meaning, and $m$ controls the shape. A small $m$ gives a slow fall. With a lag of 4 minutes and a peak of 100 nM at 8 minutes, the area is about 600 nM·min for $m = 3$ and about 860 nM·min for $m = 1.5$ . Two samples with the same three numbers can thus differ by almost half in their total thrombin.

> **Calculation.** Area under the constructed thrombin curve: Area = c_peak × (t_peak − t_lag) × e^m × Γ(m + 1) ÷ m^(m + 1); m = 3: 595 nM·min; m = 1.5: 865 nM·min, 45% more

**Figure 5.** Two curves can agree in lag time, time to peak, and height, and still contain different total amounts of thrombin activity. The grey curve stays fixed. The coloured curve has the same three numbers, and its shaded area is the endogenous thrombin potential. *Try:* change the shape and follow the area, while the lag time and the peak stay where they are. *Simplified:* both curves come from a formula of ours and not from blood. The shape number has no biological meaning.

For a model of reactions the consequence reaches further. Such a model has dozens of rate constants, and one curve cannot fix them all. Several sets of constants then reproduce the same curve and differ in their prediction for another sample. The constants are not identifiable from this measurement (**M4**, section 11). The thrombosis series discusses a learned model that takes these numbers as its input (**t2**, section 3).

**To remember.** Ask for the whole curve or at least for its area when a model was adjusted to thrombin generation. A fit to lag time and peak alone leaves the fall of the curve open, and the fall is where the inhibitors act.

### From the tube to the vessel

The assay is closer to the body than a clotting time, but it lacks three things of a wound. Nothing flows, so no enzyme is carried away. There is no healthy lining, and therefore little protein C is activated unless thrombomodulin is added to the sample [Depasse et al. 2021, Trigger/Reagent]. And the membrane surface comes from the added phospholipids, so that the platelets of the patient do not show their effect in a sample of plasma. A peak in the assay is thus a property of the plasma. The amount of thrombin at a real injury also depends on the flow and the surface.

**To remember.** Use a thrombin generation curve to test the reactions of a model with the flow switched off. For the washout and the brakes on the vessel wall another experiment is needed, one in which blood flows over a surface.

## 5. How platelets hold on in flowing blood

**In short.** A platelet that passes a wound has very little time to form a bond, and then the blood pulls at it. In slow blood it holds mainly through receptors for collagen and fibrinogen. In fast blood it is first caught by von Willebrand factor, a long protein that the flow unrolls, and then fixed by firmer bonds. At a wall shear rate of 1,000 s⁻¹, the pull on a platelet at the wall is estimated at about ten to a hundred piconewtons, and it rises with the shear rate. Most bonds break sooner under such a load. The bond with von Willebrand factor seems to last longer up to a moderate force, although this is disputed.

Three tasks have to be solved in turn: the platelet must reach the wall, it must form a bond while it passes, and the bond must resist the pull.

### Three pairs of partners

The red cells push platelets towards the wall, so that more of them pass a wound than their average number in blood suggests. This displacement is margination, and the thrombosis series describes it (**t1**, section 3). At the wall, three kinds of receptor do most of the work.

| Receptor on the platelet | Partner                    | Main use                                                              |
|:-------------------------|:---------------------------|:----------------------------------------------------------------------|
| Glycoprotein VI, GPVI    | collagen                   | holds a little, and activates the platelet                            |
| GPIb                     | von Willebrand factor, VWF | catches platelets, also in fast blood and without activation          |
| Integrin αIIbβ3          | fibrinogen, also VWF       | holds firmly, and connects platelets with each other after activation |

Which pair matters depends on the shear rate. At venous values below 200 s⁻¹, the bonds of GPVI with collagen activate the integrins fast enough to stop the platelet [Fogelson and Neeves 2015, 3. SHEAR STRESS–DEPENDENT PLATELET ADHESION AND AGGREGATION]. GPIb and von Willebrand factor become more and more important above 500 s⁻¹, as in arteries [Fogelson and Neeves 2015, 3. SHEAR STRESS–DEPENDENT PLATELET ADHESION AND AGGREGATION]. A second review gives ranges from flow experiments. The bond of the integrin with fibrinogen works well between 50 and 500 s⁻¹ [Tuna et al. 2024, 1. Introduction], that of GPIb with von Willebrand factor is supported even above 6,000 s⁻¹ [Tuna et al. 2024, 1. Introduction], and in between both contribute.

The two differ in one more respect. The integrin has to be switched on by activation, and the attachment through it can then be permanent. The attachment through GPIb needs no activation and is reversible [Tuna et al. 2024, 1. Introduction]. A platelet can therefore be caught by von Willebrand factor before any signal has reached it. For the clumping of platelets, the same review distinguishes three regimes. Between 100 and 1,000 s⁻¹ the platelets have to be activated first [Tuna et al. 2024, 4. Platelet Activation], between 1,000 and 10,000 s⁻¹ loose clusters held by GPIb become stable through activation [Tuna et al. 2024, 4. Platelet Activation], and above 10,000 s⁻¹ von Willebrand factor alone is sufficient [Tuna et al. 2024, 4. Platelet Activation]. The thrombosis series compares the borders in the sources (**t1**, section 3).

**To remember.** Look in a model for the step that catches platelets which are not yet activated. If every platelet has to be activated before it can bind, the model describes slow blood, and its results at several thousand per second have no basis in this mechanism.

### The time to form a bond

**Passing the cut.** A platelet glides over the edge of the cut, with its centre one micrometre above the wall. Receptor and partner are about 10 nanometres in size. The time during which they are close enough is about 0.01 divided by the shear rate. In a small artery with 1,000 s⁻¹ this gives about ten microseconds [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses], and only a pair that binds very quickly has a good chance [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses]. For GPIb and von Willebrand factor, about ten microseconds have been derived as the time for one bond when the partners are close [Tuna et al. 2024, 1. Introduction]. The speed with which free partners bind is given by the on rate. The on rate of fibrinogen was found to be about a hundred times lower [Tuna et al. 2024, 1. Introduction], measured on integrins that a drug had switched on. The comparison is between on rates, which count per concentration and time, and not between the times that a bond needs once the partners are close.

One might expect that fast blood simply prevents platelets from holding on. These times explain why it only excludes the slow partners. In slow blood they have more time: at 100 s⁻¹ it is about a hundred microseconds.

**To remember.** Read a shear rate as a time as well as a force. Divide the size of the partners, relative to the distance from the wall, by the shear rate, and compare the result with the time that the bond needs. This shows whether a kind of bond can matter at all.

### A protein that the flow unrolls

Von Willebrand factor is a chain of many equal units. In calm blood it is rolled up, and its binding sites for platelets are hidden inside. Schneider and colleagues watched single chains in a small channel. Below a certain shear stress the chain was a ball of about 2 µm [Fogelson and Neeves 2015, 4.1. von Willebrand Factor Conformation Under Stress], and at about 5 Pa it suddenly stretched to about 15 µm [Fogelson and Neeves 2015, 4.1. von Willebrand Factor Conformation Under Stress]. When the flow stopped, it rolled up again [Fogelson and Neeves 2015, 4.1. von Willebrand Factor Conformation Under Stress]. The stretched chain offers many binding sites in a row.

The value of 5 Pa was measured on the purified protein in a salt solution. In blood, a lower shear rate is expected to be sufficient (**t1**, section 3). At a wound, the protein is also bound to the collagen of the wall. There it can catch platelets.

The mechanism can cause harm where nothing is injured. In the laboratory, platelets that were exposed to more than 5,000 s⁻¹ for about a minute formed clumps, without a surface and without any added agonist [Fogelson and Neeves 2015, 4.3. von Willebrand Factor and Aggregation Under Pathological Shear]. This is shear-induced platelet aggregation. It is a concern in severe narrowings, called stenoses, and in blood pumps.

**To remember.** Ask whether a threshold for von Willebrand factor was measured as a stress or as a rate, and in which liquid. The protein responds to the force, and the same force belongs to different shear rates in water and in blood.

### The pull on a platelet

How strongly does the blood pull at a platelet that sits on the wall? A rough estimate multiplies the wall shear stress by the area of the platelet. With the viscosity of 0.0035 Pa·s that the thrombosis lectures use, a wall shear rate of 1,000 s⁻¹ gives a stress of 3.5 Pa. On a disc with a radius of 1 µm this makes about 11 piconewtons, and at 8,000 s⁻¹ about 88 . A piconewton, pN, is $10^{-12}$ newton.

> **Calculation.** Pull on a platelet at the wall: Area of a disc with radius 1 µm: 3.14 × 10⁻¹² m²; 1,000 per second: 0.0035 Pa·s × 1,000 = 3.5 Pa, times the area = 11 pN; 8,000 per second: 28 Pa, 88 pN; Sphere that touches a wall: 10.2 times the plain product, 112 pN at 1,000 per second

The estimate is too low, because a platelet protrudes into the flow. For a sphere that touches a wall, theory gives a force about ten times as large. A published estimate at 1,000 s⁻¹ states 97 pN for a platelet at the surface and only 6 pN for the bond between two platelets that flow together [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses]. The true value depends on the shape. A platelet that spreads on the surface becomes flatter and feels less.

The force is shared among all bonds that hold the platelet. What counts for a single bond is the force divided by the number of bonds, and this number changes while bonds open and close.

A platelet that floats freely does not feel a steady pull. It turns over and over, because the blood on its outer side is faster than on its inner side. In models it is often drawn as an oblate spheroid, a flattened sphere, as is common for platelets at rest [Tuna et al. 2024, 3.2. Recent Progress in Multiscale Modelling of Platelet Adhesion]. The path of such a rigid body is called a Jeffery orbit. Whether the body is also deformed is described by the capillary number, the ratio of the viscous stress to the stiffness of its membrane.

**To remember.** Use the product of stress and area as a lower estimate and expect up to ten times more. With an uncertainty of this size, a rule for the detachment of platelets should be compared with measurements and not only with a calculated force.

### How long a bond lasts

Bonds between proteins open by themselves, because all molecules move with heat. The off rate $k_{off}$ says how often this happens, and its inverse is the mean lifetime. For the bonds of GPIb and of the integrin, a review of single-molecule experiments reports off rates between 1 and 100 s⁻¹ [Tuna et al. 2024, 1. Introduction], as we read its incompletely printed unit, which means lifetimes between one second and ten milliseconds. For the integrin with fibrinogen, another review gives much lower values, which are used at the end of this section. The first review adds that a larger force gives a higher off rate [Tuna et al. 2024, 1. Introduction].

A pull helps the heat. Bell’s law says that a stronger force makes a bond break faster [Belyaev and Fedotova 2023, History of “slip” and “catch” adhesive bonds], and that it does so exponentially:

$$
k_{off}(F) = k_0 \, \exp\!\left(\frac{F\,x_\beta}{k_B T}\right).
$$

Here $k_0$ is the off rate without load and $k_B T$ the thermal energy, with the temperature $T$. The length $x_\beta$ tells how sensitive the bond is. This is the Bell model. At body temperature $k_B T$ is 4.3 pN·nm. For a bond with $x_\beta = 1$ nm that has to hold a platelet alone, 11 pN raise the off rate about 13 times, and 88 pN raise it several hundred million times . For such a bond, an eightfold shear rate thus means far more than an eightfold off rate. Several bonds that share the pull are affected less, and a platelet that protrudes into the flow is pulled more strongly than assumed here. The length of 1 nm is our assumption, since the texts give no value.

> **Calculation.** Effect of the pull on the off rate: k_B T at 37 °C = 1.38 × 10⁻²³ J/K × 310 K = 4.28 pN·nm; 11 pN × 1 nm ÷ 4.28 pN·nm = 2.57, and e^2.57 = 13; 88 pN × 1 nm ÷ 4.28 pN·nm = 20.6, and e^20.6 = 9 × 10⁸

A bond that follows this law is a slip bond. A catch bond does the opposite: its lifetime rises when it is pulled [Belyaev and Fedotova 2023, Abstract]. One explanation is that a small force first tightens the contact, and a larger one then deforms the proteins and breaks it [Belyaev and Fedotova 2023, History of “slip” and “catch” adhesive bonds]. For single bonds between GPIb and von Willebrand factor, the lifetime rose up to about 20 pN and fell above [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses], with the lowest off rate of 3 s⁻¹ at 20 pN [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses]. This corresponds to a third of a second.

Figure 6 compares the two kinds. A catch bond would explain an odd observation. Platelets held on to von Willebrand factor at a shear stress of 0.3 Pa, left the surface when the stress was reduced to a tenth, and came back when it was raised again [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses]. The evidence is not settled, however. It is disputed whether this bond is a catch bond [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses]. The review of catch bonds, by contrast, treats the behaviour as characteristic of this pair [Belyaev and Fedotova 2023, Platelet GPIb receptor and A1 domain of von Willebrand factor, ‘Experimental evidence’].

**Figure 6.** The lifetime of a slip bond falls with every increase of the pull, and that of a catch bond first rises. The dot is the one measured point, a lifetime of a third of a second at 20 pN for GPIb with von Willebrand factor. *Try:* change how sensitive the bonds are to force. The slip bond then loses its lifetime much faster, and the peak of the catch bond becomes sharper. *Simplified:* both curves are exponential laws of ours. The catch bond passes through the measured value, and the slip bond starts from the same lifetime without a pull. Real measurements scatter, and it is disputed whether this bond is a catch bond.

### Catching and holding

Together, the pieces give a sequence. In fast blood, short bonds with von Willebrand factor form and break quickly, and the platelet moves slowly along the surface [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses]. This gives the slower and longer bonds time to form and to stop it [Fogelson and Neeves 2015, 3.1. Adhesion at High Shear Stresses]. The integrin supplies them. Its bond with fibrinogen has off rates of 0.15 to 0.25 s⁻¹ for forces up to 50 pN [Fogelson and Neeves 2015, 3.2. Aggregation in Two Steps], so it lasts for several seconds .

> **Calculation.** Lifetimes from off rates: 0.25 per second: 1 ÷ 0.25 = 4 s; 0.15 per second: 1 ÷ 0.15 = 6.7 s; For comparison, GPIb at 20 pN: 1 ÷ 3 = 0.33 s

Experiments with one partner missing confirm the division of labour. At 1,500 to 1,800 s⁻¹ without fibrinogen, clumps form quickly and fall apart [Fogelson and Neeves 2015, 3.2. Aggregation in Two Steps]. With both partners they grow more slowly and stay [Fogelson and Neeves 2015, 3.2. Aggregation in Two Steps].

Nearly all of this knowledge comes from blood that could not clot. Experimenters prevent coagulation in order to study the platelets alone, and the results cannot simply be transferred to a situation in which thrombin and fibrin form as well [Fogelson and Neeves 2015, 3.2. Aggregation in Two Steps]. In a real wound, thrombin activates further platelets, and fibrin holds them.

**To remember.** Before you adopt a rule for the attachment of platelets, find out in which range of shear rates and in which blood it was measured. A rule from blood that cannot clot leaves out thrombin and fibrin, and the model has to add them separately.

What “activated” means

Activation is one word for four changes of the platelet, and models often use a single number for all of them.

1.  The platelet puts out arms and spreads, which gives it more contact and less resistance to the flow [Fogelson and Neeves 2015, 3. SHEAR STRESS–DEPENDENT PLATELET ADHESION AND AGGREGATION].
2.  Its integrins change into the form that binds [Fogelson and Neeves 2015, 3. SHEAR STRESS–DEPENDENT PLATELET ADHESION AND AGGREGATION], and they can connect it with other platelets.
3.  A lipid that was hidden before appears on the surface [Fogelson and Neeves 2015, 3. SHEAR STRESS–DEPENDENT PLATELET ADHESION AND AGGREGATION]. Calcium binds there and attaches the clotting factors [Palta et al. 2014, Platelet secretion]. The lipid is called phosphatidylserine, and this is the surface that tenase and prothrombinase need (§2).
4.  It releases agonists, which activate platelets that have not touched the wall [Fogelson and Neeves 2015, 3. SHEAR STRESS–DEPENDENT PLATELET ADHESION AND AGGREGATION]. Among them are ADP and thromboxane A₂, which let the clump grow [Palta et al. 2014, Platelet aggregation].

Collagen and thrombin are agonists too. Inside the platelet, all these signals act through a rise of free calcium, the calcium signalling. It should not be confused with the calcium in the plasma that attaches factors to membranes. Platelet activation is also a matter of degree [Fogelson and Neeves 2015, 3. SHEAR STRESS–DEPENDENT PLATELET ADHESION AND AGGREGATION].

**To remember.** If a model has one variable called “activated platelets”, decide which of the four changes it stands for. A platelet that sticks need not offer the surface that makes thrombin, and the two uses need different data.

## 6. Fibrin and the finished clot

**In short.** Thrombin cuts small pieces from fibrinogen, and the rest joins into fibres and a branched mesh. Factor XIIIa links the fibres firmly. If much thrombin is present while the mesh forms, the fibres are thin, the mesh is dense, and the clot resists dissolving. With little thrombin they are thick and are dissolved more easily. The platelets then pull the mesh together. The clot becomes smaller, stiffer, and harder to penetrate. Clots made in the laboratory from the blood of patients with thrombosis shrank less than clots from the blood of healthy donors.

### From fibrinogen to linked fibres

Fibrinogen floats in the plasma because its sticky places are covered. Thrombin cuts off small pieces, the fibrinopeptides [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin], and this uncovers two places at which the molecules attach to each other [Wauthier et al. 2022, 1. Introduction]. The molecules in this state are called fibrin monomers. They first form thin double strands, and many strands side by side make a fibre [Fogelson and Neeves 2015, 5. MASS TRANSFER LIMITATIONS OF CLOT GROWTH]. The fibres branch, and the mesh becomes a gel.

At this stage the mesh could still come apart. Thrombin also activates factor XIII. Factor XIIIa ties the fibres together with strong chemical bonds [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin], and after that the process cannot be reversed [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin]. The effect lies mainly inside the fibres. The density of the mesh changes by only about 12% [Memtsas et al. 2021, 1.4. Physiological Role of FXIII], but the strands within a fibre are pulled closer. The small pores inside the fibres become narrower, and the substances that dissolve fibrin may then enter with difficulty [Memtsas et al. 2021, 1.4. Physiological Role of FXIII].

**To remember.** Treat fibrin that has formed and fibrin that has been linked as two materials. A model with one variable for fibrin can state how much there is, and it can say little about how strong it is or how fast it dissolves.

### The effect of thrombin on the mesh

The amount of thrombin decides more than the speed. The concentration at the moment when the gel forms shapes the mesh [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin]. Little thrombin gives thick fibres in a coarse mesh, which are dissolved easily [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin]. Much thrombin gives thin, branched fibres in a dense mesh, which resist [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin]. These observations come from laboratory clots.

How open the mesh is can be measured. A liquid is pressed through a clot of plasma, and the amount that passes gives the permeability [Memtsas et al. 2021, 1.2. Assessment of Fibrin Clot Structure and Permeability]. Models use the same quantity. They treat the clot as a porous medium, like a sponge. Its porosity is the share of empty space, and its permeability says how easily liquid passes. The background module on the flow and transport of blood (M5) explains the equations.

**To remember.** Ask what a model says about the mesh and not only about its amount. Two clots with the same mass of fibrin can differ in how fast an enzyme gets into them, and so in how long they last.

### The other contents

A clot contains more than fibrin and platelets. At least 48 proteins have been found that factor XIII ties into a clot of plasma [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin]. Some of them slow down the dissolving of the clot (§7). Red cells are held partly by the same enzyme, since linked fibrin keeps them in a shrinking clot [Memtsas et al. 2021, 1.4. Physiological Role of FXIII].

How a clot grows is reduced to simple rules in many models. The vein model from §3 is an example. It turns a small volume of blood into clot if the volume lies at the injury or beside existing clot, and if thrombin is high enough while the flow is slow enough. In its two-dimensional calculations, fibrin forms where the thrombin is above 10 nM and the strain rate below 132 s⁻¹ [Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model), Section 2.2 Model Development and Implementation, ‘2.2.1 Two-Dimensional Model’], and, as the paper describes its method in general, the porosity of a volume falls gradually from 1 to 0.5 once its fibrin exceeds a threshold [Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model), Section 2.1 Model Development Methods, ‘2.1.3 Porosity and Permeability’]. For a flow along a wall, the strain rate is the shear rate. Other models deposit platelets at a rate that depends on their activation and on the shear rate. Such a rule is a decision of the modellers. It replaces the forming of the mesh, and its thresholds are not properties of blood (**t6**, section 6).

**To remember.** Separate a rule for growth from a mechanism of growth. If the thresholds of the rule were chosen so that one clot came out right, the size of that clot is no evidence for the rule.

### The clot shrinks

**The plug becomes firm.** In the finger, the platelets now begin to pull. They hold the fibrin with their integrins, and inside them the same kind of proteins as in a muscle provides the force [Litvinov and Weisel 2023, Molecular and Cellular Mechanisms of Blood Clot Contraction]. A platelet sends out thin arms, grips a fibre, draws it in, and reaches out again, much as one hauls in a rope hand over hand [Litvinov and Weisel 2023, Molecular and Cellular Mechanisms of Blood Clot Contraction]. A review adds that the shrinking clot draws the edges of the wound closer [Litvinov and Weisel 2023, Pathophysiological and Clinical Significances of Normal and Impaired Contraction of Blood…], in a list that does not say which effects are established and which are hypothetical. The pulling starts early. Thrombin activates the platelets and makes the fibrin at the same time, so the clot shrinks while the mesh still forms [Litvinov and Weisel 2023, Molecular and Cellular Mechanisms of Blood Clot Contraction].

This is clot contraction, which older texts call retraction. The force of a single platelet was measured as 1.5 to 79 nanonewtons [Litvinov and Weisel 2023, Assessment of traction forces generated by activated platelets]. Even the smallest of these values is more than a hundred times the simple estimate of §5 for 1,000 s⁻¹, and more than ten times the estimate for a sphere that protrudes into the flow.

Contraction rebuilds the clot. Fibrin and platelets move to the outside, and the red cells are packed in the core [Litvinov and Weisel 2023, Structural Remodeling of Blood Clots During Contraction]. The packed cells lose their round shape and become many-sided, like grains pressed together [Litvinov and Weisel 2023, Structural Remodeling of Blood Clots During Contraction]. They are called polyhedrocytes. Such cells were first shown in thrombi taken from the coronary arteries of patients with a heart attack [Litvinov and Weisel 2023, Evidence for Contraction of Thrombi and Thrombotic Emboli in vivo], and later in thrombi from the brain, the veins, and the lungs. The authors take this as proof that clots also shrink inside the body [Litvinov and Weisel 2023, Evidence for Contraction of Thrombi and Thrombotic Emboli in vivo]. The dense core lets enzymes pass poorly [Litvinov and Weisel 2023, Structural Remodeling of Blood Clots During Contraction].

How much a clot shrinks depends on several things. Below about 50 billion platelets per litre of plasma it does not shrink [Litvinov and Weisel 2023, Blood Composition Affects Clot Contraction]. Much fibrinogen [Litvinov and Weisel 2023, Blood Composition Affects Clot Contraction] and many red cells [Litvinov and Weisel 2023, Blood Composition Affects Clot Contraction] hinder it, and so does a lack of the links made by factor XIIIa [Litvinov and Weisel 2023, Blood Composition Affects Clot Contraction].

One finding is unexpected. Clots made in the laboratory from the blood of patients with thrombosis shrank less than those of healthy donors [Litvinov and Weisel 2023, Impaired Contraction of Blood Clots and Platelet Dysfunction In (pro)Thrombotic States]. One might have expected more shrinking in persons whose blood clots readily, and the authors call the result for stroke seemingly paradoxical [Litvinov and Weisel 2023, Impaired Contraction of Blood Clots and Platelet Dysfunction In (pro)Thrombotic States].

**To remember.** Check whether the clot in a model can shrink. Contraction changes volume, stiffness, and permeability together, and a clot of fixed shape will therefore give a wrong picture of how a drug enters it.

## 7. Dissolving the clot, D-dimer, and the drugs

**In short.** The enzyme plasmin cuts the fibrin of a clot. It is made mainly on the clot itself, because its activator tPA works well only next to fibrin. Three inhibitors slow this process. When linked fibrin is cut, fragments called D-dimer enter the blood. In patients with a low or intermediate probability of a clot, a normal value makes a clot in the lung very unlikely. A raised value has many possible causes. The drugs act at different points: on the production of factors, on antithrombin, on thrombin or factor Xa directly, on platelets, or on the making of plasmin.

### Plasmin

The body begins to dissolve a clot while it is still building it. The dissolving system is switched on together with coagulation and limits the size of the clot [Palta et al. 2014, FIBRINOLYTIC SYSTEM].

Plasmin is an enzyme that cuts fibrin into soluble pieces. Its waiting form is plasminogen, which circulates in the plasma. Two activators make plasmin from it. The more important one here is tissue plasminogen activator, tPA, and the other is urokinase. The lining of the vessels releases them, and thrombin and a blocked vessel are among the signals for the release of tPA [Palta et al. 2014, FIBRINOLYTIC SYSTEM].

Why does plasmin not attack the fibrinogen in the whole blood? The answer lies in tPA. Without fibrin it is a poor activator, and beside fibrin it works better by orders of magnitude [Memtsas et al. 2021, 4.2. Physiological Role of Fibrinolysis]. Plasmin is therefore made where it is needed, on the fibres. A model that lets fibrin decay at a fixed rate everywhere has lost this property.

### Three inhibitors

As in the cascade, there are brakes, and they act at three different points.

- Plasminogen activator inhibitor 1, PAI-1, blocks the activators tPA and urokinase [Palta et al. 2014, FIBRINOLYTIC SYSTEM]. Platelets and the vessel lining supply it [Memtsas et al. 2021, 4.2. Physiological Role of Fibrinolysis].
- α₂-antiplasmin blocks plasmin [Palta et al. 2014, FIBRINOLYTIC SYSTEM]. It also hinders plasminogen from settling on the fibrin, and factor XIIIa ties it to the fibres [Memtsas et al. 2021, 4.2. Physiological Role of Fibrinolysis].
- TAFI, the fibrinolysis inhibitor that thrombin activates, makes it harder for plasminogen to bind to fibrin that has been cut already [Memtsas et al. 2021, 4.2. Physiological Role of Fibrinolysis].

TAFI connects the two systems. The more thrombin is produced, the better the clot is protected. Thrombomodulin, which turned thrombin into a brake in §2, strengthens the activation of TAFI as well [Memtsas et al. 2021, 4.2. Physiological Role of Fibrinolysis]. The same receptor thus restrains the production of the clot and also its removal.

### What makes a clot hard to dissolve

The structure of §6 returns here. Clots with thicker fibres generally dissolve faster than those with thin ones [Memtsas et al. 2021, 1.1. Physiological Role of Fibrin]. For contraction, the answer depends on the side from which the enzyme comes. If the activator arrives from outside, a contracted clot resists more than an uncontracted clot without platelets [Litvinov and Weisel 2023, Contraction of Blood Clots Modulates their Susceptibility to Fibrinolysis]. If the activator was already in the blood when the clot formed, a compressed clot dissolves faster [Litvinov and Weisel 2023, Contraction of Blood Clots Modulates their Susceptibility to Fibrinolysis]. Both findings come from the laboratory. A drug that is given after a vessel has been blocked comes from outside.

No standard test exists for the ability of a patient’s blood to dissolve clots [Memtsas et al. 2021, 5. Measurement of Fibrinolysis]. Data for models of this part are therefore harder to compare than data on clotting times.

**To remember.** Let the dissolving depend on the surface of the fibres and on the entry of the activator when a model is meant to say how long a clot lasts. A fixed rate of decay can be adjusted to one clot, but it cannot carry over to a denser or a contracted one.

### D-dimer

**Traces in the blood.** While the clot in the finger is dissolved, its pieces enter the blood. Factor XIIIa had linked the fibres, and plasmin cannot cut these links. Some fragments therefore still contain two neighbouring end pieces of fibrin, called D domains, tied together. They give the name D-dimer. Three enzymes have to act one after the other to make it: thrombin, factor XIIIa, and plasmin [Wauthier et al. 2022, 1. Introduction]. D-dimer is thus a sign that linked fibrin was formed and then cut. It does not say where.

Healthy persons have a little D-dimer too [Wauthier et al. 2022, 1. Introduction], and it is raised in many situations, for example infection, pregnancy, injury, cancer, and old age [Wauthier et al. 2022, 2. Interest in D-dimer Testing in PE]. This determines how the test can be used. A raised value alone does not prove a thrombus. A low value is more informative, because D-dimer is raised in almost all patients with a thrombus in the veins [Wauthier et al. 2022, 2. Interest in D-dimer Testing in PE].

The test is therefore used for exclusion, together with an estimate of the probability from signs and risk factors. Tests of high sensitivity are recommended for this purpose [Wauthier et al. 2022, 6. Conclusions]. In patients with a low or intermediate probability of an acute clot in the lung, a normal result then excludes it safely enough that no image is needed [Wauthier et al. 2022, 6. Conclusions]. “Safely” refers to a limit that such a strategy has to keep: the combination of score and D-dimer counts as safe when fewer than 1 to 2% of those in whom a clot was excluded without an image have one within three months [Wauthier et al. 2022, 2. Interest in D-dimer Testing in PE]. In patients with a high probability the test is not needed, because they receive an image in any case [Wauthier et al. 2022, 2. Interest in D-dimer Testing in PE].

A constructed example shows the difference between the two results. Of 1,000 patients, 100 have a clot in the lung. The test finds 97 of them, and it is also raised in 60% of the others. Then 637 patients have a raised value, and only 15% of these have a clot. Of the 363 with a normal value, 3 have one, which is less than 1% . The background module on clinical statistics (M8, section 3) treats this relation, and the thrombosis series applies it to learned models for clots in the veins (**t6**, section 6).

> **Calculation.** Raised and normal results in 1,000 constructed patients: With a clot 100: 97 raised, 3 normal; Without a clot 900: 540 raised, 360 normal; Clot if raised: 97 ÷ 637 = 15%; Clot if normal: 3 ÷ 363 = 0.8%

Laboratories report D-dimer in two units. The same sample gives about twice the number in fibrinogen equivalent units (FEU) as in D-dimer units, so a value can be read only with its unit (box below).

**To remember.** Read a D-dimer value together with the probability before the test. A normal value makes a clot unlikely in a patient with a low probability, and a raised value only shows that the search has to continue.

Units and limits of D-dimer

Values from two laboratories may differ although the blood is the same, because the test is calibrated in two ways and made with many antibodies.

Some tests state the amount of the fragment itself, in D-dimer units. Others state the amount of fibrinogen from which it came, in fibrinogen equivalent units, FEU. The masses are 195 and 340 kilodaltons, and in practice a factor of about 2 is used between them [Wauthier et al. 2022, 4. Analytical Step], although the masses give 1.74 . Together with the choice of mass and volume units, 14 combinations are possible [Wauthier et al. 2022, 5. Post-Analytical Step]. In a survey of 3,800 laboratories, the methods scattered by 42% around their mean [Wauthier et al. 2022, 4. Analytical Step].

> **Calculation.** Two units of D-dimer: 340 kDa ÷ 195 kDa = 1.74; 500 µg/L in FEU are 287 µg/L in D-dimer units by the masses and 250 with the factor 2

The usual limit is 500 µg/L in FEU. Because D-dimer rises with age, a second rule uses ten times the age in years, in µg/L and again in FEU, for persons above 50 [Wauthier et al. 2022, 2. Interest in D-dimer Testing in PE]. In a study of another algorithm, called YEARS, the share of patients with a clot among those whom it had excluded was well below the accepted 2% [Wauthier et al. 2022, 2. Interest in D-dimer Testing in PE].

**To remember.** Store the unit, the calibration, and the test with every D-dimer value in a data set. A model that is trained on mixed units learns to tell the laboratories apart, and a value near the limit cannot be interpreted.

### Where the drugs act

Drugs against thrombosis change the network of this lecture at a few points. The table names the point and the way of acting. It contains no advice on treatment.

| Class                                 | Example                                 | Point of action                                            |
|:--------------------------------------|:----------------------------------------|:-----------------------------------------------------------|
| Anticoagulants: vitamin K antagonists | warfarin                                | production of the factors that need vitamin K (Background) |
| Anticoagulants: heparins              | heparin                                 | antithrombin (§2)                                          |
| Anticoagulants: direct inhibitors     | dabigatran, or rivaroxaban and apixaban | thrombin, or factor Xa (§2)                                |
| Antiplatelet drugs                    | aspirin, clopidogrel                    | signals of the platelets (§5)                              |
| Thrombolytics                         | tPA given as a drug                     | making of plasmin (§7)                                     |

The points of action differ in time and in what a model needs in order to show them.

- Warfarin works against vitamin K [Palta et al. 2014, CLOTTING FACTORS (COAGULATION PROTEINS)] and so acts on production. The factors that already circulate are not changed, and the effect can develop only as they are used up. Proteins C and S, which are brakes, fall as well.
- Heparin makes antithrombin more active [Palta et al. 2014, Antithrombin]. A model without antithrombin has no place for it.
- Direct inhibitors block thrombin (dabigatran) or factor Xa (rivaroxaban and apixaban) [Palta et al. 2014, Liver disease]. In the toy model of §3, such a drug is a larger loss, and it raises the threshold.
- Aspirin hinders platelets from gathering [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting]. It blocks the making of thromboxane, while clopidogrel blocks a receptor for ADP. The thrombosis series gives the source for both (**t11**, section 1). In each case the other signals between platelets remain.
- tPA turns plasminogen into plasmin [OpenStax, Anatomy and Physiology 2e, Disorders of Clotting]. It acts on fibrin that is already there, and it has to enter the clot.

All of them share a cost. The reactions that they weaken also stop bleeding, and the lecture on drug doses discusses this balance (**t11**, section 1).

**To remember.** Find the point of action in the network before you accept a simulated drug effect. If a model does not contain that point, someone has translated the drug into a change of another parameter, and this translation has to be tested by itself.

## 8. What a model of clotting leaves out

**In short.** No model contains everything in this lecture, and a good model omits parts on purpose. Models of reactions leave out space and flow. Models of a flowing continuum leave out single cells and fibres. Models of particles leave out most of the reactions and long times. Models on several scales join two of these, and they need rules for the joint. Six questions show what a model can answer: how clotting starts, which brakes exist, where the reactions take place, what the flow removes, where the numbers come from, and what the model was tested against.

### Mechanism or fitted curve

Each part of a model can be built in one of two ways. One way represents the mechanism, step by step [Leiderman et al. 2021, What Kind of Model should be Built?]. The other way only connects input and output by a curve [Leiderman et al. 2021, What Kind of Model should be Built?].

Most models contain both. The activation of platelets is the usual example. The exact relation between the agonists and the activation inside a growing clot is unknown, and so modellers use a curve with the desired shape [Leiderman et al. 2021, What Kind of Model should be Built?]. The Hill function of §3 is such a curve. A fitted curve is useful within the conditions of its data, and it cannot say what happens outside them.

### Four families

A survey sorts the models of clotting into four families, by the way in which they represent the clot.

| Family               | What it computes                 | What it leaves out                                                       |
|:---------------------|:---------------------------------|:-------------------------------------------------------------------------|
| Systems of reactions | concentrations over time (§3)    | place, flow except as a loss, single cells, structure of the mesh        |
| Continuum            | flow and concentrations in space | single platelets and bonds, fibres                                       |
| Particles            | platelets and fibres as beads    | most reactions, large vessels, long times                                |
| Several scales       | two or more of these together    | what is lost at the joint, for example the feedback from the small scale |

A system of reactions treats the blood as if everything were mixed at once [Leiderman et al. 2021, What Kind of Model should be Built?]. In a continuum model, the clot is a porous region that resists the flow [Yesudasan and Averett 2018, Continuum Methods]. In a model of particles, platelets are beads, and fibrin is a chain of beads [Yesudasan and Averett 2018, Discrete Particles Methods]. The last family joins methods for different lengths or times [Yesudasan and Averett 2018, Multiscale Methods]. The families come from Yesudasan and Averett, an article that was not peer reviewed in the version read. The last column of the table is ours.

A model in space usually solves an advection-diffusion-reaction equation for each substance: the flow carries it, it spreads by itself, and it reacts (**M5**, section 10). A shorter way follows the age of the blood, that is the time since it entered a region, which is related to the residence time. The reactions then run along this age. The thrombosis series explains this method (**t5**, section 2), and it divides models by layers instead of families (**t1**, section 4).

Space has a price. Computing the differences from place to place costs much more [Leiderman et al. 2021, What Kind of Model should be Built?] than one well-mixed volume. A well-mixed model can still contain flow in a simple form, as extra terms that bring fresh material and remove products [Leiderman et al. 2021, What Kind of Model should be Built?], like $k_{out}$ in §3.

**To remember.** Determine the family before you compare two models. A system of reactions can be right about a clotting time and has nothing to say about the place of the clot, and a model of particles can show how platelets pile up and has no clotting time.

### What is often missing

The following list compares the lecture with typical models. It is ours. It says when an omission does harm.

| Often missing                           | Section | It matters if the model is to say                                                                                    |
|:----------------------------------------|:--------|:---------------------------------------------------------------------------------------------------------------------|
| Narrowing of the injured vessel         | §1      | how much blood is lost, or which flow a fresh wound has                                                              |
| Start through factor XII                | §2      | whether a device clots                                                                                               |
| Protein C pathway on the healthy lining | §2      | whether thrombin stops at the edge of the injury                                                                     |
| Antithrombin that is used up            | §2      | how heparin acts, or what happens when much thrombin exhausts the brake (§3)                                         |
| Unrolling of von Willebrand factor      | §5      | why platelets are caught at several thousand per second, or what happens outside the range of a fitted adhesion rate |
| Fall of the adhesion at a low force     | §5      | whether platelets hold when the flow slows down                                                                      |
| Structure of the mesh and its links     | §6      | how strong a clot is, or how fast it dissolves                                                                       |
| Contraction                             | §6      | the final size, or the entry of a drug                                                                               |
| Inhibitors of dissolving                | §7      | whether a clot is still there after a day                                                                            |
| Pieces that break off                   | §1      | what the clot does to the patient                                                                                    |

An omission can decide the result. Models of clotting in devices were long built around platelets. Méndez Rojano and colleagues write that such models cannot show a clot that begins with factor XII on the surface [Méndez Rojano et al. 2022 (fibrin-enhanced device thrombosis model, PLoS Comput Biol), Introduction]. They added a part of the intrinsic pathway and the formation of fibrin [Méndez Rojano et al. 2022 (fibrin-enhanced device thrombosis model, PLoS Comput Biol), Introduction] for oxygenators, where this start appears to dominate.

### Where the numbers come from

A detailed model of clotting under flow has 122 parameters [Leiderman et al. 2021, How Is the Model Built?]: concentrations, rate constants, numbers of binding sites, and rates for platelets. The concentrations in plasma and most of the constants have been measured. Some have not, and simplifying a model can create new parameters that nobody can measure [Leiderman et al. 2021, How Is the Model Built?]. The constant $k_i$ in §3 is an example. It lumps three brakes into one number.

Which parameters matter can be tested by changing them. A local analysis changes one at a time, and a global one changes all together [Leiderman et al. 2021, Do We Believe the Model?]. The global one can find combinations that matter [Leiderman et al. 2021, Do We Believe the Model?]. In a system with a threshold this is important. A change of the production alone or of the loss alone may leave the case on the same side, while both together may move it across.

**To remember.** Sort the parameters of a model into measured, fitted, and created by a simplification. Then ask which of them the main result reacts to. A result that hangs on a created parameter is a statement about the model and not yet about blood.

### Six questions

**Back to the finger.** Suppose that somebody shows a simulation of the cut. The film looks convincing: platelets arrive, thrombin rises, and the bleeding stops after four minutes. Six questions show what the film can support.

1.  **How does clotting start?** By tissue factor, by a foreign surface, or by shear alone. The start must match the place.
2.  **Which brakes are there?** TFPI, antithrombin, the protein C pathway, and the inhibitors of dissolving. Each may be computed, lumped into a loss, or absent.
3.  **Where do the reactions take place?** On the membranes of platelets with a limited number of places, or in the whole volume.
4.  **What does the flow remove?** Without washout, a simulated wound behaves like a test tube.
5.  **Where do the numbers come from?** From measurements, from a fit, or from a simplification, and from blood that could clot or could not.
6.  **What was the model tested against?** A clotting time, a thrombin curve, the size of a clot, or the fate of patients.

If the four minutes were used to choose the parameters, then the four minutes are no test. A test would be a second wound, with a larger cut or with blood that lacks factor VIII, for which the model predicts the outcome before it is known.

**To remember.** Put the six questions to the methods section before you look at the results. The answers tell which claims are possible at all, and only these are worth comparing with data.

## Summary

A cut exposes **collagen** and **tissue factor**. Platelets stick to the first, and the second starts the cascade. Platelets give a loose plug, fibrin makes it firm, contraction makes it small and dense, and plasmin removes it in the end. A **thrombus** arises from the same steps in a vessel without a wound.

The **cascade** ends in thrombin. At a wound it begins slowly, with a trace made through tissue factor. The trace activates platelets and the cofactors V and VIII, and the enzyme pairs on the platelets then make the burst. On a foreign surface it begins through factor XII. **Three brakes** restrain it: TFPI at the start, antithrombin in the plasma, and protein C, which thrombin itself activates on the healthy lining.

As equations, the steps follow **mass action** or the **Michaelis-Menten** form, and the latter needs little enzyme compared with $K_M$. A production that rises faster than in proportion gives, together with a loss, a **threshold**, and washout raises it. A loss that saturates can also create one. The **thrombin generation curve** shows the burst in a tube. Lag time and peak do not determine its area.

At 1,000 s⁻¹, a bond must form within about ten microseconds, and the pull on the platelet is estimated at ten to a hundred piconewtons. In slower blood there is more time and less force, and in faster blood the opposite. **Von Willebrand factor** catches platelets in fast blood, and the **integrin** holds them. Whether the first bond is a catch bond is disputed.

The **thrombin** present while fibrin forms sets the structure of the mesh, and the structure affects how fast a clot dissolves. **D-dimer** shows that linked fibrin was formed and cut. A normal value helps to exclude a clot in the lung if the probability is low or intermediate, and a raised value proves nothing by itself. The **drugs** act on the production of factors, on antithrombin, on thrombin or Xa, on platelets, or on the making of plasmin.

**To remember.** When you open a paper on a model of clotting, draw its start, its loops, its brakes, and its losses on a sheet of paper. The gaps in this drawing show faster than the results which questions the model can answer.

## Open questions

- **How does a clot in a vein begin?** Slow blood behind the valves and an irritated lining are suspected. The reviews call the start unclear. A model needs this information in order to place its stimulus.
- **Is the bond of GPIb with von Willebrand factor a catch bond?** One review treats it as such, and another reports a controversy. The answer changes how adhesion depends on the flow at low force.
- **How does activation depend on the signals inside a growing clot?** The relation is unknown and is replaced by fitted curves. Measurements in the clot itself would be needed.
- **How far does the protein C brake reach?** It may act inside the clot or only downstream. In the body this depends on the flow and on the size of the injury.
- **Why do clots of patients with thrombosis shrink less?** The finding is contrary to what one would expect, and it is not known whether it is a cause or a consequence of the disease.
- **How can the dissolving of clots be measured in a comparable way?** Without a standard test, models of this part lack data that can be put together.

**To remember.** If a model needs one of these answers, its authors had to assume it. Look for this assumption in the text, and check whether the result was repeated with another one.

## Check yourself

**Explain**

1.  Tell the order of events after a cut in the finger, from the narrowing of the vessel to the removal of the clot. Which of these events also take place in a thrombus of a leg vein, and why are they harmful there?
2.  Persons without factor XII do not bleed more than others, and persons without factor VIII do. Explain both observations with the three phases.
3.  Heparin does not attack thrombin by itself. How does it act, and what must a model contain in order to show its effect?
4.  Name the three brakes of the cascade and the place where each acts. Which of them does thrombin switch on?
5.  A platelet is caught by von Willebrand factor and afterwards held by the integrin. Why are both needed in fast blood?

**Estimate**

6.  Are the steps of the cascade that tissue factor starts, up to factor X, a matter of seconds, minutes, or hours? And the contraction of the clot?
7.  Repeat the calculation of §3 with 40 nM of thrombin and a fibrinogen of 3,160 nM, which equals $K_M$. How long does it take to form 1,000 nM of fibrin, if the rate at the start is kept?
8.  In the model of the feedback, the brakes remove thrombin at 0.4 per second. The washout is 0.05 per second at first and then doubles. What happens to the threshold?
9.  How strong is the pull on a platelet at a wall shear rate of 4,000 s⁻¹, according to the simple estimate? How strong might it be in reality?
10. Two thrombin curves have the same lag time of 4 minutes and the same peak of 100 nM at 8 minutes. One has the shape number 3 and the other 6. How much do the areas differ?

**Diagnose**

11. A published scheme contains tissue factor, VIIa, X, Xa, V, Va, prothrombin, thrombin, fibrinogen, fibrin, and TFPI. The simulated thrombin rises and never falls. Which part is missing?
12. A model contains platelets and nothing else. Which part of the story of the cut can it show, and which questions are closed to it?
13. A model was adjusted to the lag time and the peak of ten thrombin curves. Its authors conclude that its constants for the inhibitors are now known. What do you reply?
14. A laboratory reports a D-dimer of 400 µg/L in D-dimer units. The limit in your protocol is 500 µg/L in FEU. Is the value normal?

**Decide**

15. Sort these questions into starting, growing, and dissolving: Will this scratch in a plaque cause a clot? Will the vessel be closed in ten minutes? Will the clot be gone tomorrow? Which parts of the lecture does each need?
16. You want to know whether a new anticoagulant shifts the time to the burst in plasma. Would you use a well-mixed or a spatial model? And if the question is where in an oxygenator a clot forms?
17. A team omits the protein C pathway. For which claim is this acceptable, and for which is it not?
18. Two patients have a thrombus. One lay in bed for a week, and the clot is in a deep vein of the leg. The other has a severe narrowing of an artery of the heart. Which of the two triads of §1 describes each case better, and which input of a model carries the main cause?
19. Two simulated clots contain the same mass of fibrin. In one, the thrombin was high while the mesh formed, and in the other it was low. The model lets both dissolve at the same rate. For which question is this acceptable?

Answers

1.  The vessel narrows, platelets form a plug, fibrin makes it firm, the platelets pull it together, and plasmin removes it later. In a leg vein there is no wound, and the narrowing plays no part. Platelets, fibrin, contraction, and dissolving occur there too. They are harmful because the clot blocks the flow or breaks off, and because nothing has to be closed (§1).
2.  In a wound, tissue factor starts the cascade, so XII is not needed. Tissue factor alone makes only a trace of thrombin before TFPI stops it. The burst needs tenase, and tenase consists of IXa and VIIIa (§2).
3.  It makes antithrombin more active, which then binds thrombin and Xa. A model has to contain antithrombin, or at least a loss of thrombin that stands for it and that the drug increases (§2, §7).
4.  TFPI at the start on the tissue factor, antithrombin in the plasma, and the protein C pathway on the healthy lining. Thrombin switches on the third, when it binds to thrombomodulin (§2).
5.  The bond with von Willebrand factor forms in microseconds and needs no activation, but it opens again soon. The integrin binds more slowly and only after activation, and it holds for seconds. The first bond gives the time for the second (§5).
6.  Seconds for the steps up to factor X, and between 20 and 90 minutes for the contraction (§1). The burst of thrombin lies between them, and in a sample with little tissue factor it takes minutes (§4).
7.  The enzyme works at half of its maximum. The rate is 59 × 40 × 0.5 = 1,180 nM per second, and 1,000 nM are reached after about 0.85 seconds. This is an estimate for the start. Later the rate falls, since a third of the fibrinogen is used up on the way, which lengthens the time to about 0.93 seconds. The correction is larger than in §3, because the fibrinogen there lies well above $K_M$ and a smaller share of it is used (§3).
8.  The total loss rises from 0.45 to 0.5 per second. The threshold moves from 0.63 to 1 and meets the high level there. With any further washout no burst is possible in this model, whatever the starting level (§3).
9.  The stress is 14 Pa, and the simple estimate gives 44 pN. Because a platelet protrudes into the flow, the force may be up to ten times larger, that is several hundred piconewtons (§5).
10. The areas are about 600 and 420 nM·min, a difference of about 30%, although lag time, peak, and time to peak agree (§4).
11. A brake on thrombin itself. TFPI acts only at the start. Without antithrombin, nothing removes thrombin or Xa. A store of prothrombin that runs out would stop the rise and would not cause a fall (§2, §3).
12. It can show how the plug grows and whether it closes the opening. It cannot show the burst, the fibrin, the strength of the clot, its dissolving, or the effect of an anticoagulant (§1, §8).
13. Lag time and peak do not fix the fall of the curve, and the fall is where the inhibitors act. Different constants give the same two numbers. The whole curve would be needed, and even then several sets of constants may fit (§4).
14. Not by this protocol. With the factor of 2 used in practice, 400 µg/L in D-dimer units are about 800 µg/L in FEU, which is above the limit. The numbers may be compared only after the conversion and with the test noted (§7).
15. The scratch concerns the start: tissue factor, washout, and the threshold (§2, §3). The closed vessel concerns growth: platelets, their bonds, and fibrin (§5, §6). The clot of tomorrow concerns dissolving: plasmin, the structure of the mesh, and the inhibitors (§6, §7).
16. A well-mixed model is sufficient for the time in plasma, because the sample is mixed and nothing is carried away. The place in an oxygenator needs a model in space with flow and with a start through factor XII at the surface (§2, §8).
17. It can be acceptable for a test in plasma without thrombomodulin, where little protein C is activated. It is not acceptable for the claim that a clot stops at the edge of the injury because of the healthy lining (§2, §4).
18. For the vein, Virchow’s triad. The main cause is the slow blood, and it enters a model through the calculated flow. For the narrowed artery, the second triad: von Willebrand factor, a high shear rate, and a surface. The shear rate comes from the calculated flow too, and the model also needs a rule for the adhesion of platelets at this shear rate (§1, §5).
19. For the question whether and when a clot forms. It is not acceptable for the question how long the clot lasts. Much thrombin gives thin fibres in a dense mesh, which resist dissolving, and little thrombin gives thick fibres, which dissolve more easily (§6, §7).

## Limits of the evidence

**In short.** Most statements rest on review articles and on one textbook, and only a few on single experiments that we read. Many measurements were made in tubes or flow chambers, often with blood that had been kept from clotting. Our own models and examples show how something works, and their numbers are chosen.

- **Reviews instead of first sources.** For most numbers, the lecture cites the review that reports them. The original experiments were not read. An error of a review would therefore also be an error here.
- **Blood outside the body.** The amount of tissue factor was measured with blood from healthy donors in a flow chamber, with one of the two starts blocked. Von Willebrand factor was watched as a purified protein. The structure of the mesh and its dissolving were studied on laboratory clots.
- **Constants taken over from a model.** The constants of the step from fibrinogen to fibrin in §3 and the limits of the vein model in §6 are the settings of one simulation study of a deep vein, which the thrombosis series discusses. We did not follow them to a measurement.
- **Constructed examples.** The model of the feedback, the curve of thrombin, the test of the Michaelis-Menten form, the laws of the two bonds, and the example of 1,000 patients are ours. The force on a platelet is our estimate for a flat disc, and the sensitivity of 1 nm in the example of Bell’s law is our assumption.
- **Two texts without peer review.** The survey of model families and the article on the Michaelis-Menten form were read as preprints.
- **Textbook knowledge without a source.** Definitions and undisputed facts, such as what an enzyme is or which start a clotting test uses, have no note in the margin.
- **What is missing.** The held texts do not say for which drug the aPTT is the usual test. They give no value for the sensitivity of a bond to force and no measured share of platelets in human thrombi at a given shear rate.

**To remember.** Use this lecture for the structure of the subject and for the way of calculating. Before a number from it goes into a model, open the cited review and follow it to the measurement and its conditions.

Table of evidence

The table lists the sources that carry the lecture, the kind of evidence, and what has to be kept in mind.

| Statement                                                    | Source                                            | Kind of evidence            | Keep in mind                                                        |
|:-------------------------------------------------------------|:--------------------------------------------------|:----------------------------|:--------------------------------------------------------------------|
| Steps of haemostasis, duration of the narrowing, haemophilia | OpenStax, *Anatomy and Physiology 2e*             | textbook                    | no references to single studies for these statements                |
| Factors, phases, brakes, points of action of drugs           | Palta et al. 2014                                 | review                      | short, for anaesthetists                                            |
| Burst, 5% at the clotting time, curve of thrombin            | Depasse et al. 2021                               | review of a laboratory test | the 5% stand in a figure legend                                     |
| Tissue factor needed at three shear rates                    | Okorie et al. 2008                                | experiment, human blood     | healthy donors, contact start blocked, five minutes                 |
| Platelets, forces, bonds, von Willebrand factor              | Fogelson and Neeves 2015                          | review by modellers         | single studies behind each number                                   |
| Ranges and speeds of the bonds                               | Tuna et al. 2024                                  | review                      | single-molecule experiments, fibrinogen with a drug                 |
| Bell’s law, catch bonds                                      | Belyaev and Fedotova 2023                         | review                      | theory and experiments                                              |
| Fibrin, factor XIII, dissolving                              | Memtsas et al. 2021                               | review                      | laboratory clots                                                    |
| Contraction                                                  | Litvinov and Weisel 2023                          | review                      | includes much work of the authors themselves                        |
| Duration of the contraction                                  | Pancaldi et al. 2022                              | review of fibrin models     | one table entry                                                     |
| D-dimer                                                      | Wauthier et al. 2022                              | review                      | concerns clots in the lung                                          |
| Parameters, families of models                               | Leiderman et al. 2021, Yesudasan and Averett 2018 | method article, preprint    | the first describes the authors’ own model                          |
| Condition for the Michaelis-Menten form                      | Srivastava et al. 2025                            | mathematics, preprint       | proof cited from earlier work                                       |
| Clots in oxygenators                                         | Méndez Rojano et al. 2022                         | model with own experiments  | one device                                                          |
| Constants and limits of the vein model                       | Jimoh-Taiwo et al. 2022                           | simulation study            | settings of one model, compared with the clot volume of one patient |

**To remember.** Only two rows contain experiments that were read directly. All others report what somebody else has measured.

## Further reading

- **The whole system on a few pages:** Palta, Saroa, and Palta, *Overview of the coagulation system* (Palta et al. 2014). It is written for physicians and is short.
- **A gentle start:** the section on haemostasis in the open textbook *Anatomy and Physiology 2e* (OpenStax, Anatomy and Physiology 2e).
- **Clotting and flow:** Fogelson and Neeves, *Fluid mechanics of blood clot formation* (Fogelson and Neeves 2015). It treats platelets, von Willebrand factor, and coagulation from the viewpoint of modellers.
- **Building a model:** Leiderman and others, *The art and science of building a computational model to understand hemostasis* (Leiderman et al. 2021). It goes through the choices one by one and is easy to read.
- **The thrombin curve:** Depasse and others describe the test, its numbers, and its uses (Depasse et al. 2021).
- **Fibrin and its dissolving:** Memtsas, Arachchillage, and Gorog (Memtsas et al. 2021).
- **Contraction:** Litvinov and Weisel, with pictures of platelets that pull at fibres (Litvinov and Weisel 2023).
- **Bonds under force:** Belyaev and Fedotova on catch bonds (Belyaev and Fedotova 2023).

Within the courses, the next steps are these.

- **t1** introduces the shear rate, orders the mechanisms by it, and divides a model into layers.
- **t5** uses the age of the blood in place of a full transport equation.
- **t6** and **t7** apply models to veins, arteries, and devices.
- **t11** treats the drugs, with doses and tests.
- **M5** (flow and transport), **M2**, section 5 (stiff equations), **M4**, section 11 (what data determine), and **M8**, section 3 (right and wrong alarms) contain the methods that are used here in passing.
- How a clot deforms under load is a subject of solid mechanics: **M6**, section 9, for its behaviour over time, and the lecture **t4** of the thrombosis series, sections 1, 4, and 5, for laws of clots and fibrin. None of the background modules explains when a clot tears or comes off the wall.

## References

- Belyaev and Fedotova 2023. Molecular mechanisms of catch bonds and their implications for platelet hemostasis. https://pmc.ncbi.nlm.nih.gov/articles/PMC10643804/
- Depasse et al. 2021. Thrombin generation assays are versatile tools in blood coagulation analysis: A review of technical features, and applications from research to laboratory routine. https://pmc.ncbi.nlm.nih.gov/articles/PMC9291770/
- Fogelson and Neeves 2015. Fluid Mechanics of Blood Clot Formation. https://pmc.ncbi.nlm.nih.gov/articles/PMC4519838/
- Jimoh-Taiwo, Haffejee and Ngoepe 2022 (mechano-chemical DVT model). A Mechano-Chemical Computational Model of Deep Vein Thrombosis. https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2022.886193/full
- Leiderman et al. 2021. The Art and Science of Building a Computational Model to Understand Hemostasis. https://pmc.ncbi.nlm.nih.gov/articles/PMC7920145/
- Litvinov and Weisel 2023. Blood clot contraction: Mechanisms, pathophysiology, and disease. https://pmc.ncbi.nlm.nih.gov/articles/PMC9903854/
- Memtsas et al. 2021. Role, Laboratory Assessment and Clinical Relevance of Fibrin, Factor XIII and Endogenous Fibrinolysis in Arterial and Venous Thrombosis. https://pmc.ncbi.nlm.nih.gov/articles/PMC7867291/
- Méndez Rojano et al. 2022 (fibrin-enhanced device thrombosis model, PLoS Comput Biol). A fibrin enhanced thrombosis model for medical devices operating at low shear regimes or large surface areas. https://doi.org/10.1371/journal.pcbi.1010277
- Okorie et al. 2008. Determination of surface tissue factor thresholds that trigger coagulation at venous and arterial shear rates: amplification of 100 fM circulating tissue factor requires flow. https://pmc.ncbi.nlm.nih.gov/articles/PMC3321613/
- OpenStax, Anatomy and Physiology 2e. 18.5 Hemostasis. https://openstax.org/books/anatomy-and-physiology-2e/pages/18-5-hemostasis
- Palta et al. 2014. Overview of the coagulation system. https://pmc.ncbi.nlm.nih.gov/articles/PMC4260295/
- Pancaldi et al. 2022 (fibrin network modelling review). Computational Biomechanical Modeling of Fibrin Networks and Platelet-Fiber Network Interactions. https://pmc.ncbi.nlm.nih.gov/articles/PMC8979495/
- Srivastava et al. 2025. Accuracy versus Predominance: Reassessing the validity of the quasi-steady-state approximation. https://arxiv.org/abs/2501.06406
- Tuna et al. 2024. Platelet Biorheology and Mechanobiology in Thrombosis and Hemostasis: Perspectives from Multiscale Computation. https://pmc.ncbi.nlm.nih.gov/articles/PMC11083691/
- Wauthier et al. 2022. D-dimer Testing in Pulmonary Embolism with a Focus on Potential Pitfalls: A Narrative Review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9689068/
- Yesudasan and Averett 2018. Recent Advances in Computational Modeling of Thrombosis. https://arxiv.org/abs/1801.02048
