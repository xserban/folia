# Reference architecture of the training and serving stack

Source: https://xserban.github.io/folia/frontier-systems/posts/f0-2-reference-architecture/ · Version 0.10 (2026-12-25) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture describes the systems that a laboratory requires to build and serve a large language model, and the interfaces between them. A reference architecture is a general plan of such systems, which represents no particular laboratory. The reading time is about 35 minutes at the default depth, without the folded boxes. Select a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked examples and one formula), or Research (adds one derivation, on the amount of data that must be in flight to fill a long-distance link). Folded boxes contain comparisons and tables, and the text can be understood without them. Terms with a dotted underline show a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. Lecture 0.1 describes the stages of a model’s life and is recommended as preparation.*

## Introduction

A small language model can be trained with a single program. A large one requires further systems around that program, which prepare and deliver the data, allocate the machines, store the state of the run, and evaluate the model while it is still being trained. At the end the weights are transferred to the machines that serve users. Lecture 0.1 followed a model through these stages in time. This lecture describes the systems that carry out the work, together called the *stack*, and what they pass to each other: data, checkpoints, weights, and records.

The interfaces between these systems deserve as much care as the systems themselves, as a study by ByteDance of 19 pretraining tasks over 30 days [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks] shows. Checkpoints, the saved states of a run, were evaluated on separate clusters, and these evaluations identified 156 critical regressions [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], points at which the model had become substantially worse. Training and evaluation each worked as intended, but the transfer of checkpoints between them was slow, so training continued on a degraded model until the result arrived. By the company’s own estimate delays in reading, transferring, and writing data wasted about 2.6 million GPU-hours [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], nearly half of what the evaluations would otherwise have saved [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks].

**Running examples.** Two published cases are used throughout the lecture. SmolLM3, a small model by Hugging Face, shows which systems a single team requires. MM-L, a large multimodal model at ByteDance, shows what changes with scale. In its case the lecture follows one checkpoint from the trainer to its evaluation result.

**Outline.** The background defines an interface and describes the contents of a checkpoint. §1 describes the components of a stack, §2 what two of them have to agree on, and §3 the objects that they exchange. §4 follows the checkpoint of MM-L. §5 examines what changes with scale, and §6 how a team builds a stack and locates its faults.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running examples.

Pay attention to the interfaces between systems, because a slow transfer can waste much compute although every system works as intended.

## Background: two ideas

**In short.** A component is a system that can be operated and replaced on its own. An interface is the agreement between two components about what passes between them. The most important object that passes is the checkpoint, the saved state of a run. It is several times larger than the weights alone, because a run requires more than the weights to continue.

The lecture rests on two terms, the interface and the checkpoint. Readers who are familiar with both can continue with §1.

### Components and interfaces

The systems of a laboratory are developed by different teams and have to work together. This requires an agreement, as between an electric lamp and a power station: both conform to the same plug, voltage, and frequency, so either can be replaced independently of the other. A component is a system that can be operated, changed, and replaced on its own. The store that holds the data is one, and the program that trains the model is another, whereas a library that runs inside another program is not a component in this sense. An *interface* is the boundary at which two components meet, together with the interface contract, the agreement on which both sides rely.

The contract has to cover more than the format. A plug can fit into a socket that supplies the wrong voltage. Similarly, a program can open a file without an error although the file is incomplete, outdated, or intended for another model. Most of this lecture concerns such less visible parts of the contract.

An interface is more than a file format. Verify also that the object is complete, recent enough, and intended for this model.

### What a checkpoint contains

Among the objects that components exchange, the checkpoint is the main example of this lecture. A training checkpoint is the state of a run, saved so that the run can resume after an interruption. The *weights* are the parameters of the model, and they are only one part of this state. The optimiser, the algorithm that updates the weights, maintains further values for every parameter, called the optimiser state. The checkpoint also records the position that the run has reached in its data. Without these parts training could be restarted from the weights, but it would not continue in the same way.

**A worked size.** Llama 3 405B has 405 billion parameters. In a common configuration the optimiser state holds three values of 4 bytes for each of them: a copy of the weight in higher precision, and two running averages of its gradient and squared gradient (see Lecture 1.1 §3). These alone occupy about 4.9 TB. Inference, the use of the finished model, requires only the weights. At 2 bytes per parameter these are about 810 GB, one sixth as much.Two sizes of the same model \| Optimiser state: 405 billion × 3 × 4 bytes = 4.86 TB \| Weights: 405 billion × 2 bytes = 810 GB \| 4.86 TB ÷ 810 GB = 6 (During training the GPUs hold more, about 16 bytes per parameter, see Lecture 1.1 §3.)

The smaller form is called an exported checkpoint in this lecture. The two also differ in layout. A training checkpoint consists of many files, because each process of the training job writes its own part, whereas an exported checkpoint is arranged so that other programs can read it.

A training checkpoint is several times larger than the weights, so transfer only the weights to a reader that requires nothing else.

## 1. The components of a stack

**In short.** Our map of a stack has nine components. The scheduler and the storage system are shared by all work. The data platform, the trainer, the checkpoint store, and the serving fleet carry the model from data to users. The evaluation service, the sandbox service, and the research control plane evaluate the model and record the work. A small team requires most of these functions too, but it can cover many of them with existing tools. A function should become a separate system when it requires different machines, serves different users, or changes at a different pace.

A large laboratory operates many internal systems, and their names seldom explain why each exists. The requirements behind them already appear when one team trains one small model. This section therefore begins with such a team. It then gives an overview of a large stack, describes its components, and discusses when a function should become a separate system.

### A small stack: SmolLM3 on 384 GPUs

SmolLM3 has 3 billion parameters. Hugging Face trained it on 384 GPUs in 48 nodes for nearly a month [Hugging Face, Smol Training Playbook, \[The Training Marathon\](https://huggingfacetb-smol-training-playbook.hf.space/#the-traini…], a node being one server with its GPUs, and documented the work in a public handbook. Apart from the training program, the team required five functions.

- **Scheduling.** All nodes had to be available at the same time and remain available. The team reserved the 48 nodes for the entire run [Hugging Face, Smol Training Playbook, \[Preflight Checklist: What to Verify Before Training Starts\](https://huggingfacetb-smol-t…] in Slurm, a widely used scheduler, which allocates the machines of a cluster to jobs.
- **Storage.** There were three tiers [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]: a shared file system that all nodes access over the network, fast local disks in each node, and a large remote object store.
- **Checkpointing.** Each checkpoint was uploaded to the remote store, and the local copy was deleted after the next save [Hugging Face, Smol Training Playbook, \[Preflight Checklist: What to Verify Before Training Starts\](https://huggingfacetb-smol-t…], so that the local disks did not fill up.
- **Evaluation.** Every saved checkpoint automatically triggered an evaluation job [Hugging Face, Smol Training Playbook, \[Building Resilient Training Systems\](https://huggingfacetb-smol-training-playbook.hf.spa…].
- **Records.** The results were sent directly to a dashboard [Hugging Face, Smol Training Playbook, \[Building Resilient Training Systems\](https://huggingfacetb-smol-training-playbook.hf.spa…], which displays the metrics of a run over time.

The team also had to connect these functions. The list contains two such connections: a save triggers an upload, and a save triggers an evaluation. On the first day of the run a third connection failed, the one between the storage and the trainer. §6 describes how the team identified the fault.

Even a small run requires scheduling, storage, checkpointing, evaluation, and records, but most of these functions can be covered by existing tools.

### An overview of a large stack

A large laboratory has the same requirements many times over. Many teams train concurrently, so machines and storage must be shared fairly. A finished model serves users continuously, and its weights are replicated on many machines. Evaluation, which at Hugging Face was a job triggered by each save, becomes a service with its own machines and its own team.

Figure 1 shows such a stack as nine components in three groups, listed here from bottom to top.

- **Shared by all work:** the *scheduler*, which allocates the machines, and the *storage system*, which holds the files.
- **On the way from data to users:** the *data platform*, which prepares the data, the *trainer*, the *checkpoint store*, and the *serving fleet*, which answers the requests of users.
- **Evaluation and records:** the *evaluation service*, the *sandbox service*, in which programs written by a model can be executed safely, and the *research control plane*, which records every run.

**Figure 1.** The stack of a large laboratory in three groups: components that all work shares, components that carry the model from data to users, and components that evaluate and record it. The labels on the arrows name the objects that pass. The map is our own synthesis and represents no particular laboratory. *Try:* select “checkpoint to evaluate” to see its published size and the source. *Simplified:* the published sizes originate from different organisations and years. All components use the storage system, and most also obtain their machines from the scheduler, but the map shows these links only once, at the checkpoint store and at the trainer.

The labels on the arrows name the twelve interfaces of the map. They show for each component what it receives and what it delivers, for example data, checkpoints, or weights.

To understand a stack, identify which systems all work shares, which carry the model from data to users, and which evaluate and record it.

### The components one by one

The map does not show why each component is required. The following descriptions state the function of each one and, for several of them, the consequence of its absence.

**Shared by all work.** The *scheduler* determines which job runs on which machines, and when. A large training job requires all its machines simultaneously, so the scheduler has to allocate them as one group, which is called gang scheduling. The *storage system* distributes the files of all other components over many disks in many machines, and presents them as a single store.

**On the way from data to users.** The *data platform* converts raw documents and images into datasets and delivers them to the *trainer*, the program that updates the weights. If every run prepared its own data, two runs intended to differ in one setting could also differ in their data. The *checkpoint store* holds training checkpoints and exported weights, with a catalogue of its contents and a retention policy, the rules for how long each is kept. Such rules matter. In an earlier project, the team of SmolLM3 discovered on the final day that a leftover command had deleted the entire checkpoint folder [Hugging Face, Smol Training Playbook, \[Building Resilient Training Systems\](https://huggingfacetb-smol-training-playbook.hf.spa…]. A checkpoint saved the day before limited the loss to one day of training [Hugging Face, Smol Training Playbook, \[Building Resilient Training Systems\](https://huggingfacetb-smol-training-playbook.hf.spa…]. The *serving fleet* is the group of machines on which finished models answer requests. In reinforcement learning (RL) a model learns from its own scored answers. These answers are generated by similar machines, so the map assigns them to the same component.

**Evaluation and records.** The *evaluation service* measures quality and safety, for checkpoints during training and for finished models. Without it a run can degrade for weeks while its own metrics still appear normal. The *sandbox service* is required for models that write programs. Such a program has to be executed to determine whether it works, but it may delete files or never terminate. A sandbox is an isolated environment in which it can do no harm, and the service creates and removes sandboxes in large numbers. In 2026 DeepSeek reported a platform that manages hundreds of thousands of concurrent sandboxes [DeepSeek-AI et al. 2026a, Section 5.2 Post-Training Infrastructures, ‘5.2.5 Sandbox Infrastructure for Agentic AI’]. The *research control plane* maintains the record of every run, with its code, configuration, data, and results, and it submits new jobs to the scheduler. Without the record it cannot be determined later why one model performed better than another.

The panels of Figure 1 name the lectures that treat each component.

Verify early that each function is covered, because a missing one becomes apparent late: as machines that are never available, unintended differences in the data, an undetected regression, or a result that cannot be reproduced.

What six organisations have published

The table shows which of the nine components six organisations have described in their publications. We found no laboratory that has published a description of its complete stack. “Described” means that the text explains how the component works, and “named” that it is mentioned. A component marked “described” may be covered only in part. The paper by ByteDance, for example, describes how data are delivered, but not how they are prepared. A dash means that we did not find the component in the texts cited. The classification is our reading.

| Component              | ByteDance | Meta      | DeepSeek          | Poolside          | OpenAI    | Ai2               |
|:-----------------------|:----------|:----------|:------------------|:------------------|:----------|:------------------|
| Scheduler              | named     | described | described         | described         | described | named             |
| Storage system         | described | described | described         | named             | named     | –                 |
| Data platform          | described | described | –                 | described         | –         | described         |
| Trainer                | named     | described | described         | described         | named     | described         |
| Checkpoint store       | described | named     | described         | described         | named     | named             |
| Serving fleet          | –         | named     | described, for RL | described, for RL | –         | described, for RL |
| Evaluation service     | described | named     | named             | named             | –         | described         |
| Sandbox service        | –         | named     | described         | named             | –         | named             |
| Research control plane | named     | –         | –                 | described         | –         | –                 |

Sources: ByteDance (Chen et al. 2026 (OSDI)) (Wan et al. 2024), Meta (Choudhury et al. 2024 (MAST)) (Grattafiori et al. 2024) (Meta 2026, AI storage blueprint), DeepSeek (An et al. 2024b) (DeepSeek-AI et al. 2026a), Poolside (Abadji et al. 2026), OpenAI (OpenAI, Kubernetes at 7,500 nodes), and the research institute Ai2 (Olmo Team 2025 (Olmo 3)) (Ai2, open-instruct README) (Ai2, OLMES README). The texts are from 2021 to 2026.

Three limitations apply to the table.

- **The texts have different purposes.** The post by OpenAI describes one research cluster, and does not address how the company serves its users.
- **They are not only about language models.** Meta’s scheduler runs tens of thousands of machine-learning training workloads each day [Choudhury et al. 2024 (MAST), Section 5.1 ML TrainingWorkload Statistics].
- **Systems papers describe what is unusual.** A component that is absent may be conventional, purchased, or confidential.

Of Google DeepMind we found only the documentation of a platform for packaging, running, and tracking experiments [XManager README, XManager: A framework for managing machine learning experiments 🧑‍🔬]. For xAI, and for the stacks of Anthropic and OpenAI as a whole, there is no comparable description among the texts that we hold.

No laboratory has described its complete stack, and the absence of a component from a paper does not imply that the laboratory lacks it.

### Where to separate two components

The boundary between two components is a design choice. The data loader, the part of the trainer that reads data, is for example a few functions inside the training program in many organisations, and a separate system in others.

In our view two functions should be separated when they require different machines, serve different users, or change at a different pace. The evaluations of a model, for example, may change every week, while the training program of a long run should remain unchanged for months.

**An example: evaluation on older machines.** ByteDance evaluates its checkpoints outside the training cluster, and the first criterion applies. Training requires the newest GPUs with the fastest interconnect, whereas evaluations “run effectively on older, more cost-efficient hardware” [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation]. Small evaluation jobs would also fragment the large groups of free machines that training requires [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation]. The separation has a cost, however. Every checkpoint to be evaluated must now be transferred from one cluster to the other, which at ByteDance is often located in a different data centre [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation]. The decision kept the newest GPUs available for training, and it created the slow transfer described in the introduction.

Separate two functions when they require different machines, serve different users, or change at a different pace. Each separation creates an interface that has to be maintained.

## 2. What an interface must settle

**In short.** Seven questions specify what two components have to agree on: name, format, completeness, compatibility, load, retention, and owner. If one of them remains open, each side makes its own assumption, and the discrepancy appears later as a fault. Completeness is the most easily overlooked. A reader can recognise a complete object if the writer adds a completion marker as its last step and no reader uses an object without it.

The first version of an interface is often written by the authors of both programs, who can settle open points in conversation. Later other teams take over and further programs read the same files, so the contract has to be documented from the start. This section presents seven questions that it should answer. It then examines one of them, completeness, in more detail, because readers can encounter objects that are still being written.

### Seven questions for an interface

The writer of an object knows what it wrote, and the reader knows what it requires. Faults arise from the assumptions that each makes about the other. The table is our own list of seven questions that both should be able to answer, with possible answers for a training checkpoint.

| Question                                                                      | Answer for a checkpoint                              | Fault if it remains open                               |
|:------------------------------------------------------------------------------|:-----------------------------------------------------|:-------------------------------------------------------|
| **Name.** How is the object found, and can the name ever mean something else? | run 17, step 40,000, never written again             | an evaluation scores a newer file under the old name   |
| **Format.** Which files, in which layout?                                     | many files, and a manifest that lists them           | the reader misinterprets the parts                     |
| **Completeness.** How does the reader know that the writer has finished?      | the manifest is written last                         | a partial checkpoint is loaded                         |
| **Compatibility.** Which versions and layouts of the reader can use it?       | the same software version, on any number of machines | the checkpoint cannot be opened after an update        |
| **Load.** How much is read, by how many, and how often?                       | 5 TB, by 1,000 machines at a restart                 | the store limits the restart                           |
| **Retention.** How long is it kept, and who may delete it?                    | the last ten for a week, every twentieth for good    | a file is deleted while another team still requires it |
| **Owner.** Who may change the format, and who may read the object?            | the training team, and three named teams             | a change by one team breaks the programs of another    |

The owner decides on changes and also on access, because the weights of a large model are among the most valuable assets of a laboratory (see Lecture 9.6 §3).

Document name, format, completeness, compatibility, load, retention, and owner, because each side will otherwise rely on its own assumptions.

### Recognising an unfinished object

A large object takes time to write. A checkpoint is written by hundreds of machines in parallel, each of which writes its own part. If one of them fails, its part is missing, and the entire checkpoint can be corrupted [Wan et al. 2024, Appendix B Efficient Integrity Guarantee]. A reader on another machine sees only files, and cannot distinguish a complete set from one whose writer was interrupted.

The usual remedy is a completion marker that is written after everything else. In PyTorch’s checkpoint format the last step writes the metadata, which serve as the manifest, and marks the checkpoint as successful [PyTorch 2.16 distributed checkpoint, Additional resources]. If the marker is missing, the reader falls back on an earlier checkpoint.

Small objects can be incomplete too, since an evaluation that was cancelled can leave a file that contains scores. In the log files of Inspect, a framework for evaluating models, a status field serves as the marker. Its users are told to verify the status before they use the results [Inspect documentation, log files, EvalLog].

Write a completion marker last, and let no reader use an object without it, because an incomplete object can appear complete.

## 3. What passes between the components

**In short.** Four kinds of objects pass through a stack. For a dataset the trainer must record its exact position, so that it can stop and resume. A checkpoint is written for a restart but read by many other components. Weights reach the machines that generate text by two routes, as a file for a release and often as a direct transfer in reinforcement learning, and the chat template has to accompany them. Configurations and results are small, but without them no result can be verified later.

The objects in a stack differ in size and in lifetime. Some would fill thousands of disks, and others are a few lines of text. Some are read for years, whereas others are outdated after a minute. They therefore require different methods of transfer. This section treats them in the order of the work: datasets, checkpoints, weights, and records. The other interfaces of Figure 1, such as machines and code to run, are treated in Lectures 5.5 and 6.4.

| Object                     | Goes from                          | To                                  | A published size                                                                                                                                                                             |
|:---------------------------|:-----------------------------------|:------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Dataset                    | data platform                      | trainer                             | 20 TB of text [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types], or 6 PB with images and video [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types]                                         |
| Checkpoint                 | trainer                            | trainer, evaluation, later training | 1 to 5 TB for a large model with images and video [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types], 5 to 10 TB for a large text model [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types] |
| Weights                    | trainer or checkpoint store        | serving fleet                       | 810 GB for 405 billion parameters [vLLM documentation, architecture, Code]                                                                                                                   |
| Configurations and results | research control plane, evaluation | trainer, research control plane     | none found, usually small                                                                                                                                                                    |

The sizes of datasets and checkpoints are from training runs at ByteDance (Chen et al. 2026 (OSDI)), and the size of the weights is from the documentation of the inference engine vLLM (vLLM documentation, architecture). A PB is a thousand TB.

### Datasets

A trainer reads its data in batches, one for each step. For text the volume of data is seldom a limit. The research institute Ai2 and Google Cloud pretrained a model on 14 trillion tokens in 17.8 days [Ai2 and Google Cloud 2026, ¶8]. If each token occupies 4 bytes and is read once, the entire cluster requires a throughput of about 36 MB per second.Read throughput of a text model \| 14 × 10¹² tokens ÷ (17.8 × 86,400 s) = 9.1 million tokens per second \| 9.1 million × 4 bytes = 36 MB/s A single ordinary disk drive can deliver that.

Images and video are different. Batches are loaded and preprocessed in advance, while the GPUs compute, but this can take longer than the computation. In a run at ByteDance about 94% of the loading time was spent on preprocessing [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls], for example on decoding video. Lecture 2.4 §8 explains how teams address this.

Both kinds share a requirement that is easily overlooked: the position in the data. A run that lasts for weeks will be interrupted many times. When it resumes, it has to know which batches it has already used and in which order the remaining ones should follow. Otherwise some data are read twice and others never. This position belongs in the checkpoint, together with the weights.

Save the exact position in the data with every checkpoint, so that a resumed run neither repeats nor omits any. The volume is seldom a limit for text, but the preprocessing of images and video can be.

Three ways to hand over data

Three published designs differ in how they deliver data to the trainer and in which component determines the order. The order requires attention when a run resumes on more or fewer machines, because the batches are then divided differently.

**Files that the trainer opens.** For the Apertus models the text was tokenised, that is, converted into tokens, before training. For each dataset the trainer opened one large file of tokens and a compact index file with the start of each document [Coles et al. 2026, III-C Dataset volume, layout, and storage considerations]. In our reading, the data loader of the trainer then determines the order.

**An order written in advance.** ByteDance stores images and video in large files. A separate file for each step lists the exact sequence of samples to read [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader]. The order can be changed without rewriting the data.

**A service.** Poolside, a company that builds coding models, runs a data service. Its trainer requests the next batch from this service, which keeps the composition consistent across all machines [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Data Loading and Checkpointing’]. The trainer requires no knowledge of the files.

|                           | Apertus         | ByteDance                 | Poolside         |
|:--------------------------|:----------------|:--------------------------|:-----------------|
| What is delivered         | files of tokens | images, video, and a list | complete batches |
| What determines the order | the trainer     | the list                  | the service      |
| When text is tokenised    | before training | during training           | not described    |

Lecture 2.4 §7 explains loaders whose order is independent of the number of machines.

Before a run resumes on a different number of machines, identify the component that determines the order of the data.

### Checkpoints

The trainer writes a checkpoint primarily for itself, so that the same job can resume after a failure. Other components read it too. The evaluation service evaluates it, a later stage of training starts from it, and the export for serving converts it. These readers run on other machines, and usually on a different number of them. Since the checkpoint was saved in as many parts as the training job had processes, its tensors, the arrays in which the weights are stored, have to be divided anew. This change of layout is called resharding.

ByteDance counted the resharding operations on its platform over six months, for models of text, images, and video. About 1,900 served to resume a pretraining run, 13,100 to start another stage, and 19,800 to evaluate [Wan et al. 2024, Section 2.2 Checkpoint Resharding Scenarios]. Evaluation thus accounts for 57% of the cases, and the resumed run for only 5%. A restart on the same number of machines requires no resharding and is not included in this count.Reasons for resharding a checkpoint \| 1,870 + 13,080 + 19,844 = 34,794 \| Resume a run: 1,870 ÷ 34,794 = 5% \| Start another stage: 13,080 ÷ 34,794 = 38% \| Evaluate: 19,844 ÷ 34,794 = 57%

The layout of the files, however, usually suits the writer and not these readers, because each machine writes its own part at the highest possible throughput. According to the authors of a later study at ByteDance, the standard layouts are optimised almost exclusively for these parallel writes [Chen et al. 2026 (OSDI), Section 3.5 Future Directions]. A reader that requires only the weights then has to collect many small tensors from many files. §4 shows what this can cost.

When you choose a checkpoint format, consider who will read it, because a format optimised for the writer transfers the cost to the readers.

Three checkpoint formats

The table compares three public checkpoint formats and the guarantees that each of them gives. DCP belongs to PyTorch, Orbax to JAX, and safetensors is a simple format for exported weights. Most teams select one of these formats and do not design their own.

| Question                  | DCP                                                                                                                         | Orbax                                                                                                    | safetensors                                                                  |
|:--------------------------|:----------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|
| Used for                  | training state                                                                                                              | training state                                                                                           | weights alone                                                                |
| Files                     | at least one from each process [PyTorch 2.16 distributed checkpoint, Distributed Checkpoint - torch.distributed.checkpoint] | one folder from each process [Orbax documentation, checkpoint format, PyTree Checkpoints]                | one or more                                                                  |
| Completion marker         | the metadata, written last [PyTorch 2.16 distributed checkpoint, Additional resources]                                      | a file whose name says so, “commit success” [Orbax documentation, checkpoint format, PyTree Checkpoints] | not described on the page cited                                              |
| Other numbers of machines | resharded while loading [PyTorch 2.16 distributed checkpoint, Distributed Checkpoint - torch.distributed.checkpoint]        | not described on the page cited                                                                          | parts of a tensor file can be read [safetensors documentation, Load tensors] |
| Later versions            | no guarantee of compatibility [PyTorch 2.16 distributed checkpoint, Additional resources]                                   | not stated on the page cited                                                                             | not stated on the page cited                                                 |

The function of the file in Orbax is inferred from its name. Sources: the documentation of the three formats (PyTorch 2.16 distributed checkpoint) (Orbax documentation, checkpoint format) (safetensors documentation).

The last row has a practical consequence. A training checkpoint depends on the software that wrote it. If it must remain readable, the weights should be exported, or the software archived with it.

Export the weights if they must remain readable for years, because training formats may change.

### Weights for serving and for reinforcement learning

New weights have to be transferred to the machines that generate text. This occurs in two different situations, and each has its own route.

**A release.** A finished model is stored as a file, and every replica, a running copy of the model on its own GPUs, reads it. With 810 GB of weights, a hundred replicas read 81 TB in total.A release to a hundred replicas \| 100 × 810 GB = 81 TB This load can be distributed over hours.

**Reinforcement learning.** Here a model learns from its own answers. One group of machines generates answers with the current weights, and another group trains on them. After a few steps the weights have changed, and the first group requires the new ones. A transfer through files adds latency. At Poolside the new weights are sent directly from GPU to GPU [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’], after every second step [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’], without intermediate storage. Other systems use a relay or a shared store (see Lecture 6.5 §4).

The two routes carry the same content under different contracts. The file of a release has a permanent name and may be retained for years, whereas the weights sent in reinforcement learning are soon replaced. For these the critical question is completeness: no single step of an answer should be computed with a mixture of old and new weights. A long answer may still begin with one version and end with the next, so the version has to be recorded with it (see Lecture 6.5 §4).

A release is a file read by many machines. In reinforcement learning new weights are required every few steps, so they are often sent directly from GPU to GPU.

The two routes side by side

The table compares the two routes for new weights by five of the questions of §2, and shows why teams often maintain both. The left column is our description of the usual practice, and the right one follows Poolside’s report (Abadji et al. 2026).

| Question     | Release                                                 | Reinforcement learning at Poolside                                                                                                                                 |
|:-------------|:--------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Name         | a version, permanent                                    | the current step, short-lived                                                                                                                                      |
| Format       | a file that many programs can read                      | tensors in memory, for one trainer and one inference engine                                                                                                        |
| Completeness | the release is announced only when the file is complete | a step in progress waits for the new weights, so no step mixes two versions [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’] |
| Load         | rare, with many readers                                 | every two steps, to two to three times as many GPUs as train [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’]                |
| Retention    | long                                                    | until the next update                                                                                                                                              |

Besides the old weights, one more object has to be discarded. A server stores intermediate results for each text that it is generating, called the KV cache. They were computed with the old weights and are invalid for the new ones. At Poolside each update therefore resets this cache [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’].

Everything computed from the old weights must be discarded when new ones arrive.

### What must travel with the weights

A model can give poor answers although its weights were transferred correctly, because the weights function only in combination with several other objects. If one of these differs between training and serving, no file is missing and no error is reported, but the quality of the answers degrades. How difficult such degradation is to detect was seen in 2025 with faults of another kind, such as requests routed to the wrong servers. Three faults in Anthropic’s serving infrastructure intermittently degraded the quality of answers between August and early September [Anthropic 2025, postmortem, ¶1]. Four objects have to match on both sides.

- **The chat template.** A chat model has learnt to expect its input in an exact text format, the chat template. Poolside warns that a missing newline or a trailing space can significantly degrade the deployed model [Abadji et al. 2026, Section 4.1 Special Tokens and Templates, ‘4.1.3 TITO and Chat Template Alignment’].
- **The tokenizer.** It converts text into the token numbers that the model reads. A different version converts the same sentence into different numbers.
- **The image preprocessing.** An image is divided into small squares, called patches, of a fixed size and in a fixed order. Trainer, evaluation, and server must apply the same rules.
- **The model code.** Trainer and server often contain separate implementations of the model [PyTorch 2026, TorchTitan and TitanRL post, TitanRL], which can differ in a detail.

A simple test covers all four: provide both sides with the same input, and compare the outputs. They need not agree to the last digit, so a small tolerance has to be allowed (see Lecture 1.5 §3). The inputs and reference outputs can be stored with the weights for every later user of the file.

Chat template, tokenizer, image preprocessing, and model code must match as well. Compare the outputs of both sides, because a mismatch causes no error message.

### Configurations, results, and their origin

The result of a run can be compared, reproduced, and explained only with the help of its records. Three things have to be recorded.

**The configuration** defines a run: the size of the model, its data, its settings, and the version of the code. It has to be complete, because a missing value is replaced by a default, and defaults change. At Poolside all inputs and settings of a run are expressed as code in a single repository [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.1 Experiments as Code’], and each run has a unique identifier [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.1 Experiments as Code’].

**The result** of an evaluation has little meaning without the procedure by which it was obtained. A team at Ai2 collected published scores of one model, Llama 2 7B, on one benchmark. Those obtained with the same general question format, as far as this is known, ranged from 43.2 to 53.1 [Gu et al. 2024b, Table 1]. The model was the same, but the procedures differed. Lecture 8.3 §1 follows the steps of such a procedure, and §3 there collects published effects.

**The origin** states what an object was produced from: a checkpoint names its run, and a score names its checkpoint. This record is called the lineage of an object. Poolside reports that every checkpoint, evaluation result, and deployed model can be traced back to the run that produced it [Abadji et al. 2026, Section 2.1 Factory Principles, ‘End-to-end Lineage’]. Such records must be made when the object is created (see Lecture 9.1).

Store each score with its procedure and each object with its lineage, because otherwise scores cannot be compared and objects cannot be traced.

## 4. One checkpoint through the stack

**In short.** ByteDance measured the time between the saving of a checkpoint and the result of its evaluation. The cycle took more than four hours, and more than half of this was spent on data transfer. The transfer achieved only about 5% of the capacity that the paper gives for the long-distance link, because the reader requested many small tensors, each of which took several round trips, and because it shared the link with other tasks. The remedy was to replicate the checkpoint in large pieces while it was still being saved. This was possible because evaluations are scheduled at a fixed interval, which the storage system now uses to start the transfer early.

This section follows one checkpoint from the trainer to its evaluation result, and determines where the time is spent. ByteDance has published the times for one checkpoint of its large model MM-L, which is trained on images and video as well as text (Chen et al. 2026 (OSDI)). No single system in this case was defective.

### From the trainer to the score

While MM-L is being trained, its checkpoints are evaluated in a second cluster, often in another data centre. The process has four parts. The trainer saves the checkpoint as many files, in the layout that suits it. The second cluster retrieves the files that it requires over the long-distance link [Chen et al. 2026 (OSDI), Section 3.1 Companion EvaluationWorkflow], merges them into complete tensors, and discards what an evaluation does not require [Chen et al. 2026 (OSDI), Section 3.1 Companion EvaluationWorkflow]. It reshards the result for its own machines, evaluates the model, and returns the scores.

| Step               |           Time |   Of this, I/O |
|:-------------------|---------------:|---------------:|
| Retrieve and merge |     2 h 03 min |     2 h 03 min |
| Reshard            |         18 min |         18 min |
| Evaluate           |     1 h 55 min |          4 min |
| **Whole cycle**    | **4 h 16 min** | **2 h 25 min** |

The times are from Table 3 of the paper, which counts the first two steps entirely as input and output of data (I/O), that is, reading, transferring, and writing. I/O accounts for about 57% of the cycle [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], and most of that is the merge, which reads about 2.6 TB [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. The evaluation itself takes less than half.

Training continues during these four hours. A step of MM-L takes about 18 seconds, so the trainer has completed about 850 further steps when the score arrives.Steps during one cycle \| 4 h 16 min = 15,360 s \| 15,360 s ÷ 18.17 s = 845 steps If the score reveals a regression, all of them may be lost. Faster GPUs for the evaluation would have shortened only the smaller part of the cycle.

Measure every step of a cycle before optimising one. Here data transfer accounted for more than half of the time.

### Why the transfer was slow

For the link between the two data centres the paper gives an available capacity of 60 Gbit/s [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], or 7.5 GB per second. It does not say whether this is the whole connection or the part that one reader can use. The maximum rate at which a link can transfer data is its *bandwidth*. The *throughput*, the rate actually achieved, was on average 0.36 GB per second in the first step, about 5% of the stated capacity, although the link was not defective. This step also writes the merged files to local storage [Chen et al. 2026 (OSDI), Section 3.1 Companion EvaluationWorkflow], so the transfer alone may have been somewhat faster.Average throughput of the first step \| 2,631 GB ÷ 7,380 s = 0.36 GB/s \| 60 Gbit/s ÷ 8 = 7.5 GB/s \| 0.36 ÷ 7.5 = 5%

A second property, the latency, matters when the reader waits for responses. The round-trip time is the time from sending a request to receiving the start of the response. Within one building it is around a millisecond or less. On this long-distance link it is about 100 milliseconds [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], a tenth of a second.

**A small example.** A reader requests 16 KB, waits for the response, and only then sends the next request. It receives ten responses per second, or 160 KB, and the link is idle almost all the time. If the reader requests 16 MB at a time, a thousand times as much, up to 160 MB can arrive per second. If it also keeps 50 such requests *outstanding*, that is, sent and not yet answered, the limit is 50 times higher again, at 8 GB per second. This exceeds the bandwidth of the link, so only a faster link would increase the throughput further.Three ways to read over the long-distance link \| One outstanding request of 16 KB: 16 KB ÷ 0.1 s = 160 KB/s \| One outstanding request of 16 MB: 16 MB ÷ 0.1 s = 160 MB/s \| 50 outstanding requests of 16 MB: 50 × 160 MB/s = 8 GB/s, more than the bandwidth of 7.5 GB/s

In general, let $n$ be the number of outstanding requests, $s$ the size of each, $\tau$ the time that a request waits for its response, and $B$ the bandwidth. The throughput $R$ cannot exceed the smaller of two limits:

$$
R \;\le\; \min\!\left(\frac{n\,s}{\tau},\; B\right).
$$

The first limit is set by latency, and the second by bandwidth. If a request requires several round trips, $\tau$ includes them all. Figure 2 shows both limits.

**Figure 2.** With small requests the reader spends most of its time waiting for responses, and a fast link remains almost idle. The throughput increases with the size of the requests until the link is *saturated*, that is, until its bandwidth is reached. *Try:* increase the size of each request from 1 MB to 128 MB. Then open “More settings” and set the round-trip time to 1 ms, as within one site. *Simplified:* all requests have the same size, eight are outstanding at once, each requires one round trip, and storage and protocol add no time. The values are examples and not those of the published transfer.

**What limited the transfer.** The authors identify two causes. The first is latency. Over 60% of the tensors in the checkpoint are smaller than 16 KB [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], and the program requested each tensor separately. Even when several requests were sent concurrently, each required several round trips [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. The second cause was contention, the competition of several tasks for the same link. On average 208 tasks shared the bandwidth between the centres [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], and the bandwidth available to one of them often fell below 1 GB per second [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. The authors regard latency as the dominant cause [Chen et al. 2026 (OSDI), Section 1 Introduction]. The paper does not state how many requests were outstanding, so the contribution of each cause cannot be calculated.

A reader that waits for many small responses cannot use the bandwidth of a long link. Request large pieces, and keep many requests outstanding.

#### How much data must be in flight (research level)

How many requests are sufficient to fill a link? With too few the link is partly idle, and beyond a certain number additional requests do not increase the throughput. The two limits of the formula determine the boundary between these cases.

**The derivation.** From here on $\tau$ is a single round-trip time. Assume that each request requires one round trip. It is then answered after the time $\tau$ at the earliest. If the reader always keeps $n$ requests outstanding, at most $n$ responses arrive in each round trip, and together they carry $n\,s$ bytes. The throughput is therefore at most $n\,s/\tau$, while the link allows at most $B$. The two limits are equal when

$$
n\,s \;=\; B\,\tau .
$$

The product on the right is the bandwidth-delay product. It is the amount of data that the link carries during one round trip, and the minimum that must be in flight, or on its way, to fill the link. For 7.5 GB per second and 100 milliseconds it is 750 MB. That corresponds to six requests of 128 MB, or about 47,000 of 16 KB.Data in flight to fill the link \| 7.5 GB/s × 0.1 s = 750 MB \| 750 MB ÷ 128 MB = 5.9 \| 750 MB ÷ 16 KB = 46,875 If only 1 GB per second is available, 100 MB are sufficient.

This amount is necessary but not always sufficient. If each request takes $k$ round trips, $k$ times as much is required. A few large requests also require more, because each takes time to transfer, and a single connection can have a limit of its own.

**Two lower bounds on the time.** The formula can be inverted. Reading $V$ bytes in $m$ requests takes at least

$$
t \;\ge\; \max\!\left(\frac{m\,k\,\tau}{n},\; \frac{V}{B}\right).
$$

For the transfer of MM-L the paper gives neither $m$, $k$, nor $n$, so only examples are possible. Assume 10,000 requests with three to seven round trips each. Sent one after another, they wait 50 to 117 minutes, and the upper value is close to the 2 h 03 min of the transfer. With 16 of them outstanding, only 3 to 7 minutes remain. The transfer of 2,631 GB takes 44 minutes at 1 GB per second and 110 minutes at 0.4.Two lower bounds for the transfer \| Latency, one request after another: 10,000 × 3 × 0.1 s = 50 min, and 10,000 × 7 × 0.1 s = 117 min \| Latency, 16 requests outstanding: 50 min ÷ 16 = 3 min, and 117 min ÷ 16 = 7 min \| Transfer: 2,631 GB ÷ 1 GB/s = 44 min, and 2,631 GB ÷ 0.4 GB/s = 110 min The result thus depends mainly on $n$. From the published values we cannot derive that latency dominated, as the authors found in their system.

On the system itself one measurement can distinguish the two causes: copy one large file over the same link at the same hour. If this transfer is fast, latency is the cause.

To fill a link, keep at least the product of bandwidth and round-trip time in flight.

### What was changed, and what the delay had cost

An obvious remedy would have been a faster link. It would have increased the bandwidth of each task, but it would not have reduced the latency. The team instead used information that was available in advance. Evaluations are scheduled at a fixed interval, typically every thousand steps [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization]. The trainer therefore always knew which checkpoint would be evaluated next, but the storage system did not.

The storage system was changed to use this regularity. It now begins to replicate such a checkpoint as soon as the trainer begins to save it [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization], in large pieces, and keeps the copy close to the machines that run the evaluations. In addition, if a run shows signs of an anomaly, its evaluation is allocated bandwidth before less urgent traffic [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization].

For MM-L the duration of the merge decreased by about 71% [Chen et al. 2026 (OSDI), Section 3.4 Evaluation], from 123 to about 36 minutes. If nothing else changed, the entire cycle would take 2 h 49 min.The cycle after the change \| 123 min × (1 − 0.708) = 36 min \| 256 min − 123 min + 36 min = 169 min = 2 h 49 min

The gain is larger than these minutes suggest, because the training cluster continues to compute until the result arrives. Over all 19 training tasks, delays in I/O had wasted 16,800 GPU-hours per regression, and afterwards 4,000 [Chen et al. 2026 (OSDI), Section 3.4 Evaluation]. For 156 regressions, 16,800 each amount to the 2.6 million GPU-hours of the introduction.From one regression to all of them \| 156 × 16,800 GPU-hours = 2.6 million GPU-hours

The trainer knew when the next evaluation was due. Sharing information that one side already has can be cheaper than a faster link.

## 5. What changes with size

**In short.** An interface that works in a small test can fail at full scale, because some loads grow faster than the number of machines or arrive simultaneously. After an interruption, every machine reads the checkpoint at the same moment. Our example uses the published amounts per machine at ByteDance and assumes 1,250 machines. If all of them read from the store, it must deliver about 760 TB. If one copy is read and broadcast, it delivers about 9 TB. Control traffic can scale even less favourably. If every machine requests information about every other, ten times the machines cause a hundred times the traffic. Both loads can be estimated in advance.

The bottleneck of §4 can be identified by measuring the times. Other faults remain hidden until the cluster grows. A stack is usually built and tested at a small scale, and later the same scripts and stores serve many more machines. Most loads then grow in proportion, and a larger budget covers them. Others grow faster or arrive simultaneously, so they pass the small tests and fail when the large job starts. This section describes both kinds, and then shows how to estimate them.

### Many readers at the same moment

The load on a checkpoint store is highest at a restart. No machine can continue before all have loaded their part of the model, so all of them read simultaneously.

They also read far more than was written. Large jobs train several replicas of the model in parallel, each on different data (data parallelism, Lecture 4.1). The replicas are identical [Wan et al. 2024, Section 4.1 Optimized Plan Generation], so only one is saved, and all machines share the work of writing it. At the restart the memory of every GPU has to be filled again.

**An example.** In a training run on text at ByteDance, each machine, or *host*, wrote 7 GB of a checkpoint and read 607 GB at a restart [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types] on average. If a host has 8 GPUs, 607 GB correspond to about 76 GB per GPU.Bytes loaded per GPU \| 606.57 GB ÷ 8 GPUs = 76 GB The paper does not state the number of hosts. We assume 1,250. The checkpoint then has a size of about 9 TB, which is consistent with the 5 to 10 TB that the paper reports for this model.Number of hosts consistent with the published size \| 5 TB ÷ 7.03 GB = 711 hosts \| 10 TB ÷ 7.03 GB = 1,422 hosts The hosts read about 760 TB, or 86 times as much.Bytes written and read \| Written: 1,250 × 7.03 GB = 8.8 TB \| Read: 1,250 × 606.57 GB = 758 TB \| 606.57 ÷ 7.03 = 86 The factor of 86 does not depend on our assumption. (The paper does not state whether some of the 607 GB were received from other machines. If so, the store delivered less.)

**Read once and broadcast.** The hosts of one replica read the checkpoint together and pass the parts on to all others over the fast network between them. With the values above, the store would deliver about 9 TB, regardless of the number of replicas in the job. Poolside restarts its jobs in this way, and an earlier checkpoint system of ByteDance also distributes the reads (see the box). Figure 3 compares the two methods for our example.

**Figure 3.** When a job restarts and every host reads its data from the store, the store must deliver many times the size of the checkpoint that it holds. If one replica reads the checkpoint and broadcasts it, the network between the hosts carries the remaining traffic. *Try:* double the number of hosts and compare the two bars. *Simplified:* the amounts per host are from ByteDance’s trace of a large text model. The number of hosts and 8 GPUs in each are assumed, because the paper does not state them, and the picture on the right is our calculation for another design. We assume that each host always requires the same amount, that all of it is read from the store on the left, and that the hosts of one replica of the model do the reading on the right.

**More copies in the store.** A store can also keep several copies of the files that all hosts request. This shortens the queue for each file, but the store still delivers every byte that is requested. Which method is preferable depends on which resource has spare capacity at the restart, the store or the network between the hosts.

Estimate what the store must deliver when all machines read simultaneously, because this can be many times the size of the checkpoint.

Two ways to relieve the store at a restart

The load on a store at a restart can be reduced by more copies of the files, or by reading once and broadcasting. The load is concentrated on a few *hot files*. Some, such as the manifest, are required by every process. In an experiment at ByteDance with 2,048 GPUs, 5% of the files accounted for 39% of the peak request load [Chen et al. 2026 (OSDI), Section 4.2 The Anatomy of an I/O Storm].

**More copies in the store.** The training program knows before a restart which files will be hot. At ByteDance it informs the store in advance [Chen et al. 2026 (OSDI), Section 4.3 Proactive Hotspot Prediction], and the store creates more copies of them. In the experiment, 128 copies reduced the loading time from 38 to 23 seconds [Chen et al. 2026 (OSDI), Section 4.4 Evaluation and Discussion].

**Read once and broadcast.** At Poolside one replica of the model reads the checkpoint and broadcasts the weights to all others [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Data Loading and Checkpointing’]. In ByteCheckpoint, a system that ByteDance published in 2024, the replicas divide the reads evenly among themselves, which avoids duplicates, and then exchange the parts [Wan et al. 2024, Section 4.1 Optimized Plan Generation].

|                                      | More copies                         | Read once, broadcast                              |
|:-------------------------------------|:------------------------------------|:--------------------------------------------------|
| Requests to one file                 | distributed over the copies         | few                                               |
| Bytes from the store, in our example | about 760 TB                        | about 9 TB                                        |
| Requirement                          | a store that accepts advance notice | a fast network with spare capacity at that moment |

If the store in our example delivers the 760 TB in the 110 seconds that loading took on average, it requires a throughput of 6.9 TB per second.Throughput at the restart \| 606.57 GB ÷ 109.79 s = 5.5 GB/s per host \| 1,250 × 5.5 GB/s = 6.9 TB/s The store that Meta used to train Llama 3 reaches a peak of 7 TB per second [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], so this load would use almost the full peak throughput of such a store.

ByteDance’s later paper gives reasons against unrestricted peer-to-peer transfer between any two machines. Several jobs share the network, and such traffic would disrupt the communication of the others [Chen et al. 2026 (OSDI), Q1: What if we used Peer-to-Peer (P2P) distribution for model loading?]. One slow machine would also delay the start of the entire job [Chen et al. 2026 (OSDI), Q1: What if we used Peer-to-Peer (P2P) distribution for model loading?]. The same paper names a broadcast of limited scope, or a combination of both methods, [Chen et al. 2026 (OSDI), Section 4.5 Future Directions] as a direction for the future. Meta uses an intermediate design, with spare memory in the GPU hosts as a distributed cache [Meta 2026, AI storage blueprint, Dealing With Spikes and Hot Spots], which serves on average 80% of all requests, not only of those at a restart [Meta 2026, AI storage blueprint, Dealing With Spikes and Hot Spots].

The texts that we hold do not compare these methods on the same job. If the store is shared with others and the network has spare capacity at the start, reading once is the natural choice. If other jobs load the network, copies in the store disturb them less.

More copies distribute the requests, whereas reading once and broadcasting also reduces the bytes that the store delivers.

### Messages that grow faster than the cluster

Besides data, the machines of a cluster exchange control traffic, short messages about which machines are present, which are busy, and where a service can be found. We call the services that maintain this information the *cluster manager*. In Kubernetes, a widely used one, they are named the control plane, but they are unrelated to the research control plane of §1. The messages are small, so they are easily omitted from a plan.

The difficulty lies in their number. Assume that every machine maintains a list of all machines, and that the list is sent to every machine when it changes. With 100 machines, 100 lists of 100 entries are sent, or 10,000 entries. With 1,000 machines it is a million.Entries sent after one change \| 100 × 100 = 10,000 \| 1,000 × 1,000 = 1,000,000 \| Ten times the machines, a hundred times the entries The traffic thus grows quadratically: ten times the machines cause a hundred times the traffic, and a test on a tenth of the cluster shows only a hundredth of the load.

**An example.** This occurred in a cluster of 7,500 machines at OpenAI. The traffic for such lists grew with the square of the number of machines and occasionally reached 1 GB per second or more [OpenAI, Kubernetes at 7,500 nodes, API servers]. A new version of the interface, which divides the list into small parts, reduced this load by a factor of 1,000 [OpenAI, Kubernetes at 7,500 nodes, API servers].

The same company had a serious outage of this kind in December 2024. A new monitoring service caused every machine to send requests to the cluster manager whose cost increased with the size of the cluster [OpenAI incident report, December 2024, ¶14]. Tests had not detected it, because the effect was strongest in the largest clusters, and addresses cached on each machine initially concealed the failure [OpenAI incident report, December 2024, ¶14]. Lecture 9.5 §3 analyses the outage.

If every machine requests information about every other, ten times the machines cause a hundred times the traffic, and a small test does not reveal it.

### Estimating an interface before it is built

Three quantities often show in advance whether an interface will be fast enough: the bytes, the requests, and the messages. Each is compared, at its peak load, with the capacity of the system.

**An example.** A team plans a cluster of 2,000 machines. A checkpoint of 5 TB is to be evaluated every hour in another building. The link is shared, and 1 GB per second is available for this task. All values are assumed.

- **Bytes.** Divide the volume by the bandwidth that is actually available. 5 TB at 1 GB per second take 83 minutes. The next checkpoint is saved after 60, so the transfers fall further and further behind. The team must transfer less, for example only the weights, or evaluate less often.
- **Requests.** Estimate the total latency. The round-trip time to the other building is assumed to be 10 milliseconds, a tenth of that in §4. If 100,000 tensors require two round trips each, they wait 2,000 seconds one after another, and 100 seconds with 20 requests outstanding. That is small compared with 83 minutes.
- **Messages.** Multiply the number of machines that send requests by the size of the response. If each machine requests a list of all machines once a minute, with 1 KB per entry, the responses amount to 67 MB per second. With 20,000 machines it would be 6.7 GB per second.

Three estimates for the planned cluster \| Bytes: 5 TB ÷ 1 GB/s = 5,000 s = 83 min \| Latency, one request after another: 100,000 × 2 × 0.01 s = 2,000 s \| Latency, 20 requests outstanding: 2,000 s ÷ 20 = 100 s \| Messages: 2,000 × 2,000 × 1 KB ÷ 60 s = 67 MB/s \| Messages with 20,000 machines: 20,000 × 20,000 × 1 KB ÷ 60 s = 6.7 GB/s

Estimate bytes, requests, and messages at peak load, and compare each with the capacity of the system.

Published sizes

The table lists published sizes as initial values for an estimate. All are reported by the companies themselves.

| Quantity                                                      | Value                                                                                                                                                 | Company                                           |
|:--------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------|
| GPUs in one training job                                      | 16,000 [Frontier Pre-training at Microsoft AI, ¶10]                                                                                                   | Microsoft (Frontier Pre-training at Microsoft AI) |
|                                                               | 6,144 [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘3.1.1 Training Recipe’]                                                              | Poolside (Abadji et al. 2026)                     |
| Checkpoint                                                    | 7.7 TB, every 250 steps of pretraining [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’]                            | Reflection (Team et al. 2026c)                    |
|                                                               | 14.5 TB, every 2 steps of reinforcement learning [Team et al. 2026c, Section 6.7 Fault Recovery, ‘6.7.3 Asynchronous Checkpointing’]                  | Reflection (Team et al. 2026c)                    |
| Store for one training project                                | 240 PB, 2 TB/s sustained, 7 TB/s peak [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’] | Meta (Grattafiori et al. 2024)                    |
| Read throughput of a store                                    | 8 TB/s [An et al. 2024b, VI-B High-Throughput Distributed File System: 3FS, ‘VI-B 2 3FS Storage Node Hardware’], from 180 servers                     | DeepSeek (An et al. 2024b)                        |
| Link between data centres, whole or for one reader not stated | 60 Gbit/s [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]                                                                       | ByteDance (Chen et al. 2026 (OSDI))               |
| Scheduling attempts                                           | 100,000 a day [Choudhury et al. 2024 (MAST), Section 5.1 ML TrainingWorkload Statistics]                                                              | Meta (Choudhury et al. 2024 (MAST))               |
| Tokens served                                                 | more than 100 billion a day [Qin et al. 2025 (Mooncake, FAST), Section 1 Introduction]                                                                | Moonshot AI (Qin et al. 2025 (Mooncake, FAST))    |

The stores of Meta and DeepSeek are from 2024, and the other rows are from 2024 to 2026.

Use each value on its own, because values from different companies and years do not describe one system.

## 6. Building and running a stack

**In short.** Training programs and file formats are freely available, whereas machines, storage, and records are mostly left to the team. An interface requires one owner, and the heaviest consumer of the object should write its test. When every component appears healthy but the system as a whole is slow or incorrect, compare what one side sent with what the other received. To decide what to improve, first eliminate the risks that could stop the entire run, and then begin at the interface where most GPU-hours are lost.

Few teams can build nine systems, and few need to. Many components can be adopted from others, and the remaining work lies at the interfaces between the adopted parts. This section describes what open projects provide, who should be responsible for an interface, how a faulty one is identified, and how to decide what to improve next.

### What open projects provide

A team that starts today finds mature free software for some components and little for others. The projects in the table are examples, and the last column is the more important one.

| Component              | What can be adopted                                           | What is left to the team                               |
|:-----------------------|:--------------------------------------------------------------|:-------------------------------------------------------|
| Trainer                | training programs such as torchtitan and Megatron-LM          | little, apart from the configuration                   |
| Checkpoint store       | formats such as DCP, Orbax, and safetensors                   | the retention policy                                   |
| Data platform          | data loaders for prepared data                                | selecting, filtering, and mixing the data              |
| Evaluation service     | evaluation frameworks such as OLMES and Inspect               | triggering the evaluations, and collecting the scores  |
| Serving fleet          | inference engines such as vLLM, for each replica              | many replicas, and the routing of requests among them  |
| Sandbox service        | programs that run agents in isolated environments             | the machines for them                                  |
| Scheduler              | Slurm, Kubernetes                                             | quotas and priorities                                  |
| Storage system         | rented stores, or free software                               | capacity, throughput, and protection against data loss |
| Research control plane | Marin, which keeps records of its runs, or a rented dashboard | the complete recording of every run                    |

Training programs have similar requirements in every organisation, so many organisations can improve one version together. Storage and quotas, in contrast, depend on the hardware and the practices of a single organisation.

Adopt existing trainers and formats, which are freely available, and allocate your own effort to machines, storage, and records.

Eight open projects

The table shows what eight open projects cover. They draw the boundaries of their components differently, so two of them can overlap or leave a gap. The entries follow their own documentation, or for K2-Horizon the technical report, as read in December 2026. Such details change within months.

| Project                                                                           | What it covers                                                                                                                                                                                                         | What it leaves to others                                                                                                                                                                                   |
|:----------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| torchtitan (torchtitan README)                                                    | pretraining, fine-tuning, and reinforcement learning [torchtitan README, ¶7]                                                                                                                                           | scheduler, display of metrics [torchtitan README, Features]                                                                                                                                                |
| Megatron-LM (NVIDIA, Megatron-LM README)                                          | building blocks for training programs [NVIDIA, Megatron-LM README, About], also a server [NVIDIA, Megatron-LM README, Project Structure]                                                                               | scheduler and records not listed                                                                                                                                                                           |
| MaxText (MaxText documentation, architecture)                                     | training on JAX, with Orbax checkpoints [MaxText documentation, architecture, State management and persistence (checkpointing.py)]                                                                                     | the set-up of the cluster [MaxText documentation, architecture, Simple local or distributed execution]                                                                                                     |
| OLMo-core and Open Instruct (Olmo Team 2025 (Olmo 3)) (Ai2, open-instruct README) | mainly pretraining in one, and post-training in the other [Olmo Team 2025 (Olmo 3), ¶3]                                                                                                                                | evaluation, in a project of its own [Ai2, open-instruct README, Training Open Instruction-Following Language Models]                                                                                       |
| Marin (Marin README) (Marin tutorial, training a model)                           | data, training, and evaluation [Marin README, \<img alt="Marin" src="docs/design/marin-logo.svg" height="36" align="top"\> Marin], records, and a scheduler [Marin tutorial, training a model, Running the experiment] | storage                                                                                                                                                                                                    |
| K2-Horizon (Team et al. 2026g)                                                    | training, reinforcement learning, and evaluation [Team et al. 2026g, Section 1 Introduction]                                                                                                                           | scheduler (Slurm) [Team et al. 2026g, Section 3.2 Infrastructure, ‘Compute environment’], and parts of reinforcement learning, such as running agents in their environments [Team et al. 2026g, Figure 38] |
| prime-rl (Prime Intellect, prime-rl repository)                                   | training, reinforcement learning, evaluation, and a dashboard [Prime Intellect, prime-rl repository, Overview]                                                                                                         | scheduler, generation of answers (vLLM)                                                                                                                                                                    |
| vLLM (vLLM documentation, architecture)                                           | running the model [vLLM documentation, architecture, Engine Core Process] and answering requests                                                                                                                       | training. Routing between separate fleets is not listed                                                                                                                                                    |

**Conversion.** Training projects often store their checkpoints in a format of their own. To exchange models, they convert between it and the common format of Hugging Face. (torchtitan can also read and write that format directly [torchtitan README, Features].) The conversion program has to implement both formats. In MaxText, the scripts that import an external model must map the names and the structure of the weights [MaxText documentation, architecture, A hub for open-source model training]. An error in this mapping can produce a file that opens without an error message and a model whose answers are degraded.

**Boundaries move.** torchtitan now covers reinforcement learning [PyTorch 2026, TorchTitan and TitanRL post, TitanRL], while Ai2 refers users of its post-training project to a separate one for evaluation. We expect code to be integrated where two sides must agree in every detail, and to be separated where many different users require it. Lecture 9.2 examines the design of such projects.

Projects are usually connected by converting checkpoints, so the conversion requires a test.

### Who is responsible for an interface

A component usually has a team that knows its responsibilities, whereas an interface lies between two teams. If a checkpoint arrives late, the training team can state that it was saved in time, and the evaluation team that it was evaluated immediately. Both are right, and the fault remains.

The reports that we read say much about how machines are allocated to teams (see the box). None of them names the owner of an interface. The following is therefore our own proposal, and it has not been tested.

- **One owner.** The team that produces an object is responsible for its format, because this team can change it.
- **A test by the heaviest consumer.** The team that reads the object most writes an acceptance test, because it bears the cost first. The format may change only if this test passes.
- **At full scale.** The test uses a real object, over the real link, and it reports the time. A test with a small file would have revealed little in the case of §4.

In that case the training team would own the checkpoint, and the evaluation team would supply the test: read a full checkpoint from the other data centre within half an hour. With a transfer time of two hours, the test would have failed. Lecture 9.8 §4 treats handovers between teams.

Assign each interface one owner, and let its heaviest consumer write the test, because this team bears the cost first.

Documented divisions between teams

The table shows what five reports say about the division of work between teams. Each report covers only a part of it.

| Organisation                                     | What is documented                                                                                                                                                                                                                                                                               |
|:-------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Meta (Choudhury et al. 2024 (MAST))              | Teams have a quota of machines [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta]. Above it they may run at the lowest priority and can be preempted, that is, stopped in favour of others [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta]. |
| OpenAI (OpenAI, Kubernetes at 7,500 nodes)       | One team runs the clusters [OpenAI, Kubernetes at 7,500 nodes, Our workload], and the research teams have shares of them [OpenAI, Kubernetes at 7,500 nodes, Team taints], and can borrow unused capacity from each other [OpenAI, Kubernetes at 7,500 nodes, Team taints].                      |
| ByteDance (Chen et al. 2026 (OSDI))              | Storage, training infrastructure, and pretraining are three teams [Chen et al. 2026 (OSDI), Acknowledgments]. Their responsibilities are not stated.                                                                                                                                             |
| Poolside (Abadji et al. 2026)                    | Research and production share one codebase [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.2 Composable, Decoupled Components’].                                                                                                                                                       |
| Ai2 and Google Cloud (Ai2 and Google Cloud 2026) | Ai2 designed the model, the training data, and the evaluations [Ai2 and Google Cloud 2026, ¶10]. Google Cloud provided the machines, helped with the design, and improved the training software [Ai2 and Google Cloud 2026, ¶10].                                                                |

The paper by ByteDance names the teams only in its acknowledgements. It describes the information that passes from the training program to the store, but not which team is responsible for it.

The allocation of machines to teams is well documented, whereas the ownership of interfaces is not documented at all.

### Finding the faulty interface

Each component has its own metrics, and all of them can appear normal while the system as a whole is slow or incorrect. The fault then probably lies at an interface. To locate it, measure across the boundary: compare what one side sent, and when, with what the other side received, and when.

| Symptom                                                   | Likely cause                                         | First test                                                                        |
|:----------------------------------------------------------|:-----------------------------------------------------|:----------------------------------------------------------------------------------|
| GPUs are often idle at the start of a step                | the data arrive too late                             | run some steps with synthetic data held in memory                                 |
| A transfer is far slower than the bandwidth of the link   | latency of many small requests, or contention        | copy one large file over the same link                                            |
| Normal in small tests, but slow at full scale             | a load that grows faster than the number of machines | repeat at a quarter and at half the scale, and compare                            |
| The quality of answers degrades, without an error message | chat template, tokenizer, or code differ             | give both sides the same input, and identify differences beyond a small tolerance |
| A result cannot be reproduced                             | the record is incomplete                             | reproduce it from the record alone                                                |

**The case of SmolLM3.** Within hours of the launch, the training throughput fell steeply, and single sharp drops recurred [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. This had not occurred in the test runs. The team listed the differences from them: more data, more steps, and possibly the state of the hardware. The metrics showed that the large fall correlated with spikes in the latency of disk reads [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. Other teams used the same shared store. When it is full, it evicts files that have not been read for a while to a remote store. During the run it had begun to evict parts of the training data, which then had to be retrieved again [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. In the terms of §2, the question of retention had remained open: the store was free to evict the files, and the trainer relied on them.

The team moved the data to the local disks of the nodes, but the single drops continued [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. A test on a single node reproduced the same drops, regardless of which node was used, which ruled out the hardware as the cause [Hugging Face, Smol Training Playbook, \[Scaling Surprises\](https://huggingfacetb-smol-training-playbook.hf.space/#scaling-surpri…]. Only the number of steps remained. The data loader built one index whose size grew with the number of steps [Hugging Face, Smol Training Playbook, Long run (3.2M steps)], and its increasing use of memory caused the drops [Hugging Face, Smol Training Playbook, Long run (3.2M steps)]. Two faults had thus produced a similar symptom, and the repair of the first did not prove that it was the only one.

Compare what one side sent with what the other received. After each repair, verify that the symptom has disappeared.

### Deciding what to build next

The most frequent complaint is a poor criterion for what should be improved first. A slow evaluation is noticed every day, while a missing backup is noticed only on the day of the failure. Five steps give a better order. They are our own, because the reports do not say how laboratories decide.

1.  List the interfaces, and for each the object that passes.
2.  Estimate the peak load, and compare it with the capacity of the system (§5).
3.  Estimate the GPU-hours lost each month because of this interface.
4.  Determine whether one side already has information that would help the other (§4).
5.  Eliminate first the risks that could stop the entire run, such as a restart that has never been tested. Then begin where most GPU-hours are lost.

**An example.** A team has 1,000 GPUs and has tested its restart. All values are assumed. The job is interrupted four times a month, and each restart takes 30 minutes, which costs 2,000 GPU-hours. Evaluation results arrive four hours late, and once a month they would have stopped a degraded run, which costs 4,000. The configurations of runs are not recorded, and once a month a result must be reproduced, which occupies 200 GPUs for three days and costs 14,400.GPU-hours lost each month in the example \| Restarts: 4 × 0.5 h × 1,000 GPUs = 2,000 GPU-hours \| Late evaluation results: 4 h × 1,000 GPUs = 4,000 GPU-hours \| Reproduced runs: 200 GPUs × 72 h = 14,400 GPU-hours Probably the cheapest of the three improvements, a file with the configuration of every run, saves the most.

First eliminate the risks that could stop the entire run. Then begin where most GPU-hours are lost.

## 7. Summary

**In short.** A stack consists of components and of the interfaces between them, and much compute and quality is lost at the interfaces. Document what both sides rely on, estimate the peak load before building, measure across the boundary, and assign every interface an owner.

- **Components.** A large laboratory requires nine components in our map, and a small team can cover most of them with existing tools. Separate two functions only if they require different machines, serve different users, or change at a different pace.
- **Interfaces.** Both sides must know the name, format, completeness, compatibility, load, retention, and owner of an object. A completion marker that is written last shows that the object is complete.
- **Objects.** The trainer requires its exact position in the data. A checkpoint has more readers than the trainer that writes it. Weights require the matching chat template, tokenizer, image preprocessing, and model code. A result requires its procedure and its lineage.
- **Throughput.** Latency prevents a reader of many small tensors from using the bandwidth of a long link, and training continues without the result. Large requests, many of them outstanding, and an early start of the transfer all help.
- **Scale.** Some loads arrive simultaneously, and others grow with the square of the number of machines. Both appear harmless in a small test, but they can be estimated.
- **Work on a stack.** If every component appears healthy and the system does not, the fault probably lies at an interface. First eliminate the risks that could stop the entire run, and then improve the interface where most GPU-hours are lost.

## 8. Open questions

- **Can one checkpoint format suit all its readers?** ByteDance’s authors suggest packing small tensors into contiguous blocks and separating the optimizer state from them [Chen et al. 2026 (OSDI), Section 3.5 Future Directions]. They do not state what this would cost the writer.
- **Will the transfer of weights become a component of its own?** Zhou and others argue in a preprint of 2026 that tensors, such as weights, checkpoints, and caches, should be managed by an independent layer [Zhou et al. 2026c, 1. Introduction]. Whether a large laboratory uses such a layer in production is not reported in the texts that we hold.
- **In which order do stacks develop?** The reports describe established stacks. They do not state when a team separated its systems, or what this cost.

## 9. Check yourself

**Explain**

1.  Why is a training checkpoint several times larger than the finished model? Which other reader of a checkpoint would prefer the smaller form?
2.  A transfer over a link with a bandwidth of 7.5 GB per second achieves 0.36. No component is defective. How is this possible?

**Estimate**

3.  A reader requests 1 MB at a time and keeps 16 requests outstanding. The round-trip time is 100 milliseconds, and the bandwidth of the link is 7.5 GB per second. What throughput can it reach at most? Which helps more, twice the bandwidth or requests of 16 MB?
4.  A monitoring program runs on every machine and requests a list of all machines once a minute. In a test with 100 machines the cluster manager delivers 1 MB per minute. How much is it with 5,000 machines?

**Diagnose**

5.  After an update of the inference engine, the answers of a model are slightly worse. The weights are the same, and no error is reported. What do you check first?
6.  The transfer of a checkpoint takes three hours, in the morning and in the evening. A colleague copies one large file over the same link. In the morning it reaches the full bandwidth, in the evening a tenth of it. What do you conclude?

**Decide**

7.  Your team evaluates its checkpoints inside the training cluster. A separate evaluation cluster is proposed. Which information do you require before you agree?
8.  A job with 2,000 GPUs restarts slowly, because all machines read the checkpoint simultaneously. You can create more copies in the store, or read once and broadcast. Which load does each method reduce, and what determines the choice?

Answers

1.  The run also requires the optimiser state, which holds several values for every weight, and its position in the data. An evaluation requires only the weights (background).
2.  The transfer is limited by latency. If the reader requests many small tensors, most of the time passes between request and response, and the link is idle. Contention with other tasks on the same link can reduce the available bandwidth as well (§4).
3.  16 × 1 MB ÷ 0.1 s = 160 MB per second, about 2% of the bandwidth. A faster link changes nothing, because latency sets the limit. Requests of 16 MB allow 2.56 GB per second, sixteen times as much (§4).
4.  The load grows with the square of the number of machines. 5,000 is 50 times 100, so the load is 2,500 times as large, or 2.5 GB per minute (§5).
5.  Give the old and the new engine the same input, and compare the outputs. If they differ by more than a small tolerance, compare the chat template, the tokenizer, the image preprocessing, and the model code (§3).
6.  The transfer is limited by the latency of small requests, since it takes just as long when the link is free. Contention does not limit it yet, because even the tenth that is available in the evening is sufficient for it. Larger requests help at both times. In the evening the gain ends at this tenth, unless the transfer is given priority or scheduled at another hour (§4, §6).
7.  Whether the evaluations can run on other, cheaper machines, and whether they measurably disturb the training. Then the cost of the new interface: the size of a checkpoint, how often it must be transferred, over which link, and who will own this transfer (§1, §6).
8.  More copies distribute the requests, but the store still delivers every byte. Reading once reduces the bytes from the store and loads the network between the hosts. The choice depends on which of the two has spare capacity at the restart, and on whether other jobs would be disturbed (§5).

## 10. Limits of the evidence

**In short.** The map, the seven questions, and the recommendations are our own. The numbers are mostly reported by the companies that operate the systems, and each describes one system at one time.

The texts that we hold do not compare two designs of a stack for the same work. The lecture can therefore show which faults occurred in single cases and why, but it cannot prove that one division into components is better than another. Two limitations are the most important.

- **Much rests on one paper.** The case of §4 and the restart in §5 are from the same study by ByteDance. Most of its times were measured in production, and those for additional copies in the store in an experiment. The authors of the measurements had also developed the remedy.
- **Large stacks are documented only in part.** The map combines components from different companies and years.

Treat the map as our proposal, and each number as an example from one system.

Table of evidence

The table lists each main result of the lecture with its source.

| Result                                                      | Source                    | Kind of source                          | Year         |
|:------------------------------------------------------------|:--------------------------|:----------------------------------------|:-------------|
| Stack and faults of SmolLM3                                 | Hugging Face, handbook    | account by the team                     | 2025         |
| Cycle of 4 h 16 min, 156 regressions, 2.6 million GPU-hours | ByteDance, OSDI           | measured in production, by the operator | 2026         |
| Hot files at a restart, gain from more copies               | ByteDance, OSDI           | experiment on 2,048 GPUs                | 2026         |
| Reasons for resharding a checkpoint                         | ByteDance, ByteCheckpoint | count over six months                   | 2024         |
| Store for Llama 3                                           | Meta                      | technical report                        | 2024         |
| Cache in the memory of GPU hosts                            | Meta                      | company post                            | 2026         |
| Quotas and number of jobs                                   | Meta, MAST                | paper by the operator                   | 2024         |
| Data service, transfer of weights, records                  | Poolside, Laguna          | technical report                        | 2026         |
| Control traffic in a cluster of 7,500 machines              | OpenAI                    | company post                            | 2021         |
| Outage caused by a monitoring service                       | OpenAI                    | incident report                         | 2024         |
| Platform for sandboxes                                      | DeepSeek-V4               | technical report                        | 2026         |
| Two groups of machines, files of tokens                     | Apertus                   | experience report                       | 2026         |
| Differences between published scores                        | OLMES                     | paper                                   | 2024         |
| Formats and open projects                                   | their documentation       | primary documentation                   | read in 2026 |
| Bound on the throughput over a long link                    | our formula               | upper bound, not measured               | –            |
| Nine components, seven questions, five steps                | this lecture              | our synthesis                           | –            |

**Where the sources agree.** ByteDance evaluates on older machines, separate from training. The developers of the open model Apertus did the same. They used a partition of older GPUs [Coles et al. 2026, II-C The Machine Learning Platform] mainly for data preprocessing, evaluation, and inference [Coles et al. 2026, II-C The Machine Learning Platform]. Poolside and OpenAI both reached the limits of their cluster managers, and both changed what passes through them.

**Where they differ.** DeepSeek developed a store for its requirements, while ByteDance adapted its existing one. For restarts there are several methods, even within one company (box in §5), and these texts do not compare them by measurement.

**Where a source disagrees with itself.** The paper by ByteDance gives the reduction from 16,800 to 4,000 GPU-hours per regression in one place, and per evaluation in its summary. The total of 2.6 million for 156 regressions agrees with the first reading (§4), which is used here.

## Further reading

- Chen et al. (2026), on ByteDance’s data pipelines: the source of the case in §4, with measurements from production (Chen et al. 2026 (OSDI)).
- Hugging Face, *The Smol Training Playbook* (2025): the stack of a small team, and the faults in the first days of its run (Hugging Face, Smol Training Playbook).
- Wan et al., *ByteCheckpoint* (2024): a checkpoint system designed for several training frameworks and many readers (Wan et al. 2024).
- *Laguna M.1/XS.2 Technical Report* (2026), section 2: the most detailed account of a research control plane that we found (Abadji et al. 2026).
- OpenAI, *Scaling Kubernetes to 7,500 nodes* (2021): the limits that a cluster manager reaches as the cluster grows (OpenAI, Kubernetes at 7,500 nodes).

## References

- Abadji et al. 2026. Laguna M.1/XS.2 Technical Report. https://arxiv.org/abs/2605.27605
- Ai2 and Google Cloud 2026. Training the next Olmo with Google Cloud TPUs. https://huggingface.co/blog/allenai/google-cloud-neurips
- Ai2, OLMES README. allenai/olmes. https://github.com/allenai/olmes
- Ai2, open-instruct README. allenai/open-instruct. https://github.com/allenai/open-instruct
- An et al. 2024b. Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning. https://arxiv.org/abs/2408.14158
- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Chen et al. 2026 (OSDI). Teaching The Old Dog New Tricks: Building Efficient Data Pipelines for Large-Scale LLM Pre-training (Operational Systems). https://www.usenix.org/system/files/osdi26-chen-luofan.pdf
- Choudhury et al. 2024 (MAST). MAST: Global Scheduling of ML Training across Geo-Distributed Datacenters at Hyperscale. https://www.usenix.org/system/files/osdi24-choudhury.pdf
- Coles et al. 2026. An Engineering Journey Training Large Language Models at Scale on Alps: The Apertus Experience. https://arxiv.org/abs/2604.12973
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Gu et al. 2024b. OLMES: A Standard for Language Model Evaluations. https://arxiv.org/abs/2406.08446
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Inspect documentation, log files. Inspect. https://inspect.aisi.org.uk/eval-logs.html
- Marin README. marin-community/marin. https://github.com/marin-community/marin
- Marin tutorial, training a model. marin-community/marin: docs/tutorials/train-an-lm.md. https://github.com/marin-community/marin/blob/main/docs/tutorials/train-an-lm.md
- MaxText documentation, architecture. Architecture overview. https://maxtext.readthedocs.io/en/latest/reference/architecture/architecture_overview.html
- Meta 2026, AI storage blueprint. Meta’s AI Storage Blueprint at Scale. https://engineering.fb.com/2026/07/01/data-infrastructure/metas-ai-storage-blueprint-at-scale/
- NVIDIA, Megatron-LM README. NVIDIA/Megatron-LM. https://github.com/NVIDIA/Megatron-LM
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OpenAI incident report, December 2024. . https://status.openai.com/incidents/ctrsv3lwd797
- OpenAI, Kubernetes at 7,500 nodes. Scaling Kubernetes to 7,500 nodes. https://openai.com/index/scaling-kubernetes-to-7500-nodes/
- Orbax documentation, checkpoint format. Checkpoint Format Guide. https://orbax.readthedocs.io/en/stable/guides/checkpoint/checkpoint_format.html
- Prime Intellect, prime-rl repository. PrimeIntellect-ai/prime-rl. https://github.com/PrimeIntellect-ai/prime-rl
- PyTorch 2.16 distributed checkpoint. Distributed Checkpoint - torch.distributed.checkpoint. https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html
- PyTorch 2026, TorchTitan and TitanRL post. TorchTitan Update: New SOTA Models, Performance at Scale, TitanRL. https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/
- Qin et al. 2025 (Mooncake, FAST). Mooncake: Trading More Storage for Less Computation - A KVCache-centric Architecture for Serving LLM Chatbot. https://www.usenix.org/system/files/fast25-qin.pdf
- safetensors documentation. Safetensors. https://huggingface.co/docs/safetensors/index
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Team et al. 2026g. K2-Horizon: A Frontier Fleet of Open Source Language Models. https://arxiv.org/abs/2611.21003
- torchtitan README. pytorch/torchtitan. https://github.com/pytorch/torchtitan
- vLLM documentation, architecture. Architecture Overview¶. https://docs.vllm.ai/en/latest/design/arch_overview/
- Wan et al. 2024. ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development. https://arxiv.org/abs/2407.20143
- XManager README. google-deepmind/xmanager. https://github.com/google-deepmind/xmanager
- Zhou et al. 2026c. TensorCast: The Missing Tensor Management Layer in Large Language Model Infrastructure. https://arxiv.org/abs/2608.06007
