# Reference architecture of the training and serving stack

Source: https://xserban.github.io/folia/frontier-systems/posts/f0-2-reference-architecture/ · Version 0.15 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture describes the systems with which large language models are trained, evaluated, and served: the scheduler, the trainer, the data platform, the storage, the evaluation service, the serving fleet, and the services around them. It explains how each works in outline and how they depend on each other. A reference architecture is a general plan of such systems, which represents no particular organisation. Select a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked examples and one formula), or Research (adds one derivation, on the amount of data that must be in flight to use the full bandwidth of a long-distance link). Folded boxes contain comparisons, tables, and further examples, and the text can be understood without them. Lecture 0.1 describes the stages of a model’s life and is recommended as preparation.*

## Introduction

Training a large language model requires more than the software that updates its weights. The data have to be prepared and delivered, hundreds or thousands of processors have to be reserved and monitored, the state of the run has to be stored, and the model has to be evaluated while it is still being trained. Afterwards the finished model has to answer the requests of its users. Each of these tasks has a system of its own, and together these systems are called the *stack*. Lecture 0.1 followed a model through the stages of its development in time. This lecture describes the systems that carry out the work: what each of them does, how it works in outline, what it needs from the others, and how it fails.

A fault in one system often becomes visible in another. A trainer waits because a file has been removed from the storage. A job stands still because one node of hundreds has failed. A regression, a point at which the model has become substantially worse, is reported hours too late because the checkpoint, the saved state of the run, travelled slowly to its evaluation. The last case has been measured. In 30 days of pretraining at ByteDance, delays in reading, transferring, and writing data wasted about 2.6 million GPU-hours [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], by the company’s own estimate. Whoever trains, evaluates, or serves a model therefore needs a picture of the whole stack, also if they work on one part of it only.

**Running examples.** Two published cases are used throughout the lecture. SmolLM3, a small model by Hugging Face, shows which systems a single team requires and how they work together during a run. MM-L, a large multimodal model at ByteDance, shows what changes with scale, and how much time can be lost between two systems.

**Outline.** The background explains three terms: the job, the interface, and the checkpoint. §1 gives an overview of a stack. §2 describes the main systems one after another, and §3 shows how they work together during a run. §4 asks what two systems have to agree on, and §5 examines one interface in depth. §6 treats what changes with scale, and §7 how a team builds a stack and locates its faults.

**To remember.** For each system of a stack, learn three things: its function, what it needs from the others, and how its failure appears to them. The cause of a fault often lies in another system than the one in which it is noticed.

## Background: jobs, interfaces, and checkpoints

**In short.** A training job consists of many processes, usually one for each GPU, on many nodes. A component is a system that can be operated and replaced on its own, and an interface is the agreement between two components about what passes between them. A checkpoint is the saved state of a run. It is several times larger than the weights alone, because a run requires more than the weights to continue.

Three terms occur in every section of this lecture. Readers who know what a job, an interface, and a checkpoint are can continue with §1.

### Jobs, nodes, and processes

A *run* is the training of one model as the team plans it. The machines execute it as a *job*, one start of the training software on a set of machines. A long run consists of several jobs, because it is interrupted and started again.

Each machine is a *node*, one server with its accelerators, usually eight GPUs (some papers call it a host). On each GPU runs one *process*, and the processes are numbered, so that each knows its share of the work. This number is called the rank. A job on 48 nodes with eight GPUs each thus has 384 processes, which exchange data over the network. One update of the weights is a *step*. All processes take part in every step.

**To remember.** A training job is one computation that is divided over many processes. It differs in this from a service, whose machines work independently of each other.

### Components and interfaces

The systems of a stack are developed by different teams, or come from different projects, and have to work together. A component is a system that can be operated, changed, and replaced on its own. The storage system is one, and the trainer, the system that updates the weights, is another. A library that is loaded by the trainer is not a component in this sense. An *interface* is the boundary at which two components meet, together with the interface contract, the agreement on which both sides rely.

**An example.** The data platform converts text into tokens, stores each as a number, and writes the numbers one after another into files. The trainer reads these files. The two systems need not know how the other works, and either can be replaced, as long as both follow the same contract. The contract states how many bytes a number occupies. If the data platform writes 4 bytes for each token and the trainer reads 2, the file opens without an error, and the model is trained on meaningless numbers. The format alone is not sufficient either. The file can be in the right format and still be incomplete, outdated, or prepared for another tokenizer.

**To remember.** An interface is more than a file format. Verify also that the object is complete, recent enough, and intended for this model.

### What a checkpoint contains

The third term is the object that connects most systems of a stack. A training checkpoint is the state of a run, saved so that the run can resume after an interruption. The *weights* are the parameters of the model, and they are only one part of this state. The optimiser, the algorithm that updates the weights, maintains further values for every parameter, called the optimiser state. The checkpoint also records the position that the run has reached in its data. Without these parts training could be restarted from the weights, but it would not continue in the same way.

**A worked size.** Llama 3 405B has 405 billion parameters. In a common configuration the optimiser state holds three values of 4 bytes for each of them: a copy of the weight in higher precision, and two running averages of its gradient and squared gradient (see Lecture 1.1 §3). These alone occupy about 4.9 TB. Inference, the use of the finished model, requires only the weights. At 2 bytes per parameter these are about 810 GB, one sixth as much. (During training the GPUs hold more, about 16 bytes per parameter, see Lecture 1.1 §3.)

> **Calculation.** Two sizes of the same model: Optimiser state: 405 billion × 3 × 4 bytes = 4.86 TB; Weights: 405 billion × 2 bytes = 810 GB; 4.86 TB ÷ 810 GB = 6

The smaller form is called an exported checkpoint in this lecture. The two also differ in layout. A training checkpoint consists of many files, because each process of the training job writes its own part, whereas an exported checkpoint is arranged so that other systems can read it.

**To remember.** A training checkpoint is several times larger than the weights, so transfer only the weights to a reader that requires nothing else.

## 1. Overview of a stack

**In short.** Our reference architecture, a general plan of a stack, has nine components in three groups. The scheduler and the storage system are shared infrastructure. The data platform, the trainer, the checkpoint store, and the serving fleet produce the model and serve it. The evaluation service, the sandbox service, and the research control plane evaluate the model and track the work. A small team requires most of these functions too, but it can cover many of them with existing tools. A function should become a separate system when it requires different machines, serves different users, or changes at a different pace.

A company that develops large models operates many internal systems, and their names seldom explain why each exists. The requirements behind them already appear when one team trains one small model. We therefore begin with such a team. We then present a reference architecture, a general plan of a large stack that represents no particular organisation, and discuss when a function should become a separate system. §2 describes each system by itself.

### A small stack: SmolLM3 on 384 GPUs

SmolLM3 has 3 billion parameters. Hugging Face trained it on 384 GPUs in 48 nodes for nearly a month [Hugging Face, Smol Training Playbook, The Training Marathon], a node being one server with its GPUs, and documented the work in a public handbook. Apart from the trainer, the system that updates the weights, the team required five functions.

- **Scheduling.** All nodes had to be available at the same time and remain available. The team reserved the 48 nodes for the entire run [Hugging Face, Smol Training Playbook, Preflight Checklist: What to Verify Before Training Starts] in Slurm, a widely used scheduler, which allocates the machines of a cluster to jobs.
- **Storage.** There were three tiers [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’]: a shared file system that all nodes access over the network, fast local disks in each node, and a large remote object store.
- **Checkpointing.** Each checkpoint was uploaded to the remote store, and the local copy was deleted after the next save [Hugging Face, Smol Training Playbook, Preflight Checklist: What to Verify Before Training Starts], so that the local disks did not fill up.
- **Evaluation.** Every saved checkpoint automatically triggered an evaluation job [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Automated Evaluations’].
- **Records.** The scores of these evaluations were sent directly to a dashboard [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Automated Evaluations’], which displays the metrics of a run over time.

The team also had to connect these functions. The list contains two such connections: a save triggers an upload, and a save triggers an evaluation. On the first day of the run a third connection failed, the one between the storage and the trainer. §7 describes how the team identified the fault.

**To remember.** Even a small run requires scheduling, storage, checkpointing, evaluation, and records, but most of these functions can be covered by existing tools.

### The reference architecture of a large stack

A large organisation has the same requirements many times over. Many teams train concurrently, so machines and storage must be shared fairly. A finished model serves users continuously, and its weights are replicated on many machines. Evaluation, which at Hugging Face was a job triggered by each save, becomes a service with its own machines and its own team.

Figure 1 shows such a stack as nine components in three groups, listed here from bottom to top.

- **Shared infrastructure:** the *scheduler*, which allocates the machines, and the *storage system*, which holds the files.
- **Model production and serving:** the *data platform*, which prepares and delivers the data, the *trainer*, which updates the weights, the *checkpoint store*, which keeps the saved states, and the *serving fleet*, which answers the requests of users.
- **Evaluation and tracking:** the *evaluation service*, which measures the quality of the model, the *sandbox service*, in which code written by a model can be executed safely, and the *research control plane*, which records every run.

**Figure 1.** The reference architecture of a large stack in three groups: shared infrastructure, model production and serving, and evaluation and tracking. The labels on the arrows name what passes from one component to another. The architecture is our own synthesis and represents no particular organisation. *Try:* select “checkpoint to evaluate” to see its published size and the source. *Simplified:* the published sizes originate from different organisations and years. All components use the storage system, and most also obtain their machines from the scheduler, but the figure shows these links only once, at the checkpoint store and at the trainer.

The labels on the arrows name twelve interfaces. They show for each component what it receives and what it delivers, for example data, checkpoints, or weights. The panels of Figure 1 name the lectures that treat each component.

**To remember.** To understand an unfamiliar stack, assign each of its systems to one of three groups: shared infrastructure, model production and serving, or evaluation and tracking. A group that remains empty points to a function that nobody has taken over.

What six organisations have published

The table shows which of the nine components six organisations have described in their publications. We found no organisation that has published a description of its complete stack. “Described” means that the text explains how the component works, and “named” that it is mentioned. A component marked “described” may be covered only in part. The paper by ByteDance, for example, describes how data are delivered, but not how they are prepared. A dash means that we did not find the component in the texts cited. The classification is our reading.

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

**To remember.** None of the six organisations has described its complete stack, and the absence of a component from a paper does not imply that the organisation lacks it.

### Where to separate two components

The boundary between two components is a design choice. The data loader, which reads the training data, is for example a part of the trainer in many organisations, and a separate service in others.

In our view two functions should be separated when they require different machines, serve different users, or change at a different pace. The evaluations of a model, for example, may change every week, while the software of the trainer should remain unchanged during a long run.

**An example: evaluation on older machines.** ByteDance evaluates its checkpoints outside the training cluster, and the first criterion applies. Training requires the newest GPUs with the fastest interconnect, whereas evaluations “run effectively on older, more cost-efficient hardware” [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation]. Small evaluation jobs would also fragment the large groups of free machines that training requires [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation]. The separation has a cost, however. Every checkpoint to be evaluated must now be transferred from one cluster to the other, which at ByteDance is often located in a different data centre [Chen et al. 2026 (OSDI), Section 3 Cross-DCCompanion Evaluation]. The decision kept the newest GPUs available for training, and it created the slow transfer that §5 examines.

**To remember.** Separate two functions when they require different machines, serve different users, or change at a different pace. Each separation creates an interface that has to be maintained.

## 2. The main systems

**In short.** The scheduler allocates nodes to jobs and replaces failed ones, but it does not know whether a job makes progress. The trainer is one computation on all its nodes, so a single lost or slow process stops or slows the whole job. The data platform must deliver on time and in a known order. The storage system is loaded by bursts, and the evaluation service fails silently if a result is missing. The serving fleet consists of independent replicas, and a failure affects only the requests of one of them. Sandboxes execute code that nobody has examined, and the research control plane connects every result with its origin.

Figure 1 shows which systems exchange what, but not how they work. Each of the following parts therefore treats one system: its function, its mechanism in outline, what it needs from the others and delivers to them, and how it fails. The table gives the overview, and the later lectures named in each part have the details.

| System                              | Receives                                   | Delivers                                      | State that it holds                                             | How others notice a failure             |
|:------------------------------------|:-------------------------------------------|:----------------------------------------------|:----------------------------------------------------------------|:----------------------------------------|
| Scheduler                           | job requests, the condition of the nodes   | a group of nodes for each job                 | the queue, and which node belongs to whom                       | jobs wait, or failed ones do not return |
| Trainer                             | nodes, a configuration, data, a checkpoint | checkpoints, metrics                          | weights, optimiser state, position in the data                  | no further steps, no new checkpoints    |
| Data platform                       | raw data                                   | batches in a known order                      | datasets, their versions, and the order                         | GPUs idle at the start of a step        |
| Storage system and checkpoint store | files from all systems                     | the same files, often to many readers at once | all lasting data                                                | other systems wait                      |
| Evaluation service                  | checkpoints, tasks                         | scores                                        | tasks, answers, earlier scores                                  | a score is missing                      |
| Serving fleet                       | weights, requests                          | answers                                       | copies of the weights, intermediate results of running requests | slow or refused requests                |
| Sandbox service                     | code to execute                            | the results of the execution                  | the files of each open sandbox                                  | answers without a valid grade           |
| Research control plane              | configurations, scores                     | job requests, records                         | the record of every run                                         | a result cannot be explained            |

### The scheduler

Machines are the most expensive resource of a stack, and many teams want them at the same time. The scheduler decides which job runs on which nodes, and when. In the description of Meta’s scheduler MAST, such a system has three responsibilities: it manages the queue of waiting jobs, it allocates resources to them, and it starts them on the machines and monitors their health [Choudhury et al. 2024 (MAST), Section 1 Introduction].

**From the request to the start.** A user or the research control plane submits a request. It names the number and the kind of nodes, usually a time limit, the priority or the team, and the command that starts the job. The scheduler places the request in a queue. It then compares the waiting requests with the nodes that are free, and selects the next job by its priority, by the share of the cluster to which its team is entitled, and by the time that it has waited. When enough nodes are free, it assigns them and has the processes started on every node. Each process is told its rank and how to reach the others.

**Allocation as one group.** A training job can compute only when all its processes run. The scheduler therefore has to allocate all nodes of a job together or none of them, which is called gang scheduling. Otherwise two large jobs can each hold half of the cluster and wait for the other half indefinitely, a case that OpenAI described in 2021 as possible with the standard scheduler of Kubernetes [OpenAI, Kubernetes at 7,500 nodes, Gang scheduling]. The rule has a price: nodes that are already free stand idle until the last one is available, unless short jobs can use them in the meantime (see Lecture 5.5 §1). It explains why a large job waits longer than a small one (see Lecture 5.5 §2).

**Priorities.** Each team usually has a *quota*, a share of the cluster that it may use. Capacity that nobody claims can be lent to jobs of low priority, which are stopped when its owner needs it. To stop a running job in favour of another is called *preemption*. It keeps the machines occupied, but it requires cooperation from the job: MAST has a checkpoint saved before it stops the job [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta].

**The condition of the nodes.** The scheduler must not assign a defective node. In the clusters that OpenAI described, a new node receives no jobs until it has passed a set of tests [OpenAI, Kubernetes at 7,500 nodes, Active GPU tests]. Further checks run continuously, and if one of them fails, the node is excluded from new jobs automatically [OpenAI, Kubernetes at 7,500 nodes, Passive healthchecks].

**After a failure.** If a node fails, the scheduler assigns a replacement and starts the job again. In Slurm, a scheduler widely used for training, an option called *requeue* returns a job to the queue after the failure of a node, so that it restarts automatically from its latest checkpoint [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Checkpoint Management’]. The work is divided between two systems. The scheduler supplies the nodes and starts the processes. Finding the latest complete checkpoint, loading it, and continuing at the right position in the data are tasks of the trainer.

**Limits and failures.** The scheduler knows that a process exists, but not whether it advances. A job whose processes wait for each other forever appears healthy to it, unless the trainer or a monitor reports the lack of progress. The scheduler itself is limited by the state that it has to maintain about all nodes and jobs (§6). If it fails, running jobs usually continue, but no new job starts and no failed one is replaced. Lecture 5.5 treats queues, placement, and sharing in detail.

**To remember.** A scheduler restores machines, and not the state of a training run. A job can be restarted automatically only if its trainer finds and loads the last complete checkpoint without help. Test this before a long run.

Quotas and the place of the data at Meta

Meta’s scheduler MAST shows how two of these rules work in practice.

**Quotas.** At Meta, a team that has exceeded its quota can still run jobs at the lowest priority, which are stopped when a more important job arrives [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta]. Lecture 5.5 §4 treats the sharing of a cluster.

**The place of the data.** The scheduler considers the free machines and the place of the data together. For a job that is submitted for the first time, if no region has both the data and the right hardware, the data are moved, and the job waits for them [Choudhury et al. 2024 (MAST), Section 3.1 Context of Data Placement]. In Meta’s production data, only a small part of these first-time jobs required such a transfer [Choudhury et al. 2024 (MAST), Section 3.1 Context of Data Placement].

**To remember.** Before you submit a job with new data, find out whether the data are stored where suitable machines are, because the job may otherwise wait until they have been moved.

### The trainer

The trainer performs the computation for which the other systems exist. It reads batches of data, computes how the weights should change, and updates them, up to several million times in a run. Its difficulty is that this one computation is divided over hundreds or thousands of GPUs.

**One step.** Two ways of dividing the work are sufficient to understand the principle. In data parallelism, several copies of the model process different parts of a batch. In tensor parallelism, the GPUs of one copy each hold a part of every weight matrix, because the model does not fit on one GPU or would be too slow there. Large jobs combine these and further ways (see Lecture 4.5 §1). Whatever the combination, a step has five parts.

1.  **Read.** Each copy receives its own part of the batch from the data loader.
2.  **Forward pass.** Each copy predicts the next token at every position and computes the *loss*, a number that measures the errors of the predictions. GPUs that share a copy exchange intermediate results in every layer.
3.  **Backward pass.** Each copy computes the *gradient*, which states for every weight in which direction a change would reduce the loss.
4.  **Exchange.** The copies have seen different data, so their gradients differ. They are averaged over all copies in an all-reduce, an operation in which all processes take part and after which all have the same result. This requires the network between the nodes.
5.  **Update.** The optimiser changes the weights. All copies apply the same average, and therefore remain identical.

**The step of SmolLM3.** The team trained 192 copies of the model, each divided over two GPUs of the same node [Hugging Face, Smol Training Playbook, Optimizing Training Throughput, ‘Finding the Optimal Parallelism Configuration’], which gives the 384 GPUs. In each step every copy processed three sequences of 4,096 tokens, so that a batch contained about 2.3 million tokens [Hugging Face, Smol Training Playbook, Optimizing Training Throughput, ‘Finding the Optimal Parallelism Configuration’]. The team expected a throughput of 13,500 to 14,000 tokens per second [Hugging Face, Smol Training Playbook, Staying the Course, ‘Training Monitoring: Beyond Loss Curves’]. We read this as a value for each GPU, because the team compared its configurations in this unit [Hugging Face, Smol Training Playbook, Optimizing Training Throughput, ‘Finding the Optimal Parallelism Configuration’], and because only then do the 11 trillion tokens of the run fit into a month. Without any interruption they would take about 24 days. One step then took less than half a second. In this time all 384 processes had to read their data, compute, and exchange their results.

> **Calculation.** One step of SmolLM3: Batch: 192 copies × 3 sequences × 4,096 tokens = 2.36 million tokens; All GPUs: 384 × 13,750 tokens per second = 5.28 million tokens per second; One step: 2.36 million ÷ 5.28 million = 0.45 s; The whole run: 11 trillion tokens ÷ 5.28 million per second = 24 days

**Why one process stops all.** The exchange in part 4 cannot finish until every process has contributed. If one process ends, or its node fails, the others wait in the all-reduce, until a time limit ends the job. They cannot simply continue without it, because the members of the exchange and their shares of the work were fixed at the start. The report on Llama 3 states that with synchronous training the failure of one GPU can force the whole job to start again [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. When the job ends, the contents of the GPU memory are lost on all nodes, also those of the copies that were intact. The restart therefore begins from the last checkpoint, and all steps since then are computed again. Methods that keep more of the state exist, but they need preparation (see Lecture 5.2 §5 and Lecture 5.3 §5).

A slow process has a similar effect. The others wait for it in every step, and the whole job advances at its speed. Such a process is called a straggler. During the tests of Hugging Face, one overheated node was sufficient to reduce the speed of an exchange, when it was extended from 14 to 16 nodes, from 350 to 100 GB per second [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Node Health Monitoring and Replacement’]. If one of 48 nodes needs 10% more time for each step, the job loses as much as if more than four nodes were missing.

> **Calculation.** One slow node of 48: Every step takes 1.1 times as long, so the job reaches 1 ÷ 1.1 = 91% of its speed; 48 nodes × (1 − 1 ÷ 1.1) = 4.4 nodes

**What it needs and what it delivers.** From the scheduler the trainer needs all its nodes at once, and information about the other processes. From the data platform it needs the next batch before the present step ends, and from the storage a quick answer when it saves or loads a checkpoint. The network between its nodes has to carry the exchange of every step. It delivers checkpoints, and a continuous series of metrics: the loss, the throughput, and the size of the gradients. The loss shows whether the model learns, and the throughput whether the machines are used. Neither shows a fault that makes the model learn less well while the loss still falls. This is one reason for a separate evaluation service.

In reinforcement learning (RL), in which a model learns from its own scored answers, the trainer has two further partners: machines that generate the answers and receive the new weights, and often sandboxes in which the answers are tested (see Lecture 6.5 §1).

**To remember.** A synchronous trainer is as fast as its slowest process and as reliable as all its nodes together. Watch the time of each step on every node, and not only the average, because one node determines the speed of all.

### The data platform

A model learns from what the data platform delivers, and the trainer cannot check whether this is right. The platform has two parts, which differ in their speed and in their machines.

**Preparation** takes place before the run. Raw documents, images, and code are collected, filtered, and freed of duplicates, and then mixed in chosen proportions. Text is usually converted into tokens (see Lecture 2.4) in advance. Most of this work runs on machines without accelerators, although some steps, such as the transcription of documents by a model, require them (see Lecture 2.1 §3). Its result is a dataset with a version. If every team prepared its own data, two runs intended to differ in one setting could also differ in their data. Lectures 2.1 to 2.5 treat these steps.

**Delivery** takes place during the run. The *data loader* determines which samples belong to the next batch, reads them from the storage, brings them into the form that the trainer requires, and places the batch in memory. It works ahead: while the GPUs compute one step, it prepares the data of future steps [Chen et al. 2026 (OSDI), Section 2.1 Pre-training Data Pipeline]. As long as this preparation takes less time than a step, the GPUs never wait for it. Each process must receive different samples, and all together must follow one order. The loader can be a part of the trainer or a service. Poolside, a company that builds coding models, runs such a service, which mixes the sources in given proportions, and keeps the composition of the whole batch consistent across the machines [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Data Loading and Checkpointing’].

**How it fails.** Two kinds of failure have to be distinguished. If the data arrive *too late*, the GPUs are idle at the start of the step, and the throughput falls. This is visible at once. For text the volume is small, so the cause is usually a fault in the storage or in the loader, as in the run of SmolLM3 (§7). For images and video, the decoding of a single long sample can delay all processes, since they wait for each other (see Lecture 2.5 §4). If the data are *wrong*, for example repeated, badly shuffled, or converted with another tokenizer, the throughput is normal and no error is reported. Only the loss or a later evaluation may show it.

**Its connection with the scheduler.** Data have a place, and a job can run efficiently only near them. A scheduler that knows where the data are can place the job beside them, or have the data moved before the job starts.

**To remember.** Late data reduce the throughput and are noticed at once, whereas wrong data give no alarm. Inspect some batches exactly as the trainer receives them before a long run.

### The storage system and the checkpoint store

The memory of a machine is lost when the machine fails. Everything that has to last longer than a job therefore lies in the storage: raw and prepared data, checkpoints, results, and records.

**How it works.** A single disk is too small, too slow, and not safe enough. A distributed storage system therefore divides each file into pieces, called chunks, distributes them over the disks of many servers, and stores each redundantly, as several copies or with additional data from which a lost piece can be computed. A second service holds the *metadata*: which files exist, and where their chunks lie. A client first asks this service for the places, and then reads from many servers in parallel, so that their speeds add up. DeepSeek described such a system in 2024. Its file contents are split into chunks, and each chunk is copied to several places [An et al. 2024b, VI-B High-Throughput Distributed File System: 3FS, ‘VI-B 3 Key Techinical Points of 3FS’], and 180 storage servers together delivered 8 TB per second [An et al. 2024b, VI-B High-Throughput Distributed File System: 3FS, ‘VI-B 2 3FS Storage Node Hardware’].

Speed, size, and price cannot all be good at once, so most stacks combine several tiers. The three tiers of SmolLM3 in §1 are typical: fast disks inside the nodes, which are lost with the node, a shared file system for data in use, and a slower and cheaper store for everything that has to be kept.

**The load comes in bursts.** The training data of a text model are read slowly and steadily. A checkpoint, in contrast, is written by all processes at the same moment, and after a restart it is read by all of them. Meta names the bursts of checkpoint writes, which use the entire capacity for short times [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], as a major difficulty in the training of Llama 3. The storage therefore has to be planned for its peak and not for its average (§6).

**The checkpoint store** is built on the storage system. It adds what the files alone do not have: a catalogue, which states for each checkpoint the run and the step from which it comes, and a *retention policy*, the rules for how long each is kept. Such rules matter. In the first large run of Hugging Face, the team discovered on the final day that a leftover command had deleted the entire checkpoint folder [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Checkpoint Management’], and a checkpoint of the day before limited the loss to one day [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Checkpoint Management’] (see Lecture 9.1 §5).

**How it fails.** A storage system can stop entirely, which is noticed at once. More difficult to recognise is a store that is full, or slow for some of its users because of others. Other systems then only appear slow themselves: a trainer pauses at each checkpoint, or a loader delivers late. Lecture 5.5 §5 treats the storage of a whole cluster, and Lecture 5.2 the writing of checkpoints.

**To remember.** Ask of every file which tier holds it, who may delete it, and whether a second copy exists. A disk inside a node is lost with the node.

### The evaluation service

The loss of a training run measures how well the model predicts its training data, and not whether it can solve tasks. An evaluation service answers the second question, for checkpoints during the training and for finished models.

**How it works.** The service waits for a new checkpoint, or is started by the job that saves it. It requests machines, loads the weights without the optimiser state, and gives the model a fixed set of questions. Most tasks require a written answer, which is generated as for a user, so that the service contains a small serving system of its own. The answers are then graded: by comparison with a known solution, by executing generated code in a sandbox, or by another model. The score is stored with the exact procedure, and compared with the scores of earlier checkpoints or of another model. A clear fall raises an alarm. Lecture 9.3 §1 follows these steps for one checkpoint.

Unlike the trainer, this service consists of many independent parts. Each question can be answered on another machine, and one failed machine delays only its own questions. The work therefore suits older or temporarily free machines.

The service can detect faults that the metrics of the trainer do not show. In the run of SmolLM3 it found the most expensive one (§3).

**How it fails.** The service fails in ways that are easily overlooked. If a result is missing, no alarm is raised, and this looks the same as a good result. If the service is slow, the training continues on a damaged model until the score arrives. If a question set or a grading rule has been changed, the score moves although the model has not.

**To remember.** Treat a missing score as an alarm, and record the version of the evaluation with every score. The time between a checkpoint and its score is time in which a fault in the model remains undetected.

### The serving fleet

A finished model earns its cost only when it answers requests. The *serving fleet* is the group of machines on which this takes place. It uses the same accelerators as the trainer but is organised in the opposite way.

**How it works.** A replica is one running copy of the model on one or more GPUs, with an engine, the software that executes the model for many requests at once. A *router* receives each request and selects a replica for it. The engine first processes the whole input text. It then generates the answer token by token. In each pass through the model it usually computes one further token for every request that is being processed, so that many users share the cost of the pass. For each running request it stores intermediate results, the KV cache, which avoid repeated computation and occupy much of the memory. Lecture 7.1 follows one request through an engine.

**How it follows the demand.** Requests arrive when users are active, and not when machines are free. The number of replicas is therefore adapted to the load, and a reserve covers failures and sudden increases. A new replica has to obtain machines from the scheduler or from a pool, load hundreds of gigabytes of weights, and prepare its engine, which can take minutes. A fleet that starts new replicas only when it is already overloaded reacts too late (see Lecture 7.6 §1 and §3).

**How it fails.** Replicas do not wait for each other. If one fails, its running requests are interrupted and have to be repeated or continued elsewhere, and the others continue. This is the main difference from the trainer, where the loss of one node stops all. The difference disappears within a replica that is divided over many GPUs. In the engines with which DeepSeek serves its models with many experts, a single failed GPU makes the whole replica unusable [deepseek-ai/DeepInfer: doc/inference_deployment_qa.md, Autoscaling & fault tolerance]. The more dangerous failures are an overload, in which all queues grow, and a silent fault, in which wrong or poorer answers are given without an error.

In reinforcement learning the answers from which the model learns are generated by similar machines and engines, so Figure 1 assigns them to the same component. Their user is the trainer, and their weights change every few steps (§4).

**To remember.** A fleet consists of independent replicas, so a failure costs a part of the capacity. A trainer is one computation, so a failure costs the time of all its nodes. Plan spare capacity for the first, and fast restarts for the second.

### The sandbox service

Models that write code can be trained and evaluated only if this code is executed. It may contain errors, delete files, or never end, and nobody has examined it beforehand. A sandbox is an isolated environment that is meant to keep such code from harming other systems. The sandbox service creates these environments, executes commands in them, returns the results, and removes them.

A request to such a service resembles a small job: it names the installed software, the limits for memory and time, and the rules for access to the network. The numbers, however, are of another order than for a scheduler, since a single training or evaluation job at DeepSeek may request up to 32,000 sandboxes [Huang et al. 2026j, Section 1 Introduction]. Many of them fit on one machine, because a sandbox mostly waits for the next command of the model. While it waits it needs hardly any processor time, but it keeps its memory and its files.

A failed sandbox does not stop the trainer or the evaluation. It leaves one answer without a valid grade. Whether this counts as a failure of the model or is discarded has to be decided in advance, because it changes the score and what the model learns (see Lecture 6.4 §4, which also treats isolation).

**To remember.** Record for every executed answer whether the code failed or the sandbox failed. Otherwise a fault of the infrastructure is counted as a fault of the model.

Sandboxes at DeepSeek in numbers

A request to DeepSeek’s platform states the type of the sandbox, the image with the installed software, limits for processors, memory, and lifetime, and the rules for access to the network [Huang et al. 2026j, Section 2.1 SDK Entry Point]. A single training or evaluation job may request up to 32,000 sandboxes [Huang et al. 2026j, Section 1 Introduction], and one unit of the platform, with nearly 160 CPU nodes [Huang et al. 2026j, Section 2.4 Deployment Scale], holds up to about 380,000 at the same time [Huang et al. 2026j, Section 2.4 Deployment Scale].

**To remember.** Plan a sandbox service for its peak: how many sandboxes are open at once, and how much memory they keep while they wait.

### The research control plane

The systems described so far keep a run going. None of them knows why the run was started, or how it differs from the previous one. The research control plane holds this knowledge. It gives every run an identifier, stores its configuration, its data, its checkpoints, and its scores, and submits its jobs to the scheduler.

Poolside describes such a system in detail. Every job is started by registering its configuration, through one entry point [Abadji et al. 2026, Section 2.1 Factory Principles, ‘Control Plane’]. The record then exists before the job does, and cannot be forgotten. If jobs are instead started by hand and recorded afterwards, the record contains what somebody remembered.

The other systems work without it, so its failure is noticed late: when a result cannot be reproduced, or when nobody can say which models were trained on a faulty file. A small team can begin with a file for each run (see Lecture 9.1 §2). The relation to the scheduler should be clear. The scheduler knows jobs and nodes, and the research control plane knows runs and their meaning. One run may consist of many jobs, because each restart is a new one.

**To remember.** Let the same action start a job and create its record. A record that is written afterwards is often incomplete.

## 3. SmolLM3: one training run across the systems

**In short.** During a run the systems work at very different rhythms: the trainer and the data loader twice a second, the storage and the evaluation every few hours, and the scheduler only at a start or a failure. When a node fails, each of them contributes a part of the lost time, so a recovery is only as fast as its slowest part. In the example of this section, a replacement node without the training data almost doubles the loss. Other faults stop nothing. SmolLM3 lost about two days of training to one of them, which was found by the evaluations and not by the trainer.

§2 treated each system by itself. A run shows how they depend on each other. We follow the training of SmolLM3 because its team documented not only the result but also the failures (Hugging Face, Smol Training Playbook). The facts about SmolLM3 are from this report. One period of ten hours, in which a node fails, is our own construction. Lecture 5.5 §1 looks at a job from the side of the platform, with its queue, its placement, and its release.

### Before the first step

SmolLM3 did not wait in a queue, because its 48 nodes were reserved for the entire run (§1). A reservation replaces the queue but not the test of the nodes. The team tested the GPUs before the start, and found two that reduced their speed, and had them replaced [Hugging Face, Smol Training Playbook, Preflight Checklist: What to Verify Before Training Starts]. As §2 explained, a single slow GPU would have delayed all 384.

The data also had to be in place. After the first launch and its difficulties with the shared store, which §7 describes, the run was launched again, and each node now held its own copy of the dataset, about 24 TB [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’], on its local disks. The trainer no longer depended on the shared store for its data. In exchange, every node now contained something that a new node would lack.

**To remember.** Before a run, list what a node must have in order to take part: working GPUs, the software, and the data. A replacement node needs all of it too.

### The normal state

Once the run has started, the systems work at three rhythms.

- **In every step, about twice a second,** the data loader delivers a batch, and the trainer computes, exchanges the gradients over the network, and updates the weights. No other system takes part.
- **Every few hours** the trainer saves a checkpoint. As its usual practice, this team names a save on the nodes every two hours, which is copied at once to a remote store [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Checkpoint Management’]. For SmolLM3 each saved checkpoint started an evaluation [Hugging Face, Smol Training Playbook, Building Resilient Training Systems, ‘Automated Evaluations’], whose scores appeared on a dashboard next to the metrics of the trainer.
- **Only at a start or a failure** does the scheduler act. In between it monitors the nodes.

The rhythm determines how urgent a failure is. If the data loader stops, the GPUs are idle within seconds. If the remote store fails, the training continues, but from then on a failure of a node costs more, because the last safe checkpoint becomes older. If the evaluation stops, nothing happens at all, until a fault in the model remains undetected.

**To remember.** Ask of each system how long the run can continue without it. The answer ranges from seconds for the data loader to weeks for the records, and it determines how quickly its failure has to be repaired.

### A node fails

Figure 2 shows ten hours of such a run. They are constructed: the times of the failure, of its detection, and of the restart are assumed. The interval of two hours between checkpoints is the usual practice of this team, and the times for copying the data are from its report.

**Figure 2.** Ten hours of a training run on 48 nodes, with one row for each system. After five hours and ten minutes a node fails. The trainer stops, the scheduler replaces the node, the storage returns the last checkpoint, and the trainer computes the steps since that checkpoint again. *Try:* choose the replacement node without the data, and compare the lost time. *Simplified:* the ten hours are constructed. Detection takes 10 minutes, the restart 15, and an evaluation 60 (all assumed). The checkpoint interval of 2 hours is the usual practice that the team of SmolLM3 states, and the copying of the data in 1.5 hours is from the same report.

Between the failure and the recovery, four systems act one after another, in five steps.

1.  **Trainer.** The processes on the failed node no longer contribute to the exchange. The other 376 processes wait. After a time limit, here ten minutes, they give up, and the job ends with an error.
2.  **Scheduler.** It excludes the failed node, assigns a replacement, and starts the job again (requeue). This is a new job of the same run.
3.  **Data platform.** The replacement needs the 24 TB of training data. The copy took 3 hours from the remote store, and 1.5 hours from another node [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’].
4.  **Storage.** All nodes load the last complete checkpoint, here the one of hour 4.
5.  **Trainer.** It continues at the recorded position in the data. The steps between hour 4 and the failure are computed a second time, because their result was only in the memory of the GPUs.

The team of SmolLM3 removed the slowest of these parts. It kept a spare node in its reservation, on which the dataset was already loaded [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’]. Until it was needed, the node ran evaluations and development jobs [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’]. In our example this reduces the loss from 3 h 05 min to 1 h 35 min. With the spare node, the repeated steps are the largest part. They depend on the checkpoint interval, so the next improvement would be to save more often, and not to restart faster.

> **Calculation.** Time lost after the failure in the example: With the spare node: 10 min detection + 15 min restart + 70 min of repeated steps = 95 min, or 608 GPU-hours on 384 GPUs; Without it: 95 min + 90 min for copying the data = 185 min, or 1,184 GPU-hours

The example shows why the systems cannot be improved separately. The spare node belongs to the scheduler, its data to the data platform, and the interval to the trainer and the storage. After the replacement, the evaluations have lost the node on which they ran and need another. Lecture 5.3 treats detection and replacement, and Lecture 5.2 §2 the best interval.

**To remember.** After a failure, add up detection, replacement, data, loading, and repeated steps, and reduce the largest part first. It often belongs to another system than the one that failed.

### A fault that stops nothing

The most expensive fault of the run caused no interruption. After the throughput had been repaired (§7) and the run launched again, it continued for about two days, and nothing in the logs suggested a problem. After about 1 trillion tokens the evaluations showed that the model, with 3 billion parameters, performed worse than its predecessor with 1.7 billion at the same point of the training [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. The loss curve had looked fine [Hugging Face, Smol Training Playbook, Staying the Course, ‘Training Monitoring: Beyond Loss Curves’]. The comparison was possible only because checkpoints and scores of the earlier run had been kept.

The team then looked for the difference between the two runs. The changes in architecture and data had been tested in small experiments before the launch, so the suspicion fell on the training software, and first on the division of each copy of the model over two GPUs, which the smaller model had not needed. The team trained a model of the smaller size with and without this division, and the divided one was consistently worse [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. Both GPUs had started from the same random numbers, although each holds a different part of the weights and requires its own [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. The fault was corrected within a day of its discovery [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’], and the run was started again [Hugging Face, Smol Training Playbook, Staying the Course, ‘Fix and Restart vs. Fix on the Fly’], as we read it from the beginning, since half of the weights had been initialised wrongly [Hugging Face, Smol Training Playbook, Staying the Course, ‘Fix and Restart vs. Fix on the Fly’]. By our estimate the discarded steps had cost about 20,000 GPU-hours. The team counted about 46,000 for the restart and the debugging together [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’] (see Lecture 0.1 §4), about 76 times the failure of a node in our example.

> **Calculation.** Cost of the fault: Discarded steps: 1 trillion tokens ÷ 5.28 million tokens per second = 53 hours; 53 h × 384 GPUs = 20,000 GPU-hours; With the debugging, by the team: 46,080 GPU-hours; 46,080 ÷ 608 = 76

Three systems took part in finding this fault. The storage had kept the checkpoints, the evaluation service produced the scores, and the records served twice: those of the earlier run gave the standard of comparison, and those of the small experiments made other causes unlikely. The trainer, in which the fault lay, reported nothing.

After this restart, the rest of the month was interrupted only by occasional restarts after failures of nodes [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#4—Unsatisfactory Performance’]. What remains at the end of a run is the final checkpoint, the scores, and the record from which both can be explained.

**To remember.** Keep the checkpoints and scores of earlier runs, evaluated at the same points of the training. Without a comparison, a model that learns too slowly looks like one that learns.

## 4. What passes between the systems

**In short.** Two systems have to agree on seven points: name, format, completeness, compatibility, load, retention, and owner. If one of them remains open, each side makes its own assumption, and the discrepancy appears later as a fault. Requests and signals need such an agreement as well as files. The section applies the questions to what passes through a stack: jobs and signals, code for sandboxes, datasets, checkpoints, weights, and records.

The run of §3 depended at every point on an agreement between two systems. The trainer assumed that the data were on the node, the scheduler that the job could be started again, and the evaluation that the checkpoint was complete. The first version of such an agreement is often made in conversation between the authors of both sides. Later other teams take over and further systems use the same files, so it has to be documented. This section presents seven questions that an agreement should answer. It then goes through the interfaces of Figure 1, from the smallest messages to the largest files.

### Seven questions for an interface

The side that delivers knows what it has made, and the side that receives knows what it requires. Faults arise from the assumptions that each makes about the other. The table is our own list of questions that both should be able to answer. The examples come from different parts of the stack.

| Question                                                                      | Example from the stack                                     | Fault if it remains open                             |
|:------------------------------------------------------------------------------|:-----------------------------------------------------------|:-----------------------------------------------------|
| **Name.** How is the object found, and can the name ever mean something else? | Evaluation: the checkpoint of run 17, step 40,000          | a newer file is evaluated under the old name         |
| **Format.** Which parts, in which layout?                                     | Data to trainer: 4 bytes for each token                    | the numbers are misread without an error             |
| **Completeness.** How does the reader know that the writer has finished?      | Weights to serving: all files have arrived                 | a server starts with a part of the weights           |
| **Compatibility.** Which versions of the other side can use it?               | Checkpoint to trainer: the software version that wrote it  | the run cannot resume after an update                |
| **Load.** How much is transferred, by how many, and how often?                | Storage: all nodes read at the same moment after a restart | the store limits the restart                         |
| **Retention.** How long is it kept, and who may delete it?                    | Shared store: training data stay for the whole run         | files are removed while the trainer still reads them |
| **Owner.** Who may change it, and who may use it?                             | Data platform: the team that may change the tokenizer      | a change by one team breaks the system of another    |

The owner decides on changes and also on access, because the weights of a large model are among the most valuable assets of a company (see Lecture 9.6 §3).

**To remember.** Document name, format, completeness, compatibility, load, retention, and owner. Test completeness and retention with particular care, because a gap in either causes a fault only when the timing is unfavourable.

The seven answers for a checkpoint

The table answers all seven questions for one object, a training checkpoint. The values are invented and show the level of detail that is useful.

| Question                                                                      | Answer for a checkpoint                              | Fault if it remains open                               |
|:------------------------------------------------------------------------------|:-----------------------------------------------------|:-------------------------------------------------------|
| **Name.** How is the object found, and can the name ever mean something else? | run 17, step 40,000, never written again             | an evaluation scores a newer file under the old name   |
| **Format.** Which files, in which layout?                                     | many files, and a manifest that lists them           | the reader misinterprets the parts                     |
| **Completeness.** How does the reader know that the writer has finished?      | the manifest is written last                         | a partial checkpoint is loaded                         |
| **Compatibility.** Which versions and layouts of the reader can use it?       | the same software version, on any number of machines | the checkpoint cannot be opened after an update        |
| **Load.** How much is read, by how many, and how often?                       | 5 TB, by 1,000 machines at a restart                 | the store limits the restart                           |
| **Retention.** How long is it kept, and who may delete it?                    | the last ten for a week, every twentieth for good    | a file is deleted while another team still requires it |
| **Owner.** Who may change the format, and who may read the object?            | the training team, and three named teams             | a change by one team breaks the tools of another       |

**To remember.** An answer is precise enough if another team could write its side of the interface from it without asking.

### Recognising an unfinished object

A large object takes time to write. A checkpoint is written by hundreds of machines in parallel, each of which writes its own part. If one of them fails, its part is missing, and the entire checkpoint can be corrupted [Wan et al. 2024, Appendix B Efficient Integrity Guarantee]. A reader on another machine sees only files, and cannot distinguish a complete set from one whose writer was interrupted.

The usual remedy is a completion marker that is written after everything else. In PyTorch’s checkpoint format the last step writes the metadata, which serve as the manifest, and marks the checkpoint as successful [PyTorch 2.16 distributed checkpoint, Additional resources]. If the marker is missing, the reader falls back on an earlier checkpoint.

Small objects need a marker too, because an evaluation that was cancelled can leave a file that already contains scores.

**To remember.** Write a completion marker last, and let no reader use an object without it, because an incomplete object can appear complete.

A completion marker for small files

In the log files of Inspect, a framework for evaluating models, a status field serves as the marker. Its users are told to verify the status before they use the results [Inspect documentation, log files, EvalLog].

**To remember.** Before you use a file of scores, check the field that says whether the evaluation was finished.

### Jobs and signals between scheduler and trainer

The requests and signals that pass between scheduler and trainer are tiny, and yet this interface decides whether a run survives a failure. In one direction the job is requested: the number and kind of nodes, the time limit, the priority, and the command. In the other direction the scheduler delivers the nodes, and later possibly the message that it needs them back.

The second message requires an agreement on time. If the scheduler stops a job at once, all steps since the last checkpoint are lost. If it gives a warning, the trainer can save first. DeepSeek’s platform documents such an agreement in four steps: the job receives the signal, saves a checkpoint, notifies the cluster of the interruption, and later continues from the checkpoint [An et al. 2024b, VI-C HAI Platform: a Time-Sharing Scheduling Platform]. We read the third step as the message that the job can now be stopped. It matters, because only the trainer knows when its checkpoint is complete.

The last question concerns the end of a job. A job can end because it is finished, because a node failed, or because the code contains an error. The first must not be started again, the second should be, and the third would fail again in the same way. The trainer therefore has to report the cause, and the scheduler needs a limit for the number of restarts.

**To remember.** Agree on three signals between scheduler and trainer: a warning before a stop, a confirmation that the state is saved, and the cause of an end. Without the third, a faulty job is restarted again and again.

### Code for sandboxes, and its results

A trainer in reinforcement learning, or an evaluation, sends code to a sandbox and receives a result. The code is small. The agreement concerns the conditions under which it is executed: the installed software, the limits for memory and time, and the access to the network. They are a part of the task, since the same code can pass with 8 GB of memory and fail with 4. If training and evaluation use different limits, their results cannot be compared.

The result needs at least three values and not two: passed, failed, or not executed. The third describes a fault of the sandbox itself. If it is reported as a failure, the model is penalised for an error that it did not make.

**To remember.** Store the limits of the sandbox with every result, and give a failed sandbox a result of its own.

### Large objects

The remaining objects are larger. Some would fill thousands of disks, and others are a few lines of text. Some are read for years, whereas others are outdated after a minute. They therefore require different methods of transfer. The size alone does not determine the load, because the number of readers differs as well. A checkpoint is written once and usually read by a few systems, while the weights of a released model are read by every replica.

**To remember.** Compare the size of an object with the number of its readers. Weights are smaller than a checkpoint, but a hundred replicas may read them.

Published sizes of datasets, checkpoints, and weights

The table gives one or two published sizes for each kind of object.

| Object                     | Goes from                          | To                                  | A published size                                                                                                                                                                             |
|:---------------------------|:-----------------------------------|:------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Dataset                    | data platform                      | trainer                             | 20 TB of text [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types], or 6 PB with images and video [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types]                                         |
| Checkpoint                 | trainer                            | trainer, evaluation, later training | 1 to 5 TB for a large model with images and video [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types], 5 to 10 TB for a large text model [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types] |
| Weights                    | trainer or checkpoint store        | serving fleet                       | 810 GB for 405 billion parameters [vLLM documentation, architecture, Code]                                                                                                                   |
| Configurations and results | research control plane, evaluation | trainer, research control plane     | none found, usually small                                                                                                                                                                    |

The sizes of datasets and checkpoints are from training runs at ByteDance (Chen et al. 2026 (OSDI)), and the size of the weights is from the documentation of the inference engine vLLM (vLLM documentation, architecture). A PB is a thousand TB.

**To remember.** Plan with the size for your kind of data: a dataset with images and video can be several hundred times as large as one of text.

### Datasets

A trainer reads its data in batches, one for each step. For text the volume of data is seldom a limit. In one published run, by our estimate, the whole cluster read only about 36 MB per second (see the folded part “How much text a cluster reads per second” below).

Images and video are different. The batches are loaded and preprocessed in advance, while the GPUs compute, but this can take longer than the computation. In a run at ByteDance about 94% of the loading time was spent on preprocessing [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls], for example on decoding video. Lecture 2.5 §4 explains how teams shorten it.

Both kinds share a requirement that is easily overlooked: the position in the data. A run that lasts for weeks will be interrupted many times. When it resumes, it has to know which batches it has already used and in which order the remaining ones should follow. Otherwise some data are read twice and others never. This position belongs in the checkpoint, together with the weights.

**To remember.** Save the exact position in the data with every checkpoint, so that a resumed run neither repeats nor omits any. The volume is seldom a limit for text, but the preprocessing of images and video can be.

How much text a cluster reads per second

For text a cluster needs only a small read throughput, as one published run shows. The research institute Ai2 and Google Cloud pretrained a model on 14 trillion tokens in 17.8 days [Ai2 and Google Cloud 2026, ¶8]. If each token occupies 4 bytes and is read once, the entire cluster requires a throughput of about 36 MB per second. A single ordinary disk drive can deliver that.

> **Calculation.** Read throughput of a text model: 14 × 10¹² tokens ÷ (17.8 × 86,400 s) = 9.1 million tokens per second; 9.1 million × 4 bytes = 36 MB/s

**To remember.** Multiply the tokens per second of the whole cluster by the bytes per token, before you buy fast storage for text.

Three ways to hand over data

Three published designs differ in how they deliver data to the trainer and in which component determines the order. The order requires attention when a run resumes on more or fewer machines, because the batches are then divided differently.

**Files that the trainer opens.** For the Apertus models the text was tokenised, that is, converted into tokens, before training. For each dataset the trainer opened one large file of tokens and a compact index file with the start of each document [Coles et al. 2026, III-C Dataset volume, layout, and storage considerations]. In our reading, the data loader of the trainer then determines the order.

**An order written in advance.** ByteDance stores images and video in large files. A separate file for each step lists the exact sequence of samples to read [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader]. The order can be changed without rewriting the data.

**A service.** At Poolside the trainer requests the next batch from a data service, which keeps the composition of the whole batch consistent across the machines [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Data Loading and Checkpointing’]. The trainer requires no knowledge of the files.

|                           | Apertus         | ByteDance                 | Poolside         |
|:--------------------------|:----------------|:--------------------------|:-----------------|
| What is delivered         | files of tokens | images, video, and a list | complete batches |
| What determines the order | the trainer     | the list                  | the service      |
| When text is tokenised    | before training | during training           | not described    |

Lecture 2.5 §3 explains loaders whose order is independent of the number of machines.

**To remember.** Before a run resumes on a different number of machines, identify the component that determines the order of the data.

### Checkpoints

The trainer writes a checkpoint primarily for itself, so that the same job can resume after a failure. Other components read it too. The evaluation service evaluates it, a later stage of training starts from it, and the export for serving converts it. These readers run on other machines, and usually on a different number of them. Since the checkpoint was saved in as many parts as the training job had processes, its tensors, the arrays in which the weights are stored, have to be divided anew. This change of layout is called resharding.

The layout of the files usually suits the writer and not these readers, because each machine writes its own part at the highest possible throughput. According to the authors of a later study at ByteDance, the standard layouts are optimised almost exclusively for these parallel writes [Chen et al. 2026 (OSDI), Section 3.5 Future Directions]. A reader that requires only the weights then has to collect many small tensors from many files. §5 shows what this can cost.

**To remember.** When you choose a checkpoint format, consider who will read it, because a format optimised for the writer transfers the cost to the readers.

Who causes the resharding: a count at ByteDance

ByteDance counted the resharding operations on its platform over six months, for models of text, images, and video. About 1,900 served to resume a pretraining run, 13,100 to start another stage, and 19,800 to evaluate [Wan et al. 2024, Section 2.2 Checkpoint Resharding Scenarios]. Evaluation thus accounts for 57% of the cases, and the resumed run for only 5%. A restart on the same number of machines requires no resharding and is not included in this count.

> **Calculation.** Reasons for resharding a checkpoint: 1,870 + 13,080 + 19,844 = 34,794; Resume a run: 1,870 ÷ 34,794 = 5%; Start another stage: 13,080 ÷ 34,794 = 38%; Evaluate: 19,844 ÷ 34,794 = 57%

**To remember.** Count the readers of your checkpoints before you choose a layout, because the trainer that wrote them may be the rarest.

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

**To remember.** Export the weights if they must remain readable for years, because training formats may change.

### Weights for serving and for reinforcement learning

Whenever the weights have changed, the machines that generate text need the new ones. This occurs in two different situations, and each has its own route.

**A release.** A finished model is stored as a file, and every replica, a running copy of the model on its own GPUs, reads it. With 810 GB of weights, a hundred replicas read 81 TB in total. This load can be distributed over hours.

> **Calculation.** A release to a hundred replicas: 100 × 810 GB = 81 TB

**Reinforcement learning.** Here a model learns from its own answers, and two groups of GPUs share the work. The first group, the *generators*, runs the present model and writes answers to many tasks. The second group, the trainer, receives these answers with their grades and updates the weights. After a few steps the weights in the trainer differ from those in the generators. The generators would then continue to write answers with an outdated model, and the trainer would learn from answers that the present model might no longer give. The new weights are therefore copied from the GPUs of the trainer to the GPUs of the generators, again and again during the whole training.

A transfer through files would add a delay each time. At Poolside the weights are sent directly from GPU to GPU [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’], after every second step [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’], without intermediate storage. Other systems use a relay or a shared store (see Lecture 6.5 §4).

The copy that the generators receive must be complete before it is used: a generator should not compute any step of an answer with a mixture of old and new weights. A long answer may still begin with one version and end with the next, so the version has to be recorded with it (see Lecture 6.5 §4).

**To remember.** A release is a file read by many machines. In reinforcement learning new weights are required every few steps, so they are often sent directly from GPU to GPU.

The two routes side by side

The table compares the two routes for new weights by five of the seven questions. The content is the same, but the file of a release may be retained for years, whereas the copy for the generators is replaced after a few steps. The table shows why teams often maintain both. The left column is our description of the usual practice, and the right one follows Poolside’s report (Abadji et al. 2026).

| Question     | Release                                                 | Reinforcement learning at Poolside                                                                                                                                 |
|:-------------|:--------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Name         | a version, permanent                                    | the current step, short-lived                                                                                                                                      |
| Format       | a file that many systems can read                       | tensors in memory, for one trainer and one inference engine                                                                                                        |
| Completeness | the release is announced only when the file is complete | a step in progress waits for the new weights, so no step mixes two versions [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’] |
| Load         | rare, with many readers                                 | every two steps, to two to three times as many GPUs as train [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’]                |
| Retention    | long                                                    | until the next update                                                                                                                                              |

Besides the old weights, one more object has to be discarded: the KV cache, the intermediate results that a server stores for each text that it is generating. They were computed with the old weights and are invalid for the new ones. At Poolside each update therefore resets this cache [Abadji et al. 2026, Section 4.4 Agentic RL, ‘4.4.4 Trainer-to-inference Weight Sync’].

**To remember.** Everything computed from the old weights must be discarded when new ones arrive.

### What must travel with the weights

A model can give poor answers although its weights were transferred correctly, because the weights function only in combination with several other objects. If one of these differs between training and serving, no file is missing and no error is reported, but the quality of the answers degrades. Four objects have to match on both sides.

- **The chat template.** A chat model has learnt to expect its input in an exact text format, the chat template. Poolside warns that a missing newline or a trailing space can significantly degrade the deployed model [Abadji et al. 2026, Section 4.1 Special Tokens and Templates, ‘4.1.3 TITO and Chat Template Alignment’].
- **The tokenizer.** It converts text into the token numbers that the model reads. A different version converts the same sentence into different numbers.
- **The image preprocessing.** An image is divided into small squares, called patches, of a fixed size and in a fixed order. Trainer, evaluation, and server must apply the same rules.
- **The model code.** Trainer and server often contain separate implementations of the model [PyTorch 2026, TorchTitan and TitanRL post, TitanRL], which can differ in a detail.

A simple test covers all four: provide both sides with the same input, and compare the outputs. They need not agree to the last digit, so a small tolerance has to be allowed (see Lecture 1.5 §3). The inputs and reference outputs can be stored with the weights for every later user of the file.

**To remember.** Chat template, tokenizer, image preprocessing, and model code must match as well. Compare the outputs of both sides, because a mismatch causes no error message.

Three faults that degraded the answers of a service

A degradation of this kind can remain in a system in service for weeks. How difficult such degradation is to detect was seen in 2025 with faults of another kind, such as requests routed to the wrong servers. Three faults in Anthropic’s serving infrastructure intermittently degraded the quality of answers between August and early September [Anthropic 2025, postmortem, ¶1].

**To remember.** Compare the quality of the answers in service with a fixed reference regularly, because such a loss causes no error message.

### Configurations, results, and their origin

The result of a run can be compared, reproduced, and explained only with the help of its records. Three things have to be recorded.

**The configuration** defines a run: the size of the model, its data, its settings, and the version of the code. It has to be complete, because a missing value is replaced by a default, and defaults change.

**The result** of an evaluation has little meaning without the procedure by which it was obtained. The same model can receive clearly different scores on the same benchmark, if the questions are asked or graded differently. Lecture 8.3 §1 follows the steps of such a procedure, and §3 there collects published effects.

**The origin** states what an object was produced from: a checkpoint names its run, and a score names its checkpoint. This record is called the lineage of an object. Such records must be made when the object is created (see Lecture 9.1).

**To remember.** Store each score with its procedure and each object with its lineage, because otherwise scores cannot be compared and objects cannot be traced.

Records at Poolside, and scores of one model that differ

The first case shows complete records in practice, and the second what happens to scores without a common procedure.

**Records.** At Poolside all inputs and settings of a run are expressed as code in a single repository [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.1 Experiments as Code’], and each run has a unique identifier [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.1 Experiments as Code’]. Poolside reports that every checkpoint, evaluation result, and deployed model can be traced back to the run that produced it [Abadji et al. 2026, Section 2.1 Factory Principles, ‘End-to-end Lineage’].

**Scores.** A team at Ai2 collected published scores of one model, Llama 2 7B, on one benchmark. Those obtained with the same general question format, as far as this is known, ranged from 43.2 to 53.1 [Gu et al. 2024b, Table 1]. The model was the same, but the procedures differed.

**To remember.** Compare two scores only if both were obtained by the same procedure, and record this procedure when the score is produced.

## 5. One interface in depth: from the trainer to the evaluation

**In short.** As an example of an interface we examine one that has been measured in unusual detail. ByteDance measured the time between the saving of a checkpoint and the result of its evaluation. The cycle took more than four hours, and more than half of this was spent on data transfer. The transfer achieved only about 5% of the capacity that the paper gives for the long-distance link, because the reader requested many small tensors, each of which took several round trips, and because it shared the link with other tasks. The remedy was to replicate the checkpoint in large pieces while it was still being saved. This was possible because evaluations are scheduled at a fixed interval, which the storage system now uses to start the transfer early.

Any interface of §4 could be examined in depth. We choose the path of a checkpoint from the trainer to its evaluation, for two reasons. It connects three systems, the trainer, the storage, and the evaluation service, over the network between two data centres, and it is the only interface for which we found a published measurement of every step. The method is the same for any other interface: measure the steps, find the limit, and ask what one side knows that the other could use.

The interface matters because of what depends on it. In a study of 19 pretraining tasks over 30 days [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], the evaluations at ByteDance identified 156 critical regressions [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. The 2.6 million GPU-hours that delays in reading, transferring, and writing data wasted, by the company’s own estimate, were nearly half of what these evaluations would otherwise have saved [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks].

ByteDance has published the times for one checkpoint of its large model MM-L, which is trained on images and video as well as text (Chen et al. 2026 (OSDI)). No single system in this case was defective.

### From the trainer to the score

While MM-L is being trained, its checkpoints are evaluated in a second cluster, often in another data centre. The process has four parts. The trainer saves the checkpoint as many files, in the layout that suits it. The second cluster retrieves the files that it requires over the long-distance link [Chen et al. 2026 (OSDI), Section 3.1 Companion EvaluationWorkflow], merges them into complete tensors, and discards what an evaluation does not require [Chen et al. 2026 (OSDI), Section 3.1 Companion EvaluationWorkflow]. It reshards the result for its own machines, evaluates the model, and returns the scores.

| Step               |           Time |   Of this, I/O |
|:-------------------|---------------:|---------------:|
| Retrieve and merge |     2 h 03 min |     2 h 03 min |
| Reshard            |         18 min |         18 min |
| Evaluate           |     1 h 55 min |          4 min |
| **Whole cycle**    | **4 h 16 min** | **2 h 25 min** |

The times are from Table 3 of the paper, which counts the first two steps entirely as input and output of data (I/O), that is, reading, transferring, and writing. I/O accounts for about 57% of the cycle [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], and most of that is the merge, which reads about 2.6 TB [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. The evaluation itself takes less than half.

Training continues during these four hours. A step of MM-L takes about 18 seconds, so the trainer has completed about 850 further steps when the score arrives. If the score reveals a regression, all of them may be lost. Faster GPUs for the evaluation would have shortened only the smaller part of the cycle.

> **Calculation.** Steps during one cycle: 4 h 16 min = 15,360 s; 15,360 s ÷ 18.17 s = 845 steps

**To remember.** Measure every step of a cycle before optimising one. Here data transfer accounted for more than half of the time.

### Why the transfer was slow

For the link between the two data centres the paper gives an available capacity of 60 Gbit/s [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], or 7.5 GB per second. The maximum rate at which a link can transfer data is its *bandwidth*. The *throughput*, the rate actually achieved, was on average 0.36 GB per second in the first step, which also includes the writing of the merged files. This is about 5% of the stated capacity, although the link was not defective. The paper does not say whether one reader could use all of this capacity (Chen et al. 2026 (OSDI)).

> **Calculation.** Average throughput of the first step: 2,631 GB ÷ 7,380 s = 0.36 GB/s; 60 Gbit/s ÷ 8 = 7.5 GB/s; 0.36 ÷ 7.5 = 5%

A second property, the latency, matters when the reader waits for responses. The round-trip time is the time from sending a request to receiving the start of the response. Between two machines of the same data centre it is around a millisecond or less. On this long-distance link it is about 100 milliseconds [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], a tenth of a second.

**A small example.** A reader requests 16 KB, waits for the response, and only then sends the next request. It receives ten responses per second, or 160 KB, and the link is idle almost all the time. If the reader requests 16 MB at a time, a thousand times as much, up to 160 MB can arrive per second. If it also keeps 50 such requests *outstanding*, that is, sent and not yet answered, the limit is 50 times higher again, at 8 GB per second. This exceeds the bandwidth of the link, so only a faster link would increase the throughput further.

> **Calculation.** Three ways to read over the long-distance link: One outstanding request of 16 KB: 16 KB ÷ 0.1 s = 160 KB/s; One outstanding request of 16 MB: 16 MB ÷ 0.1 s = 160 MB/s; 50 outstanding requests of 16 MB: 50 × 160 MB/s = 8 GB/s, more than the bandwidth of 7.5 GB/s

In general, let $n$ be the number of outstanding requests, $s$ the size of each, $\tau$ the time that a request waits for its response, and $B$ the bandwidth. The throughput $R$ cannot exceed the smaller of two limits:

$$
R \;\le\; \min\!\left(\frac{n\,s}{\tau},\; B\right).
$$

The first limit is set by latency, and the second by bandwidth. If a request requires several round trips, $\tau$ includes them all. Figure 3 shows both limits.

**Figure 3.** With small requests the reader spends most of its time waiting for responses, and a fast link remains almost idle. The throughput increases with the size of the requests until the bandwidth of the link is reached. *Try:* increase the size of each request from 1 MB to 128 MB. Then open “More settings” and set the round-trip time to 1 ms, as between machines of the same data centre. *Simplified:* all requests have the same size, eight are outstanding at once, each requires one round trip, and storage and protocol add no time. The values are examples and not those of the published transfer.

**What limited the transfer.** The authors identify two causes. The first is latency. Over 60% of the tensors in the checkpoint are smaller than 16 KB [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], and the evaluation side requested each tensor separately. Even when several requests were sent concurrently, each required several round trips [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. The second cause was contention, the competition of several tasks for the same link. The authors regard latency as the dominant cause [Chen et al. 2026 (OSDI), Section 1 Introduction].

**To remember.** A reader that waits for many small responses cannot use the bandwidth of a long link. Request large pieces, and keep many requests outstanding.

How the transfer was measured, and what remains open

**The capacity.** The paper does not say whether the 60 Gbit/s are the whole connection or the part that one reader can use. The 5% refer to this value.

**The first step contains more than the transfer.** This step also writes the merged files to local storage [Chen et al. 2026 (OSDI), Section 3.1 Companion EvaluationWorkflow], so the transfer alone may have been somewhat faster.

**Round trips.** Even when several requests were sent concurrently, each required several round trips [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks]. Large requests alone therefore do not remove all waiting.

**The shared link.** On average 208 tasks shared the bandwidth between the centres [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks], and the bandwidth available to one of them often fell below 1 GB per second [Chen et al. 2026 (OSDI), Section 3.2 Checkpoint Merging Bottlenecks].

**What cannot be calculated.** The paper does not state how many requests were outstanding, so the contribution of each cause cannot be calculated.

**To remember.** Before you compare a measured throughput with the capacity of a link, find out what else the measured time contains, and who shares the link.

#### How much data must be in flight (research level)

A link is *saturated* when data arrive at its full bandwidth without pauses. If too few requests are outstanding, the link is idle between the responses. Beyond a certain number, additional requests do not increase the throughput. The two limits of the formula determine this number.

**The derivation.** From here on $\tau$ is a single round-trip time. Assume that each request requires one round trip. It is then answered after the time $\tau$ at the earliest. If the reader always keeps $n$ requests outstanding, at most $n$ responses arrive in each round trip, and together they carry $n\,s$ bytes. The throughput is therefore at most $n\,s/\tau$, while the link allows at most $B$. The two limits are equal when

$$
n\,s \;=\; B\,\tau .
$$

The product on the right is the bandwidth-delay product. It is the amount of data that the link carries during one round trip, and the minimum that must be requested and still on its way, or *in flight*, to saturate the link. For 7.5 GB per second and 100 milliseconds it is 750 MB. That corresponds to six requests of 128 MB, or about 47,000 of 16 KB. If only 1 GB per second is available, 100 MB are sufficient.

> **Calculation.** Data in flight to saturate the link: 7.5 GB/s × 0.1 s = 750 MB; 750 MB ÷ 128 MB = 5.9; 750 MB ÷ 16 KB = 46,875

This amount is necessary but not always sufficient. If each request takes $k$ round trips, $k$ times as much is required. A few large requests also require more, because each takes time to transfer, and a single connection can have a limit of its own.

**Two lower bounds on the time.** The formula can be inverted. Reading $V$ bytes in $m$ requests takes at least

$$
t \;\ge\; \max\!\left(\frac{m\,k\,\tau}{n},\; \frac{V}{B}\right).
$$

For the transfer of MM-L the paper gives neither $m$, $k$, nor $n$, so only examples are possible. Assume 10,000 requests with three to seven round trips each. Sent one after another, they wait 50 to 117 minutes, and the upper value is close to the 2 h 03 min of the transfer. With 16 of them outstanding, only 3 to 7 minutes remain. The transfer of 2,631 GB takes 44 minutes at 1 GB per second and 110 minutes at 0.4. The result thus depends mainly on $n$. From the published values we cannot derive that latency dominated, as the authors found in their system.

> **Calculation.** Two lower bounds for the transfer: Latency, one request after another: 10,000 × 3 × 0.1 s = 50 min, and 10,000 × 7 × 0.1 s = 117 min; Latency, 16 requests outstanding: 50 min ÷ 16 = 3 min, and 117 min ÷ 16 = 7 min; Transfer: 2,631 GB ÷ 1 GB/s = 44 min, and 2,631 GB ÷ 0.4 GB/s = 110 min

On the system itself one measurement can distinguish the two causes: copy one large file over the same link at the same hour. If this transfer is fast, latency is the cause.

**To remember.** To use the full bandwidth of a link, keep at least the product of bandwidth and round-trip time in flight.

### What was changed, and what the delay had cost

An obvious remedy would have been a faster link. It would have increased the bandwidth of each task, but it would not have reduced the latency. The team instead used information that was available in advance. Evaluations are scheduled at a fixed interval, typically every thousand steps [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization]. The trainer therefore always knew which checkpoint would be evaluated next, but the storage system did not.

The storage system was changed to use this regularity. It now begins to replicate such a checkpoint as soon as the trainer begins to save it [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization], in large pieces, and keeps the copy close to the machines that run the evaluations. In addition, if a run shows signs of an anomaly, its evaluation is allocated bandwidth before less urgent traffic [Chen et al. 2026 (OSDI), Section 3.3 Training-Aware I/OOptimization].

For MM-L the duration of the merge decreased by about 71% [Chen et al. 2026 (OSDI), Section 3.4 Evaluation], from 123 to about 36 minutes. If nothing else changed, the entire cycle would take 2 h 49 min.

> **Calculation.** The cycle after the change: 123 min × (1 − 0.708) = 36 min; 256 min − 123 min + 36 min = 169 min = 2 h 49 min

The gain is larger than these minutes suggest, because the training cluster continues to compute until the result arrives. Over all 19 training tasks, delays in I/O had wasted 16,800 GPU-hours per regression, and afterwards 4,000 [Chen et al. 2026 (OSDI), Section 3.4 Evaluation]. For 156 regressions, 16,800 each amount to the 2.6 million GPU-hours of the introduction.

> **Calculation.** From one regression to all of them: 156 × 16,800 GPU-hours = 2.6 million GPU-hours

**To remember.** The trainer knew when the next evaluation was due. Sharing information that one side already has can be cheaper than a faster link.

## 6. What changes with scale

**In short.** A system that works in a small test can fail at full scale, because some loads and losses grow faster than the number of machines, or arrive simultaneously. The trainer is interrupted more often, and every interruption stops more GPUs. The scheduler has to find more nodes at the same moment. After an interruption, every machine reads the checkpoint at the same moment. Our example uses the published amounts per machine at ByteDance and assumes 1,250 machines. If all of them read from the store, it must deliver about 760 TB. If one copy is read and broadcast, it delivers about 9 TB. Control traffic can scale even less favourably. If every machine requests information about every other, ten times the machines cause a hundred times the traffic. Both loads can be estimated in advance.

The bottleneck of §5 can be identified by measuring the times. Other faults remain hidden until the cluster grows. A stack is usually built and tested at a small scale, and later the same scripts and stores serve many more machines. Most loads then grow in proportion, and a larger budget covers them. Others grow faster or arrive simultaneously, so they pass the small tests and fail when the large job starts. This section begins with the trainer and the scheduler, continues with the storage and the control traffic, and then shows how to estimate a load in advance.

### More interruptions, and each one more expensive

A synchronous job stops when any of its nodes fails (§2). With twice as many nodes, a failure is therefore about twice as frequent, if all nodes are equally reliable. Each failure also stops twice as many GPUs. The GPU-hours lost to interruptions thus grow with the square of the size of the job, as long as the time for a recovery remains the same.

**An example.** During 54 days of the training of Llama 3 on up to 16,384 GPUs, Meta counted 466 interruptions [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], of which 419 were unexpected [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. That is one unexpected interruption about every three hours, if all GPUs were in use for the whole period. At the same rate for each GPU, a job of the size of SmolLM3 would be interrupted about once in 5.5 days. A recovery by hand may be acceptable for the small job. For the large one it has to be automatic. In the period described by Meta, significant manual work was required only three times [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…]. Lecture 5.1 derives how the rate of failures grows with the size.

> **Calculation.** Time between interruptions at two sizes: Large job: 54 days × 24 h ÷ 419 = 3.1 h between interruptions; Small job: 3.1 h × 16,384 ÷ 384 = 132 h = 5.5 days

The same applies to slow processes. All machines wait for the slowest, and the more machines there are, the more likely it is that one of them is slow.

**To remember.** Plan recovery for the size of the job. If the job becomes ten times as large, the same recovery time costs about a hundred times as many GPU-hours.

The cost of interruptions and of slow hosts in numbers

Two estimates show how strongly the losses depend on the size of a job and on its slowest host.

**Interruptions.** The example compares the training of Llama 3 with a job of the size of SmolLM3 over a month. If each recovery took one hour, the large job would lose about 3.8 million GPU-hours in a month, a third of its time, and the small one about 2,100. The hour is an assumption, and Meta did not lose a third: it reports more than 90% effective training time [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.4 Reliability and Operational C…], so an interruption probably cost far less than an hour on average (see Lecture 5.3 §1).

> **Calculation.** GPU-hours lost at two sizes: Large job in 30 days: 720 h ÷ 3.1 h × 16,384 GPUs × 1 h = 3.8 million GPU-hours; Small job in 30 days: 720 h ÷ 132 h × 384 GPUs × 1 h = 2,100 GPU-hours

**Slow hosts.** In a run on images and video at ByteDance, loading the data for one sampled step took 5.35 seconds on average, but up to 42.72 on the slowest host [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls].

**To remember.** Repeat the first estimate with the recovery time that you have measured, because the loss is proportional to it.

### Starting many processes at once

A larger job is also more difficult for the scheduler. It must find more free and healthy nodes at the same moment, and then start thousands of processes together. The load on the scheduler thus arrives in bursts.

For every decision the scheduler reads and changes the state of all nodes, which is kept in a database. As the cluster grows, this database can become the limit. At Poolside its delays determined the speed of the decisions, and a placement took tens of minutes [Abadji et al. 2026, Section 2.1 Factory Principles, ‘Custom Workload Scheduler’]. After the team had written a scheduler of its own, a placement consistently took less than a minute [Abadji et al. 2026, Section 2.1 Factory Principles, ‘Custom Workload Scheduler’].

After the placement the nodes have to be prepared, for example by loading the software. At Meta this takes some minutes, and longer for very large jobs. Together with the more frequent interruptions of the preceding part, these minutes occur many times in a run (see Lecture 5.5 §3).

**To remember.** Measure the time from the request to the first training step at full size. At a small size the start is short, and it is paid only once.

Bursts at OpenAI and start-up times at Meta

**Bursts.** OpenAI, whose large jobs otherwise put little strain on it, described that a new job may create many hundreds of units at once, after which little changes for a long time [OpenAI, Kubernetes at 7,500 nodes, Our workload].

**Start-up.** At Meta, over training jobs of all sizes, the preparation of the nodes took 150 seconds at the median, and it can take 10 minutes or longer for very large language models [Choudhury et al. 2024 (MAST), Section 5.5 Scheduling Latency].

**To remember.** The published median covers jobs of all sizes, so measure the start of a large job separately.

### Many readers at the same moment

The third system that is strained by size is the storage. The load on a checkpoint store is highest at a restart. No machine can continue before all have loaded their part of the model, so all of them read simultaneously.

They also read far more than was written. Large jobs train several replicas of the model in parallel, each on different data (data parallelism, Lecture 4.1). The replicas are identical [Wan et al. 2024, Section 4.1 Optimized Plan Generation], so only one is saved, and all machines share the work of writing it. At the restart the memory of every GPU has to be filled again.

**An example.** In a training run on text at ByteDance, each machine, or *host*, wrote 7 GB of a checkpoint and read 607 GB at a restart [Chen et al. 2026 (OSDI), Section 2.2.2 Data Types] on average. The paper does not state the number of hosts. We assume 1,250. The checkpoint then has a size of about 9 TB. The hosts read about 760 TB, or 86 times as much. The factor of 86 does not depend on our assumption.

> **Calculation.** Bytes written and read: Written: 1,250 × 7.03 GB = 8.8 TB; Read: 1,250 × 606.57 GB = 758 TB; 606.57 ÷ 7.03 = 86

**Read once and broadcast.** The hosts of one replica read the checkpoint together and pass the parts on to all others over the fast network between them. With the values above, the store would deliver about 9 TB, regardless of the number of replicas in the job. Figure 4 compares the two methods for our example.

**Figure 4.** When a job restarts and every host reads its data from the store, the store must deliver many times the size of the checkpoint that it holds. If one replica reads the checkpoint and broadcasts it, the network between the hosts carries the remaining traffic. *Try:* double the number of hosts and compare the two bars. *Simplified:* the amounts per host are from ByteDance’s trace of a large text model. The number of hosts and 8 GPUs in each are assumed, because the paper does not state them, and the picture on the right is our calculation for another design. We assume that each host always requires the same amount, that all of it is read from the store on the left, and that the hosts of one replica of the model do the reading on the right.

A store can also keep several copies of the files that all hosts request. This shortens the queue for each file, but the store still delivers every byte. Which method is preferable depends on which resource has spare capacity at the restart, the store or the network between the hosts, and on whether other jobs would be disturbed. The folded part “Two ways to relieve the store at a restart” compares the methods.

**To remember.** Estimate what the store must deliver when all machines read simultaneously, because this can be many times the size of the checkpoint.

Two ways to relieve the store at a restart

The load on a store at a restart can be reduced by more copies of the files, or by reading once and broadcasting. The load is concentrated on a few *hot files*. Some, such as the manifest, are required by every process. In an experiment at ByteDance with 2,048 GPUs, 5% of the files accounted for 39% of the peak request load [Chen et al. 2026 (OSDI), Section 4.2 The Anatomy of an I/O Storm].

**More copies in the store.** The trainer knows before a restart which files will be hot. At ByteDance it informs the store in advance [Chen et al. 2026 (OSDI), Section 4.3 Proactive Hotspot Prediction], and the store creates more copies of them. In the experiment, 128 copies reduced the loading time from 38 to 23 seconds [Chen et al. 2026 (OSDI), Section 4.4 Evaluation and Discussion].

**Read once and broadcast.** At Poolside one replica of the model reads the checkpoint and broadcasts the weights to all others [Abadji et al. 2026, Section 3.1 Architecture & Training, ‘Data Loading and Checkpointing’]. In ByteCheckpoint, a system that ByteDance published in 2024, the replicas divide the reads evenly among themselves, which avoids duplicates, and then exchange the parts [Wan et al. 2024, Section 4.1 Optimized Plan Generation].

|                                      | More copies                         | Read once, broadcast                              |
|:-------------------------------------|:------------------------------------|:--------------------------------------------------|
| Requests to one file                 | distributed over the copies         | few                                               |
| Bytes from the store, in our example | about 760 TB                        | about 9 TB                                        |
| Requirement                          | a store that accepts advance notice | a fast network with spare capacity at that moment |

**The assumptions of our example.** If a host has 8 GPUs, 607 GB correspond to about 76 GB per GPU. The assumed 1,250 hosts give a checkpoint of about 9 TB. This is consistent with the 5 to 10 TB that the paper reports for this model. The paper does not state whether some of the 607 GB were received from other machines. If so, the store delivered less.

> **Calculation.** Bytes loaded per GPU: 606.57 GB ÷ 8 GPUs = 76 GB

> **Calculation.** Number of hosts consistent with the published size: 5 TB ÷ 7.03 GB = 711 hosts; 10 TB ÷ 7.03 GB = 1,422 hosts

If the store in our example delivers the 760 TB in the 110 seconds that loading took on average, it requires a throughput of 6.9 TB per second. The store that Meta used to train Llama 3 reaches a peak of 7 TB per second [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’], so this load would use almost the full peak throughput of such a store.

> **Calculation.** Throughput at the restart: 606.57 GB ÷ 109.79 s = 5.5 GB/s per host; 1,250 × 5.5 GB/s = 6.9 TB/s

ByteDance’s later paper gives reasons against unrestricted peer-to-peer transfer between any two machines. Several jobs share the network, and such traffic would disrupt the communication of the others [Chen et al. 2026 (OSDI), Q1: What if we used Peer-to-Peer (P2P) distribution for model loading?]. One slow machine would also delay the start of the entire job [Chen et al. 2026 (OSDI), Q1: What if we used Peer-to-Peer (P2P) distribution for model loading?]. The same paper names a broadcast of limited scope, or a combination of both methods, [Chen et al. 2026 (OSDI), Section 4.5 Future Directions] as a direction for the future. Meta uses an intermediate design, with spare memory in the GPU hosts as a distributed cache [Meta 2026, AI storage blueprint, Dealing With Spikes and Hot Spots], which serves on average 80% of all requests, not only of those at a restart [Meta 2026, AI storage blueprint, Dealing With Spikes and Hot Spots].

The texts that we hold do not compare these methods on the same job. The choice depends on which resource has spare capacity at the restart, the store or the network between the hosts. If the store is shared with others and the network has spare capacity at the start, reading once is the natural choice. If other jobs load the network, copies in the store disturb them less.

**To remember.** More copies distribute the requests, whereas reading once and broadcasting also reduces the bytes that the store delivers.

### Messages that grow faster than the cluster

Besides data, the machines of a cluster exchange control traffic, short messages about which machines are present, which are busy, and where a service can be found. We call the services that maintain this information the *cluster manager*. In Kubernetes, a widely used one, they are named the control plane, but they are unrelated to the research control plane of §2. The messages are small, so they are easily omitted from a plan.

The difficulty lies in their number. Assume that every machine maintains a list of all machines, and that the list is sent to every machine when it changes. With 100 machines, 100 lists of 100 entries are sent, or 10,000 entries. With 1,000 machines it is a million. The traffic thus grows quadratically: ten times the machines cause a hundred times the traffic, and a test on a tenth of the cluster shows only a hundredth of the load.

> **Calculation.** Entries sent after one change: 100 × 100 = 10,000; 1,000 × 1,000 = 1,000,000; Ten times the machines, a hundred times the entries

**An example.** This occurred in a cluster of 7,500 machines at OpenAI. The traffic for such lists grew with the square of the number of machines and occasionally reached 1 GB per second or more [OpenAI, Kubernetes at 7,500 nodes, API servers]. A new version of the interface, which divides the list into small parts, reduced this load by a factor of 1,000 [OpenAI, Kubernetes at 7,500 nodes, API servers].

**To remember.** If every machine requests information about every other, ten times the machines cause a hundred times the traffic, and a small test does not reveal it.

An outage caused by control traffic

OpenAI had a serious outage of this kind in December 2024. A new monitoring service caused every machine to send requests to the cluster manager whose cost increased with the size of the cluster [OpenAI incident report, December 2024, ¶14]. Tests had not detected it, because the effect was strongest in the largest clusters, and addresses cached on each machine initially concealed the failure [OpenAI incident report, December 2024, ¶14]. Lecture 9.5 §3 analyses the outage.

**To remember.** Introduce a service that runs on every machine step by step, and observe the load on the cluster manager at each step.

### Estimating the load on an interface before it is built

Three quantities often show in advance whether an interface will be fast enough: the bytes, the requests, and the messages. Each is compared, at its peak load, with the capacity of the system.

**An example.** A team plans a cluster of 2,000 machines. A checkpoint of 5 TB is to be evaluated every hour in another data centre. The link is shared, and 1 GB per second is available for this task. All values are assumed.

- **Bytes.** Divide the volume by the bandwidth that is actually available. 5 TB at 1 GB per second take 83 minutes. [Calculation: The volume for the planned cluster: Bytes: 5 TB ÷ 1 GB/s = 5,000 s = 83 min] The next checkpoint is saved after 60, so the transfers fall further and further behind. The team must transfer less, for example only the weights, or evaluate less often.
- **Requests.** Estimate the total latency: the number of requests, times the round trips of each, times the round-trip time, divided by the number of requests outstanding.
- **Messages.** Multiply the number of machines that send requests by the size of the response.

**To remember.** Estimate bytes, requests, and messages at peak load, and compare each with the capacity of the system.

Requests and messages of the planned cluster

The same plan is continued here for the other two quantities, again with assumed values.

**Requests.** The round-trip time to the other data centre is assumed to be 10 milliseconds, a tenth of that in §5. If 100,000 tensors require two round trips each, they wait 2,000 seconds one after another, and 100 seconds with 20 requests outstanding. That is small compared with 83 minutes.

**Messages.** If each machine requests a list of all machines once a minute, with 1 KB per entry, the responses amount to 67 MB per second. With 20,000 machines it would be 6.7 GB per second.

> **Calculation.** Requests and messages of the planned cluster: Latency, one request after another: 100,000 × 2 × 0.01 s = 2,000 s; Latency, 20 requests outstanding: 2,000 s ÷ 20 = 100 s; Messages: 2,000 × 2,000 × 1 KB ÷ 60 s = 67 MB/s; Messages with 20,000 machines: 20,000 × 20,000 × 1 KB ÷ 60 s = 6.7 GB/s

**To remember.** Repeat the estimate for ten times the machines. The quantity that then exceeds its limit first deserves the test at full scale.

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

**To remember.** Use each value on its own, because values from different companies and years do not describe one system.

## 7. Building and running a stack

**In short.** Training frameworks and file formats are freely available, whereas machines, storage, and records are mostly left to the team. An interface requires one owner, and the heaviest consumer of the object should write its test. When every component appears healthy but the system as a whole is slow or incorrect, compare what one side sent with what the other received. To decide what to improve, first eliminate the risks that could stop the entire run, and then begin at the interface where most GPU-hours are lost.

Few teams can build nine systems, and few need to. Many components can be adopted from others, and the remaining work lies at the interfaces between the adopted parts. This section describes what open projects provide, who should be responsible for an interface, how a faulty one is identified, and how to decide what to improve next.

### What open projects provide

A team that starts today finds mature free software for the parts that are similar everywhere: training frameworks, checkpoint formats, inference engines, evaluation frameworks, and schedulers. What depends on one organisation is mostly left to the team: the quotas, the capacity and protection of the storage, the selection of the data, the operation of many replicas, and the complete recording of every run.

A training framework has to meet similar requirements in every organisation, so many organisations can improve one version together. Storage and quotas, in contrast, depend on the hardware and the practices of a single organisation.

**To remember.** Adopt existing trainers and formats, which are freely available, and allocate your own effort to machines, storage, and records.

What can be adopted for each component

The projects in the table are examples, and the last column is the more important one.

| Component              | What can be adopted                                           | What is left to the team                               |
|:-----------------------|:--------------------------------------------------------------|:-------------------------------------------------------|
| Trainer                | training frameworks such as torchtitan and Megatron-LM        | little, apart from the configuration                   |
| Checkpoint store       | formats such as DCP, Orbax, and safetensors                   | the retention policy                                   |
| Data platform          | data loaders for prepared data                                | selecting, filtering, and mixing the data              |
| Evaluation service     | evaluation frameworks such as OLMES and Inspect               | triggering the evaluations, and collecting the scores  |
| Serving fleet          | inference engines such as vLLM, for each replica              | many replicas, and the routing of requests among them  |
| Sandbox service        | software that runs agents in isolated environments            | the machines for them                                  |
| Scheduler              | Slurm, or Kubernetes with an extension for gang scheduling    | quotas, priorities, and tests of the nodes             |
| Storage system         | rented stores, or free software                               | capacity, throughput, and protection against data loss |
| Research control plane | Marin, which keeps records of its runs, or a rented dashboard | the complete recording of every run                    |

**To remember.** For each component that you adopt, write down who in the team takes over what the project leaves open.

Eight open projects

The table shows what eight open projects cover. Some are a single component, such as a training framework or an inference engine, and others combine several components. They draw the boundaries differently, so two of them can overlap or leave a gap. The entries follow their own documentation, or for K2-Horizon the technical report, as read in December 2026. Such details change within months.

| Project                                                                           | What it covers                                                                                                                                                                                                         | What it leaves to others                                                                                                                                                                                   |
|:----------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| torchtitan (torchtitan README)                                                    | pretraining, fine-tuning, and reinforcement learning [torchtitan README, ¶7]                                                                                                                                           | scheduler, display of metrics [torchtitan README, Features]                                                                                                                                                |
| Megatron-LM (NVIDIA, Megatron-LM README)                                          | building blocks for training frameworks [NVIDIA, Megatron-LM README, About], also a server [NVIDIA, Megatron-LM README, Project Structure]                                                                             | scheduler and records not listed                                                                                                                                                                           |
| MaxText (MaxText documentation, architecture)                                     | training on JAX, with Orbax checkpoints [MaxText documentation, architecture, State management and persistence (checkpointing.py)]                                                                                     | the set-up of the cluster [MaxText documentation, architecture, Simple local or distributed execution]                                                                                                     |
| OLMo-core and Open Instruct (Olmo Team 2025 (Olmo 3)) (Ai2, open-instruct README) | mainly pretraining in one, and post-training in the other [Olmo Team 2025 (Olmo 3), ¶3]                                                                                                                                | evaluation, in a project of its own [Ai2, open-instruct README, Training Open Instruction-Following Language Models]                                                                                       |
| Marin (Marin README) (Marin tutorial, training a model)                           | data, training, and evaluation [Marin README, \<img alt="Marin" src="docs/design/marin-logo.svg" height="36" align="top"\> Marin], records, and a scheduler [Marin tutorial, training a model, Running the experiment] | storage                                                                                                                                                                                                    |
| K2-Horizon (Team et al. 2026g)                                                    | training, reinforcement learning, and evaluation [Team et al. 2026g, Section 1 Introduction]                                                                                                                           | scheduler (Slurm) [Team et al. 2026g, Section 3.2 Infrastructure, ‘Compute environment’], and parts of reinforcement learning, such as running agents in their environments [Team et al. 2026g, Figure 38] |
| prime-rl (Prime Intellect, prime-rl repository)                                   | training, reinforcement learning, evaluation, and a dashboard [Prime Intellect, prime-rl repository, Overview]                                                                                                         | scheduler, generation of answers (vLLM)                                                                                                                                                                    |
| vLLM (vLLM documentation, architecture)                                           | running the model [vLLM documentation, architecture, Engine Core Process] and answering requests                                                                                                                       | training. Routing between separate fleets is not listed                                                                                                                                                    |

**Conversion.** Training projects often store their checkpoints in a format of their own. To exchange models, they convert between it and the common format of Hugging Face. (torchtitan can also read and write that format directly [torchtitan README, Features].) The conversion tool has to implement both formats. In MaxText, the scripts that import an external model must map the names and the structure of the weights [MaxText documentation, architecture, A hub for open-source model training]. An error in this mapping can produce a file that opens without an error message and a model whose answers are degraded.

**Boundaries move.** torchtitan now covers reinforcement learning [PyTorch 2026, TorchTitan and TitanRL post, TitanRL], while Ai2 refers users of its post-training project to a separate one for evaluation. We expect code to be integrated where two sides must agree in every detail, and to be separated where many different users require it. Lecture 9.2 examines the design of such projects.

**To remember.** Projects are usually connected by converting checkpoints, so the conversion requires a test.

### Who is responsible for an interface

A component usually has a team that knows its responsibilities, whereas an interface lies between two teams. If a checkpoint arrives late, the training team can state that it was saved in time, and the evaluation team that it was evaluated immediately. Both are right, and the fault remains.

The reports that we read say much about how machines are allocated to teams (see the folded part “Documented divisions between teams” below). None of them names the owner of an interface. The following is therefore our own proposal, and it has not been tested.

- **One owner.** The team that produces an object is responsible for its format, because this team can change it.
- **A test by the heaviest consumer.** The team that reads the object most writes an acceptance test, because it bears the cost first. The format may change only if this test passes.
- **At full scale.** The test uses a real object, over the real link, and it reports the time. A test with a small file would have revealed little in the case of §5.

In that case the training team would own the checkpoint, and the evaluation team would supply the test: read a full checkpoint from the other data centre within half an hour. With a transfer time of two hours, the test would have failed. Lecture 9.8 §4 treats handovers between teams.

**To remember.** Assign each interface one owner, and let its heaviest consumer write the test, because this team bears the cost first.

Documented divisions between teams

The table shows what five reports say about the division of work between teams. Each report covers only a part of it.

| Organisation                                     | What is documented                                                                                                                                                                                                                                                                               |
|:-------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Meta (Choudhury et al. 2024 (MAST))              | Teams have a quota of machines [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta]. Above it they may run at the lowest priority and can be preempted, that is, stopped in favour of others [Choudhury et al. 2024 (MAST), Section 2 Background of ML Training at Meta]. |
| OpenAI (OpenAI, Kubernetes at 7,500 nodes)       | One team runs the clusters [OpenAI, Kubernetes at 7,500 nodes, Our workload], and the research teams have shares of them [OpenAI, Kubernetes at 7,500 nodes, Team taints], and can borrow unused capacity from each other [OpenAI, Kubernetes at 7,500 nodes, Team taints].                      |
| ByteDance (Chen et al. 2026 (OSDI))              | Storage, training infrastructure, and pretraining are three teams [Chen et al. 2026 (OSDI), Acknowledgments]. Their responsibilities are not stated.                                                                                                                                             |
| Poolside (Abadji et al. 2026)                    | Research and production share one codebase [Abadji et al. 2026, Section 2.1 Factory Principles, ‘2.1.2 Composable, Decoupled Components’].                                                                                                                                                       |
| Ai2 and Google Cloud (Ai2 and Google Cloud 2026) | Ai2 designed the model, the training data, and the evaluations [Ai2 and Google Cloud 2026, ¶10]. Google Cloud provided the machines, helped with the design, and improved the training software [Ai2 and Google Cloud 2026, ¶10].                                                                |

The paper by ByteDance names the teams only in its acknowledgements. It describes the information that passes from the trainer to the store, but not which team is responsible for it.

**To remember.** The allocation of machines to teams is well documented, whereas the ownership of interfaces is not documented at all.

### Finding the faulty interface

Each component has its own metrics, and all of them can appear normal while the system as a whole is slow or incorrect. The fault then probably lies at an interface. To locate it, measure across the boundary: compare what one side sent, and when, with what the other side received, and when.

| Symptom                                                      | Likely cause                                                    | First test                                                                        |
|:-------------------------------------------------------------|:----------------------------------------------------------------|:----------------------------------------------------------------------------------|
| GPUs are often idle at the start of a step                   | the data arrive too late                                        | run some steps with synthetic data held in memory                                 |
| A job is running, but no step has been completed for minutes | a process has been lost, and the others wait for it             | find the process that has not entered the exchange                                |
| All steps are slower than before by a similar amount         | one slow node                                                   | compare the computing time of the nodes, without the waiting                      |
| Jobs wait although nodes are free                            | the free nodes are too few for the group, or excluded as faulty | compare the request with the number of healthy free nodes                         |
| A transfer is far slower than the bandwidth of the link      | latency of many small requests, or contention                   | copy one large file over the same link                                            |
| Normal in small tests, but slow at full scale                | a load that grows faster than the number of machines            | repeat at a quarter and at half the scale, and compare                            |
| The quality of answers degrades, without an error message    | chat template, tokenizer, or code differ                        | give both sides the same input, and identify differences beyond a small tolerance |
| A result cannot be reproduced                                | the record is incomplete                                        | reproduce it from the record alone                                                |

**The case of SmolLM3.** Within hours of the launch, the training throughput fell steeply, and single sharp drops recurred [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’]. Two faults had produced a similar symptom. The large fall came from the storage: a shared store that was full had removed parts of the training data, which then had to be retrieved again [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’]. The single drops came from the data loader, whose memory use grew with the number of steps [Hugging Face, Smol Training Playbook, Long run (3.2M steps)]. In the terms of §4, the question of retention had remained open: the store was free to remove the files, and the trainer relied on them (Hugging Face, Smol Training Playbook). The repair of the first fault did not prove that it was the only one. Lecture 1.5 §5 follows the search step by step.

**To remember.** Compare what one side sent with what the other received. After each repair, verify that the symptom has disappeared.

How the two faults of SmolLM3 were separated

The fall in throughput and the single drops had not occurred in the test runs of SmolLM3. The team listed the differences from them: more data, more steps, and possibly the state of the hardware. The metrics showed that the large fall correlated with spikes in the latency of disk reads [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’].

Other teams used the same shared store. When it is full, it evicts files that have not been read for a while to a remote store. During the run it had begun to evict parts of the training data, which then had to be retrieved again [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#1—The Vanishing Throughput’].

The team moved the data to the local disks of the nodes, but the single drops continued [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#2—The Persistent Throughput Drops’]. A test on a single node reproduced the same drops, regardless of which node was used, which ruled out the hardware as the cause [Hugging Face, Smol Training Playbook, Scaling Surprises, ‘Mystery \#2—The Persistent Throughput Drops’]. Only the number of steps remained. The data loader built one index whose size grew with the number of steps [Hugging Face, Smol Training Playbook, Long run (3.2M steps)], and its increasing use of memory caused the drops [Hugging Face, Smol Training Playbook, Long run (3.2M steps)].

**To remember.** List what differs between the run that works and the run that fails, and test one difference at a time.

### Deciding what to build next

The most frequent complaint is a poor criterion for what should be improved first. A slow evaluation is noticed every day, while a missing backup is noticed only on the day of the failure. Five steps give a better order. They are our own, because the reports do not say how the organisations decide.

1.  List the interfaces, and for each the object that passes.
2.  Estimate the peak load, and compare it with the capacity of the system (§6).
3.  Estimate the GPU-hours lost each month because of this interface.
4.  Determine whether one side already has information that would help the other (§5).
5.  Eliminate first the risks that could stop the entire run, such as a restart that has never been tested. Then begin where most GPU-hours are lost.

**An example.** A team has 1,000 GPUs and has tested its restart. All values are assumed. The job is interrupted four times a month, and each restart takes 30 minutes, which costs 2,000 GPU-hours. Evaluation results arrive four hours late, and once a month they would have stopped a degraded run, which costs 4,000. The configurations of runs are not recorded, and once a month a result must be reproduced, which occupies 200 GPUs for three days and costs 14,400. Probably the cheapest of the three improvements, a file with the configuration of every run, saves the most.

> **Calculation.** GPU-hours lost each month in the example: Restarts: 4 × 0.5 h × 1,000 GPUs = 2,000 GPU-hours; Late evaluation results: 4 h × 1,000 GPUs = 4,000 GPU-hours; Reproduced runs: 200 GPUs × 72 h = 14,400 GPU-hours

**To remember.** First eliminate the risks that could stop the entire run. Then begin where most GPU-hours are lost.

## 8. Summary

**In short.** A stack consists of systems with different functions, rhythms, and ways to fail, and of the interfaces between them. Learn what each system needs from the others, follow a failure through all of them, estimate the peak load before building, and assign every interface an owner.

- **Overview.** Our reference architecture has nine components in three groups: shared infrastructure, model production and serving, and evaluation and tracking. A small team can cover most of them with existing tools. Separate two functions only if they require different machines, serve different users, or change at a different pace.
- **Scheduler.** It allocates all nodes of a job together, excludes defective ones, and starts a failed job again. It does not know whether the job makes progress, and it does not restore the state of the training.
- **Trainer.** One step is a computation of all processes together. A lost process therefore stops the job, and a slow one delays all others.
- **Data, storage, and evaluation.** Late data are noticed at once, and wrong data are not. The storage has to be planned for its bursts. The evaluation finds faults that the metrics of the trainer do not show, provided that a missing score is noticed.
- **Serving fleet.** Its replicas are independent, so a failure costs a part of the capacity and not the whole service.
- **A run.** The time lost after a failure is the sum of detection, replacement, data, loading, and repeated steps, which belong to different systems. The largest part should be reduced first.
- **Interfaces.** Both sides must know the name, format, completeness, compatibility, load, retention, and owner of what passes. This applies to signals and to code for sandboxes as well as to files.
- **One interface measured.** Latency prevents a reader of many small tensors from using the bandwidth of a long link, and training continues without the result. Large requests, many of them outstanding, and an early start of the transfer all help.
- **Scale.** The GPU-hours lost to interruptions, and some control traffic, grow with the square of the number of machines. Both appear harmless in a small test, but they can be estimated.
- **Work on a stack.** If every component appears healthy and the system as a whole does not, the fault probably lies at an interface. First eliminate the risks that could stop the entire run, and then improve the interface where most GPU-hours are lost.

## 9. Open questions

- **Can one checkpoint format suit all its readers?** ByteDance’s authors suggest packing small tensors into contiguous blocks and separating the optimiser state from them [Chen et al. 2026 (OSDI), Section 3.5 Future Directions]. They do not state what this would cost the writer.
- **Will the transfer of weights become a component of its own?** Zhou and others argue in a preprint of 2026 that tensors, such as weights, checkpoints, and caches, should be managed by an independent layer [Zhou et al. 2026c, 1. Introduction]. Whether a large organisation uses such a layer in production is not reported in the texts that we hold.
- **In which order do stacks develop?** The reports describe established stacks. They do not state when a team separated its systems, or what this cost.

## 10. Check yourself

**Explain**

1.  One of 500 nodes of a training job fails, and one of 500 replicas of a serving fleet fails. What happens in each case, and why is there a difference?
2.  A scheduler reports that a job is running, but no checkpoint has been written for six hours. How is this possible, and which system should have reported it?
3.  Why is a training checkpoint several times larger than the finished model? Which other reader of a checkpoint would prefer the smaller form?
4.  A transfer over a link with a bandwidth of 7.5 GB per second achieves 0.36. No component is defective. How is this possible?

**Estimate**

5.  A job on 1,000 GPUs saves a checkpoint every 3 hours. A node fails 2 hours after the last one. The failure is detected after 10 minutes, and the restart takes 20. How many GPU-hours are lost? Which helps more, a restart in half the time or a checkpoint every hour?
6.  One node of a job with 100 nodes needs 5% more time for its part of every step. How much of the job’s throughput is lost, and to how many missing nodes does this correspond?
7.  A job on 1,024 GPUs trains 256 copies of a model, each divided over 4 GPUs. Every copy processes 4 sequences of 8,192 tokens in a step, and the throughput is 4,000 tokens per second for each GPU. How long does one step take? How long can the data loader take for a batch without delaying the trainer?
8.  A checkpoint has 4 TB. The job runs on 500 machines, and at a restart each of them loads 200 GB. How much must the store deliver if every machine reads for itself, and how much if one copy is read and broadcast? Which throughput does the store need in the first case, if the loading may take 100 seconds?
9.  A reader requests 1 MB at a time and keeps 16 requests outstanding. The round-trip time is 100 milliseconds, and the bandwidth of the link is 7.5 GB per second. What throughput can it reach at most? Which helps more, twice the bandwidth or requests of 16 MB?
10. A monitoring service runs on every machine and requests a list of all machines once a minute. In a test with 100 machines the cluster manager delivers 1 MB per minute. How much is it with 5,000 machines?

**Diagnose**

11. A large job has been waiting for two days, although the scheduler shows enough free nodes in total at some moments of each day. Name two possible reasons.
12. After an update of the inference engine, the answers of a model are slightly worse. The weights are the same, and no error is reported. What do you check first?
13. The transfer of a checkpoint takes three hours, in the morning and in the evening. A colleague copies one large file over the same link. In the morning it reaches the full bandwidth, in the evening a tenth of it. What do you conclude?

**Decide**

14. Your team evaluates its checkpoints inside the training cluster. A separate evaluation cluster is proposed. Which information do you require before you agree?
15. A job with 2,000 GPUs restarts slowly, because all machines read the checkpoint simultaneously. You can create more copies in the store, or read once and broadcast. Which load does each method reduce, and what determines the choice?

Answers

1.  The training job stops, because every step requires the contribution of all processes, and it restarts from the last checkpoint. The fleet loses 0.2% of its capacity and the requests in progress on that replica, because replicas do not wait for each other (§2).
2.  The scheduler sees that the processes exist. They may all be waiting for one lost process. The trainer or a monitor of its progress should have reported that no step was completed (§2).
3.  The run also requires the optimiser state, which holds several values for every weight, and its position in the data. An evaluation requires only the weights (background).
4.  The transfer is limited by latency. If the reader requests many small tensors, most of the time passes between request and response, and the link is idle. Contention with other tasks on the same link can reduce the available bandwidth as well (§5).
5.  10 min + 20 min + 120 min of repeated steps = 150 min, or 2,500 GPU-hours. A restart in half the time saves 10 minutes. With a checkpoint every hour, at most 60 minutes of steps are repeated, so at least 60 minutes are saved here. The additional time for saving has to be subtracted (§3).
6.  Every step takes 1.05 times as long, so the throughput falls to 95.2%. The loss of 4.8% corresponds to almost five nodes (§2).
7.  A batch has 256 × 4 × 8,192 = 8.4 million tokens, and all GPUs together process 1,024 × 4,000 = 4.1 million tokens per second. One step takes about 2 seconds. The loader works ahead, so on average it has to prepare a batch in less than these 2 seconds. A single slow batch does no harm if enough batches are ready (§2).
8.  500 × 200 GB = 100 TB, 25 times the checkpoint, or 4 TB if one copy is read and broadcast. In the first case the store needs 100 TB ÷ 100 s = 1 TB per second. In the second, the network between the machines has to carry the rest (§6).
9.  16 × 1 MB ÷ 0.1 s = 160 MB per second, about 2% of the bandwidth. A faster link changes nothing, because latency sets the limit. Requests of 16 MB allow 2.56 GB per second, sixteen times as much (§5).
10. The load grows with the square of the number of machines. 5,000 is 50 times 100, so the load is 2,500 times as large, or 2.5 GB per minute (§6).
11. The free nodes may include some that are excluded as defective. Other jobs of higher priority, or small jobs that fit into the gap, may receive the nodes before enough are free for the whole group. A quota that is used up, or data that are not yet at the right place, are further possibilities (§2).
12. Give the old and the new engine the same input, and compare the outputs. If they differ by more than a small tolerance, compare the chat template, the tokenizer, the image preprocessing, and the model code (§4).
13. The transfer is limited by the latency of small requests, since it takes just as long when the link is free. Contention does not limit it yet, because even the tenth that is available in the evening is sufficient for it. Larger requests help at both times. In the evening the gain ends at this tenth, unless the transfer is given priority or scheduled at another hour (§5, §7).
14. Whether the evaluations can run on other, cheaper machines, and whether they measurably disturb the training. Then the cost of the new interface: the size of a checkpoint, how often it must be transferred, over which link, and who will own this transfer (§1, §7).
15. More copies distribute the requests, but the store still delivers every byte. Reading once reduces the bytes from the store and loads the network between the hosts. The choice depends on which of the two has spare capacity at the restart, and on whether other jobs would be disturbed (§6).

## 11. Limits of the evidence

**In short.** The reference architecture, the seven questions, and the recommendations are our own. The numbers are mostly reported by the companies that operate the systems, and each describes one system at one time.

The texts that we hold do not compare two designs of a stack for the same work. The lecture can therefore show which faults occurred in single cases and why, but it cannot prove that one division into components is better than another. Three limitations are the most important.

- **The description of the systems in §2 is general.** How a scheduler, a trainer, or an engine works in outline is common engineering knowledge. The statements with a source each give an example from one organisation, and other systems may differ in detail. The ten hours in §3 are constructed.
- **Much rests on few sources.** The run in §3 is one account by its own team. The case of §5 and the restart in §6 are from the same study by ByteDance. Most of its times were measured in production, and those for additional copies in the store in an experiment. The authors of the measurements had also developed the remedy.
- **Large stacks are documented only in part.** The reference architecture combines components from different companies and years.

**To remember.** Treat the reference architecture as our proposal, and each number as an example from one system.

Table of evidence

The table lists each main result of the lecture with its source.

| Result                                                                 | Source                    | Kind of source                          | Year         |
|:-----------------------------------------------------------------------|:--------------------------|:----------------------------------------|:-------------|
| Stack and faults of SmolLM3                                            | Hugging Face, handbook    | account by the team                     | 2025         |
| Course of the run of SmolLM3 in §3, without the ten hours of Figure 2  | Hugging Face, handbook    | account by the team                     | 2025         |
| Interruptions in 54 days                                               | Meta, Llama 3             | technical report                        | 2024         |
| Interruption of a job in four steps                                    | DeepSeek, Fire-Flyer      | paper by the operator                   | 2024         |
| Placement in tens of minutes, then under one                           | Poolside, Laguna          | technical report                        | 2026         |
| Tests and exclusion of nodes                                           | OpenAI                    | company post                            | 2021         |
| One failed GPU stops a replica                                         | DeepSeek, DeepInfer       | documentation of the engine             | read in 2026 |
| Cycle of 4 h 16 min, 156 regressions, 2.6 million GPU-hours            | ByteDance, OSDI           | measured in production, by the operator | 2026         |
| Hot files at a restart, gain from more copies                          | ByteDance, OSDI           | experiment on 2,048 GPUs                | 2026         |
| Reasons for resharding a checkpoint                                    | ByteDance, ByteCheckpoint | count over six months                   | 2024         |
| Store for Llama 3                                                      | Meta                      | technical report                        | 2024         |
| Cache in the memory of GPU hosts                                       | Meta                      | company post                            | 2026         |
| Functions of a scheduler, quotas, number of jobs, time for preparation | Meta, MAST                | paper by the operator                   | 2024         |
| Data service, transfer of weights, records                             | Poolside, Laguna          | technical report                        | 2026         |
| Control traffic in a cluster of 7,500 machines                         | OpenAI                    | company post                            | 2021         |
| Outage caused by a monitoring service                                  | OpenAI                    | incident report                         | 2024         |
| Platform for sandboxes                                                 | DeepSeek, DSec            | paper by the operator                   | 2026         |
| Two groups of machines, files of tokens                                | Apertus                   | experience report                       | 2026         |
| Differences between published scores                                   | OLMES                     | paper                                   | 2024         |
| Formats and open projects                                              | their documentation       | primary documentation                   | read in 2026 |
| Step time, lost time, and interruptions by size                        | our calculations          | estimates from published values         | –            |
| Bound on the throughput over a long link                               | our formula               | upper bound, not measured               | –            |
| Nine components, seven questions, five steps                           | this lecture              | our synthesis                           | –            |

**Where the sources agree.** ByteDance evaluates on older machines, separate from training. The developers of the open model Apertus did the same. They used a partition of older GPUs [Coles et al. 2026, II-C The Machine Learning Platform] mainly for data preprocessing, evaluation, and inference [Coles et al. 2026, II-C The Machine Learning Platform]. Poolside and OpenAI both reached the limits of their cluster managers, and both changed what passes through them.

**Where they differ.** DeepSeek developed a store for its requirements, while ByteDance adapted its existing one. For restarts there are several methods, even within one company (see “Two ways to relieve the store at a restart” in §6), and these texts do not compare them by measurement.

**Where a source disagrees with itself.** The paper by ByteDance gives the reduction from 16,800 to 4,000 GPU-hours per regression in one place, and per evaluation in its summary. The total of 2.6 million for 156 regressions agrees with the first reading (§5), which is used here.

## Further reading

- Chen et al. (2026), on ByteDance’s data pipelines: the source of the case in §5, with measurements from production (Chen et al. 2026 (OSDI)).
- Hugging Face, *The Smol Training Playbook* (2025): the run of §3 and §7, told by the team, with its faults (Hugging Face, Smol Training Playbook).
- Choudhury et al., *MAST* (2024): how a scheduler works at the scale of a large company, with queue, priorities, and placement near the data (Choudhury et al. 2024 (MAST)).
- Grattafiori et al., *The Llama 3 Herd of Models* (2024), section 3.3: machines, storage, and interruptions of a large run (Grattafiori et al. 2024).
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
- deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. deepseek-ai/DeepInfer: doc/inference_deployment_qa.md. https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Gu et al. 2024b. OLMES: A Standard for Language Model Evaluations. https://arxiv.org/abs/2406.08446
- Huang et al. 2026j. DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale. https://arxiv.org/abs/2609.22978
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
