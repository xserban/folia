# Codebase architecture

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-2-codebase-architecture/ · Version 0.15 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Megatron-LM issue 7452, Summary], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how the division of code decides in how many places a change to a model has to be made, and whether a forgotten place is noticed. The lecture continues the example of Lecture 9.1 and builds on Lectures 1.3 (how a parallel program is written) and 1.5 (tests of such programs).*

## Introduction

The code that trains and serves large models is changed every day while runs are in progress. New kinds of attention, faster kernels, and new ways of dividing a model among accelerators all arrive in the same files. The same model also exists in this code more than once. Its computation is written down, and so are the rules by which its gradients are summed, the format in which its weights are stored, and often a second computation in the program that serves it. Each of these parts holds facts about the model, and they have to agree.

A program in which two of them disagree often continues to run. The shapes of the numbers fit, the loss falls, and the result is slightly wrong. How code is divided therefore decides in how many places a change has to be made, and whether a forgotten place is noticed. At large scale the question becomes harder, because the same model runs in many parallel layouts, because many teams change the code at the same time, and because a run that was started with a silent fault costs weeks of compute.

Lecture 0.2 §2 introduced the trainer and the serving fleet as separate systems. This lecture examines the code inside them. It asks how a codebase for large models can be divided so that a change is made in one place, and so that a wrong call fails at once instead of producing wrong numbers.

**Running example.** The invented team of Lecture 9.1 has six members, 64 GPUs, and a model of one billion parameters. It wants to test one small change of the attention, the normalisation of queries and keys. §1 makes this change in small codebases that we wrote and ran for this lecture. §3 to §5 follow the same team when it serves the model, misspells an option, restarts a run, and adds a second model to its program.

**Sources.** Most of the evidence is practice described by its developers: source files, guides, design documents, release notes, and public discussions of open projects, read in December 2026. These texts change quickly, so each comparison names a version or a date. We found no measurement that shows which division of code is easier to maintain over time. Advice that goes beyond the sources is marked as ours.

**Outline.** The background explains modules, process groups, and parallel layouts. §1 follows the change through two codebases and asks which forgotten places stay silent (Figure 1). §2 compares where published frameworks state the parallel layout. §3 asks whether the trainer and the server should share one definition of the model. §4 treats configurations and the number of their combinations (Figure 2). §5 follows one wrong call through three interfaces (Figure 3). §6 describes reviews and owners of code, and §7 collects the decisions.

**To remember.** State each fact about the model in one place, and let the program check it. Count the places that a change touches, and ask which of them would fail without a message.

## Background: modules, groups, and layouts

**In short.** A model is a tree of modules, and each module receives its settings when it is built. A run on many accelerators divides the ranks into groups, and every collective needs the right one. The parallel layout states how the ranks are divided and which part of each weight a rank holds. This information has to reach every operation that communicates.

### Modules and their settings

In PyTorch and in the libraries for JAX, a model is a tree of modules. A module owns some weights and a function, usually called `forward`, that computes with them. A layer of the model contains an attention module and a feed-forward module, and these contain smaller ones. Each module is built by its constructor, a function that receives sizes and settings. What the constructor does not receive, the module has to find elsewhere, for example in a variable that the whole program shares.

The *configuration* is the complete set of settings from which a run is built. A *framework* is a codebase that others use for their own models. It offers extension points, places where a part can be exchanged without editing the code around it.

### Groups and parallel layouts

A distributed job consists of ranks, usually one process for each accelerator. A collective such as an all-reduce, a sum over ranks, is called on a process group, a subset of the ranks. Each rank belongs to several groups at once, for example to one group that divides the layers and to another that processes different data. A device mesh is the table from which such groups are derived.

In this lecture, a *parallel layout*, or layout for short, states two things: how the ranks are divided into groups, and which part of each weight and each activation a rank holds. Tensor parallelism is the case used most here. The matrices of a layer are divided over a group, every rank computes a part, and an all-reduce adds the partial results (see Lecture 4.2 §1). Lecture 1.5 §2 names the three states a value can have in such a program: replicated on all ranks, partial, or sharded.

The mathematics of the layer does not change with the layout. What differs between codebases is which part of the code knows the layout.

**To remember.** Every operation that communicates needs to know its group and the state of its input. The division of the code decides where this knowledge is written.

## 1. One change in two codebases

**In short.** A team adds two small weights to its attention. In a first small codebase of ours, the parallel layout is written into the model and its rules stand in separate lists. Five places change, and three of them gave no message when we forgot them. In a second one, the layout is declared beside the model, and two places change. Two of the silent places disappear with a single table that has to name every weight, and such a table can be added to the first codebase too. A wrong entry or a forgotten computation can remain silent in both.

The benefit of a division of code appears when something is changed. We make one small change twice, count the places, and then forget one of them on purpose.

### The change

Runs on long documents have become unstable, and the team wants to test QK normalisation (see Lecture 3.1 §2). Each query and each key is brought to a standard size before the two are multiplied, and then multiplied entry by entry with a learned vector, the *gain*. One gain for the queries and one for the keys serve all heads. On a single GPU the change consists of two lines and two new weights.

The model runs in two layouts. Tests and evaluations use one GPU. Runs on long documents divide each layer over two GPUs, each of which computes half of the heads. The large matrices are divided together with the heads. The gain is needed by every head, so each GPU holds a whole copy of it.

The new weight thus differs from the old ones. Each copy is used only for the heads on its own GPU, so the gradient that a GPU computes for it contains only the contribution of these heads. The value is replicated, but its gradient is partial. The same holds for the weights of a normalisation under sequence parallelism (see Lecture 4.2 §2).

We wrote a small version of this attention, with four heads and vectors of two entries, and trained it once on one rank and once divided over two. In the first step, one rank alone finds the gradient (0.054, 0.091) for the gain of the queries. The two ranks of the divided version find (0.087, 0.039) and (−0.033, 0.052). Neither is right, but their sum is, because each rank receives the gradient of the common output once and unchanged.

> **Calculation.** Gradient of the query gain in the first step: First entry: 0.0866 − 0.0326 = 0.0540; Second entry: 0.0391 + 0.0516 = 0.0907; One rank with all four heads: 0.0540 and 0.0907

**To remember.** A weight that every rank holds whole, but uses only for its own part of the work, has a partial gradient. The gradient must be summed over the group, or the copies become different weights.

### The layout written into the model

We built the first codebase to show the effect of scattered rules. Each part that depends on the layout contains it directly. The attention is written twice, once for one GPU and once for the group. The training step contains two lists of names, and the program that joins a divided checkpoint contains a table. This is the part of the training step that finishes the gradients:

``` sourceCode
SUM_OVER_TP = {"q_gain", "k_gain"}      # changed

def finish_gradients(weights, tp):
    for name in SUM_OVER_TP & weights.keys():
        weights[name].grad = tp.all_reduce(weights[name].grad)
```

The first line lists the weights that are held whole but used for a part of the heads. The loop goes through those that the model contains and replaces the gradient on each rank by the sum over the group `tp`. Before the change the list was empty.

The five places of the change are listed below, with the consequence if one of them is forgotten. We forgot each of them once in our program.

| Place                                                             | What changes           | If it is forgotten                                                                                                                                                                     |
|:------------------------------------------------------------------|:-----------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1\. Attention for one GPU                                         | two lines, two weights | **silent** in our program: the old attention ignores the new weights, and the evaluation gives a loss of 0.80 where 0.54 is right. If names are compared at loading, the program stops |
| 2\. Attention for the group                                       | the same again         | the run trains without the change, and a later evaluation stops because the weights are missing                                                                                        |
| 3\. List of gradients to sum                                      | two names              | **silent:** the copies drift apart                                                                                                                                                     |
| 4\. List of weights that count once in the length of the gradient | two names              | **silent:** the length is slightly too large, so gradients are clipped too early and too strongly                                                                                      |
| 5\. Table for joining a checkpoint                                | two entries            | joining stops with an error                                                                                                                                                            |

The length of the gradient, usually called its norm, is the root of the sum of the squared gradients of all weights. If it exceeds a limit, the whole gradient is scaled down, or clipped. Each rank adds up these squares for the weights it holds, and the sums of all ranks are added. A weight that two ranks hold whole would therefore be counted twice.

We then left the two names out of the first list. After 200 steps the right gain of the queries is (0.46, 0.68). The faulty program holds (0.51, 0.72) on one rank and (0.46, 0.65) on the other. No error is raised, and the mean loss of the last 20 steps is 0.501 in both programs. When the checkpoint is joined, the table takes the copy of the first rank, so the evaluated model is not the one that was trained. Its loss on new data is 0.550, where the right program reaches 0.539.

Figure 1 compares this codebase with the two repairs described next.

**Figure 1.** The parts of three small codebases that one new weight touches, and what happened when a change was forgotten. With separate lists, five parts change and three are silent. With one complete table, three change, and with the layout beside the model, two. In the first two, a forgotten attention for one GPU is silent unless names are compared at loading. Weights that exist but are not used are silent in all three. *Try:* let the program compare names at loading, and choose a part to forget. *Simplified:* one new weight, two layouts, very small programs of ours, and only forgotten changes, not wrong ones.

**To remember.** Compare the copies of replicated weights from time to time. A difference between them is an error that the loss does not show.

### The layout declared beside the model

In the second codebase, the attention is written once, as for a single GPU. Beside it stands a declaration that says how each weight is divided:

``` sourceCode
class Attention:
    works_on = "heads"
    split = {"wq": "heads", "wk": "heads", "wv": "heads",
             "wo": "heads",
             "q_gain": None, "k_gain": None}    # changed
```

`works_on` states that each rank computes only its own heads. `split` contains one entry for each weight: the four matrices are divided by heads, and the two gains are held whole. A common part of the program, used by every module, reads this declaration:

``` sourceCode
def place(module, weights, tp):
    if set(weights) != set(module.split):
        raise ValueError("split not declared")
    ...

def finish_gradients(module, weights, tp):
    for name in weights:
        if module.works_on and module.split[name] is None:
            weights[name].grad = tp.all_reduce(weights[name].grad)
```

`place` runs once at the start and gives each rank its part of the weights. It first compares the names of the weights with the names in the declaration and stops if one is missing. `finish_gradients` contains no list of names. If the module works on a part of the heads and a weight is held whole, its gradient is partial, so the sum follows from the declaration. The common part inserts a second sum. Each rank computes only the output of its own heads, which is a partial result, and an all-reduce adds these outputs to that of the whole layer. This follows from `works_on`, in a function not shown here. The length of the gradient and the joining of a checkpoint are derived from `split`.

Two places change: the computation and the declaration beside it. If the new weight is not declared, the program stops before the first step, in every layout and also on one GPU.

This improvement has two causes, and only one of them is the place of the layout. The attention is written once because it does not contain the layout. The two lists are no longer silent because the declaration has to name *every* weight, whereas the lists named only the exceptions. The second cause does not need the first. In a variant of the first codebase, we replaced the two lists and the table for joining by one table with an entry for every weight. Three places then changed instead of five, a missing entry stopped the program, and with names compared at loading none of the three was silent.

The second codebase can fail silently too. When we declared the gain as divided by heads, the program ran without a message and computed wrong losses. When we declared the gains but forgot to use them in the attention, it also ran, and the gains never changed. The first codebase fails in the same way if it creates the gains and does not use them. Their gradient was zero in every step, which a check would find. In the first step alone, a zero can also come from weights that start at zero. The common part can itself contain a fault, which then affects every module. A comparison with a run on one GPU is therefore still needed (see Lecture 1.5 §3). With the right declaration, the two agreed in our test to the last few bits.

**To remember.** State each property once, for every weight, and let the program check that no entry is missing. Against silent faults, this matters more than where the statement stands. It does not show that an entry is right.

### A quarter of changes

The benefit of the second form depends on how often the model changes and in how many layouts it runs. Counting places gives an estimate.

For the coming quarter the team plans six changes like this one, and a third layout that divides long documents along the sequence. It keeps three kinds of attention, and the new layout comes after the six changes.

- **Written into the model.** Each change touches two versions of the attention and three rules, so five places. Six changes touch 6 × 5 = 30. The new layout needs a new version of each of the three kinds of attention and an addition to each of the three rules, 6 more. The sum is 36.
- **Declared beside it.** Each change touches two places, so six changes touch 12. The new layout needs one addition to the common part and one entry in each of the three declarations, 4 more. The sum is 16.

With one complete table in place of the three rules, the first form needs 6 × 3 + 4 = 22 places. Most of the saving here comes from the table, and the rest from writing the attention once.

The silent places matter more than the sum. Suppose that names are compared at loading. The two lists then remain silent in each change, which makes 12 places. If each is forgotten with a probability of 2%, an assumed value, and independently of the others, the chance of at least one silent fault in the quarter is about 22%. If the two lists of a change are always forgotten together, six cases remain, and the chance is about 11%. With a complete table or a declaration, a forgotten entry stops the program.

> **Calculation.** The chance of a forgotten list: 6 changes × 2 silent lists = 12; None forgotten: 0.98 to the power of 12 = 0.785; At least one: 1 − 0.785 = 0.215, or about 22%

With a single layout on one GPU, a change needs one place, and a declaration would be an additional one. The common part, about 30 lines in our small program, has to be written, understood, and tested before it saves anything.

**To remember.** If the layout is written into the model, the places for each change grow with the number of layouts. If it is declared, they stay constant.

### The same change in published frameworks

Three open frameworks document how the normalisation of values that are divided by heads meets tensor parallelism.

- **Megatron-LM** (NVIDIA). A report of September 2026 describes the weight of a normalisation in a Gated DeltaNet [Megatron-LM issue 7452, Summary], a form of linear attention (see Lecture 3.2). It is “one vector applied to all heads, while heads are split” [Megatron-LM issue 7452, 11. GDN shared output-normalization weight misses the TP gradient sum]. The code summed such gradients only under sequence parallelism or if the parameter name contains `q_layernorm` or `k_layernorm` [Megatron-LM issue 7452, 11. GDN shared output-normalization weight misses the TP gradient sum]. This weight is called `out_norm`. In the report’s own small test the two copies differed by 0.0039 after 20 steps [Megatron-LM issue 7452, 11. GDN shared output-normalization weight misses the TP gradient sum]. The main fix was merged on 7 November 2026, and one for a second path a week later [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)].
- **OLMo-core** (Ai2). Version 2.2.0 of August 2025 added a normalisation of queries and keys for each head [OLMo-core, release notes, Added 🎉], and its list of repairs includes the division of the attention block when tensor parallelism and this normalisation are both applied [OLMo-core, release notes, Fixed ✅]. The notes do not say whether the fault was silent.
- **torchtitan** (PyTorch). In the version of December 2026, a function returns the declaration for this normalisation. It describes a norm over activations that are divided by heads [torchtitan, decoder_sharding.py, LICENSE file in the root directory of this source tree] and states that the weight is replicated [torchtitan, decoder_sharding.py, LICENSE file in the root directory of this source tree]. In an earlier design a tensor could carry only a part of its layout, and the developers call this ambiguity the source of correctness bugs [Config-Based Sharding and Full DTensor Adoption in TorchTita, Config-Based Sharding and Full DTensor Adoption in TorchTitan].

The first case has the mechanism of our example: a rule that selects weights by their names, and a weight whose name does not fit. The three cases do not show how often such faults occur in each project.

**To remember.** Look for rules that select weights by their names. Each new weight has to be known to all of them.

## 2. Published codebases

**In short.** Open frameworks state the parallel layout in different places: inside the layers, beside them, in the options of the training step, or in annotations that a compiler reads. A declaration can be used only to check the communication or also to insert it, and projects have decided differently on this. Operations that cross the borders between modules need exceptions in several projects. No source measures which division makes long-term maintenance cheaper.

The two codebases of §1 are constructed extremes. Published frameworks lie between them, and several are moving. The comparison below asks each of them the same three questions. Its answers come from the projects’ own texts, and the order is alphabetical. The table is a reference. Read its second column first.

### Seven codebases compared

| Codebase, text read                                                   | Where the layout is stated                                                                                                                                                          | What a user exchanges                                                                                                                             | What the project reports about it                                                                                                                                                                                                                                              |
|:----------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DeepSpeed (Microsoft), tutorials of December 2026                     | for tensor parallelism: in a configuration, a plan that comes with the model, or derived from the structure of the modules [DeepSpeed, AutoTP tutorial, HuggingFace tpplan Support] | the whole model, which an engine wraps [DeepSpeed, getting started, Writing DeepSpeed Models]                                                     | the training loop does not change [DeepSpeed, AutoTP tutorial, Basic Usage]. A later model with another degree in the same program is refused with an error [DeepSpeed, AutoTP tutorial, Limitations], and so is one without this parallelism, unless it brings its own groups |
| MaxText (Google), architecture page and design texts of December 2026 | in annotations of the arrays [MaxText documentation, architecture, Parallelism via JAX distributed arrays], from which a compiler derives the communication                         | shared modules, and in a new structure called m3 one directory for each family of models [MaxText, m3 README, m3 — Modern MaxText Models]         | much sharing between models is a primary driver of the complexity [MaxText, m3 design document, Background]. m3 is not yet the production path [MaxText, m3 README, m3 — Modern MaxText Models]                                                                                |
| Megatron-Core (NVIDIA), guides and code of December 2026              | in the layers, which take their groups from the caller [Megatron-Core, contributing guide, Process groups in megatron/core] in new code                                             | modules, through a specification that names the class [Megatron-Core, spec_utils.py, Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved] | the older global groups can lead to incorrect results or a hang [Megatron-LM, Deprecating parallel_state, Why it matters] when two models have different layouts                                                                                                               |
| NeMo AutoModel (NVIDIA), README of December 2026                      | in the choice of the mesh [NeMo AutoModel README, Why PyTorch Distributed and SPMD]                                                                                                 | the model, taken from the Hugging Face library [NeMo AutoModel README, VLM Parameter-Efficient Fine-Tuning (PEFT)]                                | the same script runs on one GPU or on more than 1,000. A planned upgrade of the library includes work to restore the parity of affected models [NeMo AutoModel README, Feature Roadmap]                                                                                        |
| OLMo-core (Ai2), release notes up to October 2026                     | in options of the training step, moved there from the configuration of the model [OLMo-core, release notes, Changed ⚠️] in version 2.0.0 of March 2025                              | most options of a script, on the command line [allenai/OLMo-core, Official training scripts]                                                      | version 2.2.0 repaired combinations of context parallelism with other kinds, and added a test [OLMo-core, release notes, Fixed ✅]                                                                                                                                             |
| torchtitan (PyTorch), guides of December 2026                         | in the configuration of each module [torchtitan, model guide, Adding the model]                                                                                                     | models, components, and configurations of the trainer [torchtitan, experiments guide, Contributing Guidelines]                                    | the earlier plan, applied to the finished model, was imperative and scattered [Config-Based Sharding and Full DTensor Adoption in TorchTita, Why config-based sharding?]                                                                                                       |
| vLLM, design page of December 2026 (a server)                         | in the layers, which create only their own part of the weights [vLLM documentation, architecture, Code]                                                                             | the model class, with the same constructor for all models [vLLM documentation, architecture, Class Hierarchy]                                     | one object holds all settings, so a new option changes no constructor [vLLM documentation, architecture, Class Hierarchy], but tests of single components are hard to write [vLLM documentation, architecture, Code], for which a default object with empty fields is offered  |

Sources: DeepSpeed (DeepSpeed, AutoTP tutorial) (DeepSpeed, getting started), MaxText (MaxText documentation, architecture) (MaxText, m3 README) (MaxText, m3 design document), Megatron-Core (Megatron-Core, contributing guide) (Megatron-LM, Deprecating parallel_state), NeMo AutoModel (NeMo AutoModel README), OLMo-core (OLMo-core, release notes) (allenai/OLMo-core), torchtitan (torchtitan, model guide) (Config-Based Sharding and Full DTensor Adoption in TorchTita), and vLLM (vLLM documentation, architecture).

Two observations follow from the table. First, “inside” and “beside” are matters of degree. Megatron-Core writes the layout into its layers, but a model is assembled from them, so a new attention does not repeat the communication of its matrices. Second, a statement about a framework needs a date. The torchtitan paper of 2024 describes helpers that apply the parallelism to a model that does not know about it [Liang et al. 2024, Section 2 Elasticity through composability], and since then the project has moved the layout into the configuration of each module.

**To remember.** Ask of a framework where it states the layout, what can be exchanged without editing it, and which version the answer describes.

### Checking or inserting the communication

A declared layout can be used in two ways. A program can compare it with the communication that the author has written, or it can insert the communication by itself. Lecture 1.3 §5 explains both, and their cost at run time.

MaxText lets the compiler insert the communication. Two other teams decided against implicit insertion. torchtitan’s developers found it “often a source of surprising sharding decisions and performance regressions” [SPMD types in TorchTitan, DTensor pains in FWD/BWD], so in their new library authors write the collective, and a type checker verifies the layouts before and after it [SPMD types in TorchTitan, spmdtypes: erasure mode, explicit-only, coupled FWD-BWD, local+global SPMD]. In the framework of Microsoft’s MAI models, annotations are purely descriptive, so that no synchronisation is created by accident [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.8.1 SystemOverview].

The small program of §1 lies in between. It inserts two sums, that of the outputs and that of the partial gradients, by rules of a few lines. In our view this is a useful middle: insert what follows from a simple rule, and let the author write the rest.

**To remember.** Insertion saves code but hides communication. If speed matters, the inserted communication has to be made visible, for example in a printed list for each layer.

### What does not fit between modules

Modules are useful because each can be exchanged alone. The fastest kernels often ignore this border. Megatron-Core contains one fused operation of reduce-scatter, addition, layer norm, and all-gather [Megatron-Core, transformer_block.py, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved]. It is called from the last matrix of one block, for example the attention, but needs the weights of the normalisation before the next matrix [Megatron-Core, transformer_block.py, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved], so the surrounding code has to pass them from module to module.

A proposal for vLLM of May 2026 goes further. Its author writes that the project had been “overly reluctant to modify model code directly” [vLLM issue 42770, model proposal, Motivation] and had accumulated abstractions that made the code opaque. Fused operations should be written directly in the model [vLLM issue 42770, model proposal, 1-1. Compiler fusion → manual fusion]. The discussion contains objections and was closed for inactivity (box in §3).

torchtitan keeps the simple form and allows registered replacements of larger parts [torchtitan, override guide, Motivation], which take effect only if the run asks for them [torchtitan, override guide, Core principles]. An exception is then visible in the record of the run (see Lecture 9.1 §2).

**To remember.** Keep a general form for the common case and a named place for exceptions. An exception should be visible in the configuration, tested against the general form, and removable.

### Evidence on the effort of a change

We found one controlled comparison of the effort, and it measures coding agents. The authors of PithTrain, a compact framework, gave the same tasks to agents in three frameworks. In one of four tasks that add a feature, the attention of the Differential Transformer, Claude Code needed a median of 125 turns in Megatron-LM, 58 in torchtitan, and 47 in PithTrain [Lai et al. 2026a, Table 7]. A turn is one step of the agent, such as reading a file or running a test.

The result has narrow limits. The authors built one of the three frameworks and the benchmark, and each task was attempted three times. In this task, the range of PithTrain, 35 to 83 turns, overlaps with those of both others [Lai et al. 2026a, Table 20], and in minutes torchtitan took slightly longer than Megatron-LM. With Codex, the medians were 163, 119, and 112 turns [Lai et al. 2026a, Table 15], so the order was the same and the differences were smaller. The gap varies with the task: Claude Code needed 134, 91, and 57 turns for Mixture of Block Attention [Lai et al. 2026a, Table 20], but 145, 87, and 90 for the expert layer MoE++, fewest in torchtitan [Lai et al. 2026a, Table 20]. The study also leaves out changes that several models share, for which the indirection of larger frameworks may save effort [Lai et al. 2026a, Section 4 ATE-Bench: A Benchmark for Agent-Task Efficiency]. It measures a first working version and not the upkeep that follows.

**To remember.** Judge a division of code by the places that a typical change touches. The commits of the last months show them.

One layer in two frameworks

The feed-forward layer shows how the two forms look in real code. In Megatron-Core, the layer is given a group and hands it on to the matrix it builds. Three dots mark a cut.

``` sourceCode
self.linear_fc1 = submodules.linear_fc1(
    *self._fc1_dims,
    ...
    gather_output=False,
    ...
    tp_group=tp_group,
```

*Megatron-LM, file `mlp.py`, commit `01032b7f`* (Megatron-Core, mlp.py). The class to build comes from a specification (`submodules`). `gather_output=False` says that the result stays divided over the group. The meaning of both arguments is known only to the class that receives them.

In torchtitan, the function that builds the configuration adds the declaration:

``` sourceCode
w13=ColumnParallelLinear.Config(
    in_features=dim,
    out_features=hidden_dim,
    ...
    sharding_config=stacked_colwise_sharding_config(
        input_layout=x_layout),
),
```

*torchtitan, file `config_utils.py`, December 2026* (torchtitan, config_utils.py). No group appears. The runtime finds the mesh from the axes named in the declaration [torchtitan, model guide, Adding the model]. The declaration is data, so another program can read and check it before the run.

In both frameworks the communication itself is contained in the parallel layers. The computation of the feed-forward layer names no group in either of them.

**To remember.** The visible difference is small: an argument whose meaning only the layer knows, or a description that any program can read.

Repairs that crossed the borders of modules

A study of bugs in training frameworks describes two repairs in Colossal-AI, a framework in which the layout is described outside the model by a special tensor type and by rules for dividing it. A fault that a user-defined rule for dividing a model had caused occupied five developers for about three and a half months and changed 14 files [Yu et al. 2025d, III-C RQ3: Challenges in Root Cause Identification and Bug Fixing]. Support for operations that change such a tensor in place took nearly five months and 37 files [Yu et al. 2025d, III-C RQ3: Challenges in Root Cause Identification and Bug Fixing].

Both were chosen by the authors as examples of difficult repairs, so they are not typical. They show the other side of §1: when the common part itself has to change, the change is large.

**To remember.** A declared layout concentrates the difficulty in the common part. That part needs the most experienced reviewers and the most tests.

## 3. The model in the trainer and in the server

**In short.** Many teams keep two definitions of the same model, one in the trainer and one in the server, and a converter between them. Every change is then made twice, and the copies can disagree without a message. One shared definition removes most of the second copy. It does not remove the parts in which the two uses really differ, and it also removes an independent check. Two copies are justified if their future changes are independent of each other.

§1 counted the places in the trainer only. A model that is used has to be served as well, and most serving engines contain their own definitions of the models they support.

### Reasons for two definitions

A trainer processes whole sequences and needs gradients. A server produces one token for each request in each step, stores the keys and values of earlier tokens (see Lecture 7.2), and combines unrelated requests into one batch. The same mathematics is therefore written in two forms. The authors of InferGen, a compiler that derives serving code from training code, examined 13 changes that added 10 models to vLLM. The changes to the code of the server, added and deleted lines together, comprised 700 to 2,900 lines, and more than 13,000 for two DeepSeek models [Sun et al. 2026c, Section 3.2 The Long-Standing Mismatch Between Training and Inference], of which three quarters lay outside the kernels. The authors selected the examples, and they propose a way to avoid this work.

The team lets colleagues use its model through a serving engine. With QK normalisation, the count of §1 grows. The trainer needs its two places, the computation and the declaration. If the server has its own definition, two more follow: the converter, which has to know the names and shapes of the new weights, and the server’s attention, which has to normalise the queries and keys as well.

If the converter does not know the new names, loading stops, provided that names are compared. If the server’s attention does not normalise, or uses another small constant in the division, both programs run and give different answers.

| Part                          | Two definitions | One shared definition                                                   |
|:------------------------------|:----------------|:------------------------------------------------------------------------|
| Computation in the trainer    | changes         | changes                                                                 |
| Declaration of the layout     | changes         | changes                                                                 |
| Converter of names and shapes | changes         | not needed between the two                                              |
| Computation in the server     | changes         | only the attention with its store of keys and values, if it is separate |
| Fast kernels of the server    | to be checked   | to be checked                                                           |
| **Places that must change**   | **4**           | **2, or 3 with a separate attention**                                   |

*Our count for one new weight in the attention.*

**To remember.** A second definition doubles the places of every change to the model. The dangerous difference is not a missing part but a slightly different one.

### One definition for both

Several projects now share the definition. All results below are the projects’ own.

- **torchtitan** has a library for reinforcement learning in which the trainer and vLLM run (mostly) the same model. The attention modules differ but use the same kernels [TitanRL README, TitanRL]. The layout is not shared: the server builds its own configuration of the model [torchtitan, model guide, Adding the model], which is possible because the layout stands beside the computation. The project states that the shared model can be slower than vLLM’s own in pure serving, and faster from end to end in some configurations of reinforcement learning [TitanRL README, TitanRL] (torchtitan, model guide).
- **vLLM** can load a model from the Hugging Face library without a port [Hugging Face 2026, vLLM backend post, Upgrade the vllm pip package] and replaces some of its operations [Hugging Face 2026, vLLM backend post, add --max-model-len 8192 if your node is memory constrained] by fast ones. The authors measured a throughput at least equal to that of vLLM’s own definitions on three Qwen3 models [Hugging Face 2026, vLLM backend post, Upgrade the vllm pip package], and limit the statement to compatible architectures [Hugging Face 2026, vLLM backend post, add --max-model-len 8192 if your node is memory constrained].
- **InferGen** derives the serving computation from the training code. It found such a derivation for 149 of 183 causal families of models [Sun et al. 2026c, Section 7.4 Implementation].

A shared definition does not guarantee equal numbers. The two programs can still use different kernels, number formats, or batches. Lecture 6.6 §3 explains these causes, and §6 there the cost of removing them.

**To remember.** With one definition, a new model is written once. Test nevertheless whether the trainer and the server compute the same numbers in the layouts that are really used.

### The value of an independent copy

A second definition has one advantage. It is a reference that was written separately. torchtitan’s guide asks authors of a new model to load the same checkpoint into their model and into that of the Hugging Face library, and to compare the outputs [torchtitan, model guide, Adding the model]. At AI21, the makers of the Jamba models, a rare fault was located in vLLM partly because the same checkpoints worked in the Hugging Face library [AI21, vLLM Mamba debugging post, The problem: gibberish in the haystack].

If the trainer and the server import one definition, an error in it is the same on both sides. The two agree, and both are wrong. The shared definition should therefore be compared with a third one, which only has to be correct and may be slow (see Lecture 1.5 §3).

Whether to share or to copy can then be decided by one question: do the two copies have to change together? The trainer’s and the server’s copy of one model do. The attention of two different models usually do not, so each can have a file of its own. This rule is our summary of the arguments in this section and in the box.

**To remember.** Share what has to change together, and copy what changes for different reasons. Keep one independent and simple reference for tests.

Sharing between models and between kinds of hardware

The word “sharing” is also used for two other questions, and there several projects move towards more copies.

*Between models.* The design rules of MaxText’s new structure say that some duplication is cheaper than a shared layer with 60 parameters [MaxText, m3 README, Architecture rules]. torchtitan prefers separate modules for each model, and shares only the most common and complicated ones [torchtitan, model guide, Adding the model].

*Between kinds of hardware.* The vLLM proposal of §2 also wants to separate the model code by hardware vendor [vLLM issue 42770, model proposal, 2. Hardware separation and model isolation], because a change for one kind can easily break another [vLLM issue 42770, model proposal, 2. Hardware separation and model isolation]. A contributor replied that agents lower the cost of writing code and not of maintaining it, and that copies will accumulate faults independently [vLLM issue 42770, model proposal, Comment (ProExpertProg, 2026-05-15)]. The discussion was closed by a program for inactivity [vLLM issue 42770, model proposal, Comment (github-actions\[bot\], 2026-12-10)] in December 2026, and we did not check how much of the proposal was carried out.

**To remember.** The mathematics of a model is common to all hardware, but its optimisation is not. The border between sharing and copying therefore lies between the two.

## 4. Configurations

**In short.** At scale, the configuration selects the model, the parallel layout, and many optimisations. A misspelt option that is ignored turns an experiment into a comparison of a run with itself. The number of combinations is far too large to test, so the program has to refuse what it does not understand and what nobody has checked. A restart needs the same care, because a changed default can turn the second half of a run into another experiment.

Many faults depend on the settings with which a run is started. Lecture 9.1 §2 explains what a run has to record about them. Here the question is how the code should read them.

### An option that nobody reads

The team starts the comparison: one run without QK normalisation and one with it. On the command line of the second, somebody types `qk_nrom=True`. The first version of the program reads its options like this:

``` sourceCode
defaults = {"layers": 16, "qk_norm": False, "clip": 1.0}

def read(args):
    return {k: args.get(k, d) for k, d in defaults.items()}
```

For each known option, the function takes the given value or else the default. It never looks at names that it does not know. `qk_norm` stays `False`, both runs train the same model, and the scores differ only by the noise between runs. The team concludes that the change has no effect, after two runs of 96 GPU-hours that contain no experiment.

> **Calculation.** Compute of the two runs: 2 × 96 = 192 GPU-hours

A second version declares the options as typed fields:

``` sourceCode
@dataclass(frozen=True)
class ModelConfig:
    layers: int = 16
    qk_norm: bool = False
    clip: float = 1.0
```

Python now builds the constructor from the three fields, and `ModelConfig(qk_nrom=True)` stops at once with “unexpected keyword argument ‘qk_nrom’”. `frozen=True` prevents later changes, so that no part of the program can alter an option after it was recorded.

Published frameworks take different positions. The parser of Megatron-LM ignores unknown names if the calling program asks for this [Megatron-LM, arguments.py, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved] and refuses them otherwise. The configurations of MaxText’s new structure reject unknown fields [MaxText, m3 README, Configuration].

A name can also be known and still have no effect. If a model for torchtitan was configured without expert parallelism and is then run with it, the validation fails instead of silently ignoring the setting [torchtitan, validation.py, LICENSE file in the root directory of this source tree]. Without such a check the numbers can be right while memory and time are wasted, so the loss does not reveal it.

**To remember.** Refuse every option that is unknown or has no effect. A result of “no difference” should first be checked for whether the change was active.

### More combinations than tests

The layouts can be counted. With tensor, context, pipeline, and data parallelism, the four degrees multiply to the number of ranks (see Lecture 4.5 §1). If all are powers of two, $2^k$ ranks allow

$$
n(k)=\binom{k+3}{3}
$$

layouts, because $k$ factors of two are distributed over four degrees.

The 64 GPUs of the team are $2^6$, so $k=6$ and there are 84 layouts. Ten optimisations that can each be on or off multiply this number by 1,024, which gives about 86,000 configurations. If one test took two minutes, all of them would take four months.

> **Calculation.** Configurations of 64 GPUs: Layouts: (9 × 8 × 7) ÷ (3 × 2 × 1) = 84; Ten options: 2 to the power of 10 = 1,024; 84 × 1,024 = 86,016; At 2 minutes each: 172,032 minutes = 119 days

At 4,096 ranks there are 455 layouts. The number of layouts thus grows slowly with the size of the job, whereas each further option doubles the total (Figure 2). Many of the combinations make no sense, for example a layer divided over 4,096 ranks. The count still shows that most settings of a large framework have never been run together.

**Figure 2.** Number of configurations for jobs of up to 16,384 ranks, on a logarithmic scale. The lower curve counts the layouts, and the upper one multiplies them by the settings of the options. Ten options raise the number a thousandfold, more than any growth of the job shown here. *Try:* reduce the number of options to three. *Simplified:* all degrees are powers of two, models with experts are left out, and the options are independent of each other.

Three measures follow from this. A framework should state which combinations it supports, and refuse or warn about the others. torchtitan, for example, does not ship recipes for every combination, because their number is exponential [torchtitan, configuration guide, What belongs in torchtitanrecipes]. Tests should cover pairs of options, for which few runs suffice (see the box). And every large run should be preceded by a short one with exactly its own configuration (see Lecture 1.5 §4).

**To remember.** Options multiply and cannot all be tested together. Each new option should therefore replace an old one, or state with which others it was tested.

### Defaults, and the restart of a run

A default is a decision that is made in the code and not in the configuration. It is convenient, but its value can change with a new version, or be derived from something else. Megatron-LM, for example, computes the global batch size from the size of the micro-batch if none is given [Megatron-LM, arguments.py, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved]. A run repeated on twice as many ranks for data parallelism then has twice the batch, unless the size was written down.

In Lecture 9.1, run M stopped at step 5,800 and was restarted from step 5,500 with newer code. By chance, the new code changed only the logging. Suppose that a colleague had also lowered the default limit for clipping the gradients from 1.0 to 0.5. The configuration of run M does not mention the limit. The first launch would have used one value and the second another, and the comparison with run B would contain a second difference that no file of the experiment shows.

The team prevents this with a check. Each checkpoint contains the resolved configuration, in which all defaults are filled in. A restart compares it with the new one:

``` sourceCode
def check_restart(saved, now, may_differ=()):
    missing = object()
    changed = [k for k in saved.keys() | now.keys()
               if k not in may_differ
               and saved.get(k, missing) != now.get(k, missing)]
    if changed:
        raise SystemExit(f"restart changes {changed}")
```

`saved` and `now` are the two configurations. `missing` stands for an option that one side does not contain. The list collects each option that differs in value or exists on one side only, except for those named in `may_differ`. If the list is not empty, the program stops. A deliberate change, for example of the number of servers, has to be named by the person who makes it.

The check compares settings and not code. A change in the computation itself remains invisible to it. A restart should therefore use the commit of the first launch by default, and a newer one only by a recorded decision.

**To remember.** Restart a run with the same commit and the same resolved configuration. Let the program name every difference, and require a decision for each.

### Where to check

Checks differ in what they need to know. A limit on one value belongs to the type of this value. In Colossal-AI, for example, the size of a communication buffer was 12T by default, which slowed the program considerably, and was later set to 12 MB [Yu et al. 2025d, III-D RQ4: Common Fixing Strategy]. The value had the right type but an impossible size. A condition between two values needs the whole configuration, for instance that the number of ranks is divisible by the product of all degrees except that of data parallelism [Megatron-LM, arguments.py, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved]. A condition between a setting and the model needs both, as in the example of expert parallelism.

Most of these checks need no accelerator and can run on one CPU before the job is submitted. A check that fails ten minutes after the start costs about 11 GPU-hours on the team’s 64 GPUs, and 683 on 4,096. Checks cannot find everything. In a study of 133 bugs of training frameworks, 124 appeared only with a valid configuration [CaMFuzz paper, Section 3.2 Triggering Conditions of DTBs]. These are faults of the framework, and tests have to find them.

> **Calculation.** Ten minutes of a whole job: 64 GPUs × 1/6 hour = 10.7 GPU-hours; 4,096 GPUs × 1/6 hour = 683 GPU-hours

**To remember.** Check the complete configuration on one CPU before the job waits for its accelerators, and write the reason for each rule into its message.

Six systems of configuration

| Codebase                         | A run is described by                                                                                                             | One value is changed by                                                                          | Unknown names                                                                                                                                                                                                                                          |
|:---------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DeepSpeed                        | a file or a dictionary                                                                                                            | editing it                                                                                       | refused in sections that use the common base class, removed names are refused [DeepSpeed, config.py, default to adamw logic for adam/adamw optimizers unless user explicitly opts out], others at the top level are not read (our reading of the code) |
| MaxText, present structure       | one base file [MaxText documentation, architecture, base.yml: the central configuration hub], a file for the model, and overrides | an override on the command line                                                                  | not stated on the page read                                                                                                                                                                                                                            |
| Megatron-LM                      | command-line arguments                                                                                                            | another argument                                                                                 | refused, or ignored on request [Megatron-LM, arguments.py, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved]                                                                                                                    |
| NeMo Run, guide of version 25.04 | Python objects                                                                                                                    | an override on the command line                                                                  | typing errors are caught [NVIDIA 2025, NeMo Run CLI guide, Example 2: Error Correction]                                                                                                                                                                |
| OLMo-core                        | a Python script                                                                                                                   | an override on the command line, for most options [allenai/OLMo-core, Official training scripts] | not stated in the texts read                                                                                                                                                                                                                           |
| torchtitan                       | a Python function [torchtitan, configuration guide, Configuration]                                                                | writing another function [torchtitan README, Quick start]                                        | refused, because the classes admit only declared fields (our reading of the code)                                                                                                                                                                      |

Sources: (DeepSpeed, config.py) (DeepSpeed, config_utils.py) (MaxText documentation, architecture) (Megatron-LM, arguments.py) (NVIDIA 2025, NeMo Run CLI guide) (allenai/OLMo-core) (torchtitan, configuration guide) (torchtitan README).

The systems differ most in the command line. MaxText lets any parameter be overridden there and suggests keeping the overrides in a script [MaxText documentation, architecture, base.yml: the central configuration hub]. torchtitan deliberately offers no general option of this kind, so that a run can be reproduced from the name of its function [torchtitan, configuration guide, torchtitanrecipes/myruns.py]. The first makes quick experiments easy, the second makes their record short.

**To remember.** Whichever system is used, store the resolved configuration that the program printed, and not the command that was typed.

Few runs that cover all pairs of options

Many faults need only two settings that meet. To find them, each pair of options has to occur once in each of its four combinations: both off, only the first on, only the second on, and both on. For ten options that can all be combined, six runs are enough.

In the first run, all options are off. In the other five, each option is on in exactly three, and no two options have the same three runs. Three of five runs can be chosen in ten ways, one for each option. Two different choices of three from five always share at least one run, which gives “both on”. Each also contains a run that the other lacks, which gives the two mixed cases. The first run gives “both off”.

> **Calculation.** Choices of three runs out of five: (5 × 4 × 3) ÷ (3 × 2 × 1) = 10

The six runs do not cover faults that need three settings, or a certain layout or model. In the study of 133 bugs, 45% also required particular structures in the model [CaMFuzz paper, Section 3.2 Triggering Conditions of DTBs].

**To remember.** Six runs can test all pairs of ten options. Use them in the layout and with the model of the planned run.

## 5. Interfaces that are hard to misuse

**In short.** A function that communicates needs a group. If the group may be left out, the function takes a default, which is right until a second model with its own groups enters the program. Then samples are mixed, the shapes fit, and training continues. A required argument makes the omission fail at once, and data that carry their group leave nothing to forget. A test has to use a module whose groups differ from the default ones.

The first four sections were about facts that are stated in too many places. This one is about a fact that is not stated at all, and the program fills the gap.

### One call that runs without a message

The team extends its model to images. A second, smaller network, the encoder, turns an image into vectors for the language model. Four ranks run both networks. The language model divides its sequences over the groups {0, 1} and {2, 3}. The encoder was built with groups of its own, {0, 2} for a sample A and {1, 3} for a sample B, because its load is divided differently.

Each rank holds half of its sample. With whole numbers in place of vectors, A is (0, 1, 2, 3), with (0, 1) on rank 0 and (2, 3) on rank 2. B is (10, 11, 12, 13), with (10, 11) on rank 1 and (12, 13) on rank 3. Before its attention, the encoder gathers the halves:

``` sourceCode
def gather(x, group=None):
    group = group or DEFAULT
    return group.all_gather(x)

full = gather(half)
```

`group=None` makes the argument optional. If it is missing, the second line takes a default stored for the whole program, the group of the language model. The third line collects the pieces of all ranks of the group. The call in the last line, written for the encoder, does not name a group.

Rank 0 therefore gathers with rank 1 and receives (0, 1, 10, 11), the first half of A followed by the first half of B. It expected four numbers and has four numbers. No error is raised, and the attention mixes two samples. All four ranks are wrong.

In a program whose only model divides its sequences over the default group, the same call is right. The fault was in the code from the beginning and became active when a second layout entered the program. This also explains why tests miss it. A test with a single model passes, however many ranks it uses.

If the encoder existed only on ranks 0 and 2, the same omission would have another effect. Rank 0 would wait for rank 1, and rank 2 for rank 3, which never make the call. In our test, ranks 0 and 2 waited until a time limit ended the program. Lecture 1.5 §6 describes how the cause of a hang is found.

**To remember.** Equal sizes of groups keep the shapes right and nothing else. Test a module that communicates with groups that differ from the default ones.

### The interface that makes the call fail

The second version changes one line and adds a check:

``` sourceCode
def gather(x, *, group):
    if group is None:
        raise ValueError("gather needs the group that owns x")
    return group.all_gather(x)
```

The star means that every argument after it must be given by name, and `group` no longer has a default. The call `gather(half)` now stops with “missing 1 required keyword-only argument: ‘group’”. It stops in every layout, also in a test with one model on one rank, so the fault is found on the day it is written. The check in the second line is needed because a caller can pass on a `None` that it received itself.

One fault remains. A caller can name a group that exists but is the wrong one, and in our test this gave the same mixed samples without a message. A third version removes this choice as well.

``` sourceCode
class Part:
    def __init__(self, values, group):
        self.values, self.group = values, group

def gather(part):
    return part.group.all_gather(part.values)
```

A `Part` keeps the values together with the group over which they are divided. The function that divides a sequence creates it, and `gather` reads the group from it. The caller has no group to name and none to forget.

This is the idea of the declaration in §1, applied to an activation. PyTorch’s DTensor carries such information with every tensor, and its cost at run time is one reason why some projects check the layouts only during development (see Lecture 1.3 §5). A group that is wrong when the `Part` is created remains wrong. Figure 3 compares the three versions.

**Figure 3.** Four ranks gather the halves of two samples in an encoder that has its own groups. The table shows what each rank should hold and what it holds. With a default for a missing group, all four ranks hold mixed samples and every shape is right. *Try:* give the encoder the same groups as the language model, and the fault disappears from the result although the code is the same. Then choose the other two interfaces. *Simplified:* one number stands for one vector, every group has two ranks, and all ranks make the call.

**To remember.** A default is safe as long as only one value can be meant. For a group this ends when a second layout enters the program.

### Real cases

The example follows a published report. Megatron-Core keeps the groups of a single, global grid [Megatron-LM, Deprecating parallel_state, Deprecating parallelstate] in one module and is moving away from it. Its guide explains that an encoder and a language model may each require their own groups, although they run on the same rank [Megatron-LM, Deprecating parallel_state, Why it matters], and that the caller should supply them [Megatron-LM, Deprecating parallel_state, Why it matters]. For new features it asks for no default that falls back to the global groups [Megatron-LM, Deprecating parallel_state, What this means for your change].

In September 2026, while this migration was in progress, a developer published thirteen findings about Megatron-LM, collected with an AI system. The report adds that not every one was verified by hand [Megatron-LM issue 7452, Description (ezyang, 2026-09-17)], and that most are expected to be real [Megatron-LM issue 7452, Description (ezyang, 2026-09-17)]. Four of them, numbers 4 to 7, have the form of our example: a module was given its own groups, and an operation inside it used the global ones. For cross-attention, the report shows exactly the mixed values of Figure 3 [Megatron-LM issue 7452, 6. Cross-attention Q/KV projections omit the explicit TP group]. In one path of finding 4, the global group was even passed explicitly [Megatron-LM issue 7452, 4. MTP full recomputation uses the global TP group], so a required argument would not have helped. About all its findings the report says that none raises an error and that the shapes stay valid [Megatron-LM issue 7452, AI report].

The assumption of one layout for each program is common. DeepSpeed’s automatic tensor parallelism also has groups that belong to the whole process [DeepSpeed, AutoTP tutorial, Limitations], but it refuses a second degree with an error. A later model without this parallelism is refused too, unless the caller supplies its groups [DeepSpeed, AutoTP tutorial, Limitations].

**To remember.** A global default hides an assumption: one model and one layout for each program. Before adding a second model, search for every use of the default.

### Rules and their limits

The cases lead to a small number of rules. The last two columns are our analysis, and no source reports how many faults a rule has prevented.

| Rule                           | Published example                                                                                                                                                      | What it finds                            | What it leaves                    |
|:-------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------|:----------------------------------|
| Require what cannot be guessed | Megatron-Core: no default group in new features                                                                                                                        | an omitted group, at the call            | a wrong group that is passed      |
| Refuse instead of substituting | DeepSpeed: initialisation fails if a divided output layer was requested and is not possible [DeepSpeed, AutoTP tutorial, Vocabulary-parallel LM Loss]                  | a request that cannot be fulfilled       | cases that nobody thought of      |
| Require a complete declaration | torchtitan: each layout of a tensor must name every active axis that applies to it [torchtitan, validation.py, LICENSE file in the root directory of this source tree] | a layer forgotten when an axis was added | a complete but wrong declaration  |
| Accept only supported options  | torchtitan: optimisers receive no unrestricted set of arguments [torchtitan, configuration guide, Configuring optimizers]                                              | misspelt and untested options            | costs an edit for each new option |
| Remove old behaviour by a date | JAX: the old form of a function was available until 15 January 2026 [JAX, pmap migration guide, Help! Fix me now!]                                                     | callers that would never change          | breaks code that nobody maintains |

Sources: (Megatron-LM, Deprecating parallel_state) (DeepSpeed, AutoTP tutorial) (torchtitan, validation.py) (torchtitan, configuration guide) (JAX, pmap migration guide).

Strictness also has a price. Each required argument changes all callers, and a check that is too narrow refuses valid experiments. We would accept this price where the mistake is silent and the run is expensive, and be generous elsewhere.

**To remember.** Prefer interfaces in the order: nothing to forget, an omission that fails at once, a check at the start, a warning, a rule in the documentation.

How frequent is misuse among reported faults?

Three studies classified public reports. Lecture 1.5 §1 compares their methods.

- In 300 reports with fixes from DeepSpeed, Megatron-LM, and Hugging Face Transformers, 19.67% were misuse of an interface and 18.33% errors of configuration [Gao et al. 2025 (LLM training systems, abstract), An Empirical Study of Issues in Large Language Model Training Systems]. We could read only the abstract.
- In 308 faults of DeepSpeed, Colossal-AI, and Megatron-LM, misuse and configuration errors were among the four most frequent causes [Yu et al. 2025d, III-B RQ2: Root Cause Analysis].
- In 849 reports from users of DeepSpeed, Megatron-LM, and Colossal-AI, wrong settings of systems and tools were the largest class in training and evaluation, with 25.5% of that stage [Ma et al. 2025c, 3.2. Root Causes (RQ2), ‘3.2.4. Issues in Training & Evaluation’].

The shares cannot be compared directly, since the classes and the samples differ. All three contain only faults that somebody noticed and reported, so silent ones are probably underrepresented.

**To remember.** Misuse and configuration are large classes of reported faults, about a fifth each in the one study with shares of its whole sample.

## 6. Review and owners of code

**In short.** Interfaces and checks do not find every fault, so a second person has to read a change. Large projects assign owners to parts of the code and require their approval. In the public history of one report, fixes had been proposed for all thirteen findings after twelve weeks, and merged for five. Some covered only a part of a finding. As agents write more code, we expect the time of reviewers who know a part to become the scarce resource.

A change to the common part of §1 affects every model that uses it. The person who proposes it knows one of these models. A *code owner* is a person or team who is responsible for a part of the code and knows its other users.

### Owners and approvals

Many projects list their owners in a file, usually named `CODEOWNERS`, which assigns people or teams to paths. The same file has different force in different projects. In torchtitan, an owner of every changed file has to approve. DeepSpeed’s file serves to notify the people listed, and their approval is not necessarily required (torchtitan, CODEOWNERS) (DeepSpeed, CODEOWNERS).

Owners also protect a codebase in which old and new forms exist side by side. An author who copies the neighbouring file may copy the form that is being removed. torchtitan keeps a page about current directions, which has to be updated in the same change that starts, finishes, or reverses a migration [torchtitan, direction page, Direction: Where the Codebase Is Going]. Megatron-Core asks its reviewers to flag new uses of the global groups in the core library [Megatron-LM, Deprecating parallel_state, The caller supplies the owning model's tensor-parallel group], with a few exceptions such as tests.

New ideas need a place in which they cannot disturb the runs of others. In torchtitan, experiments may use the core but the core may not depend on them [torchtitan, experiments guide, Contributing Guidelines]. Each experiment needs an owner [torchtitan, experiments guide, Contributing Guidelines], and it can be removed if it is no longer maintained [torchtitan, experiments guide, Contributing Guidelines].

In the team of six, a file of rules would be exaggerated. It agrees on one: whoever changes the common part, the reading of configurations, or the format of checkpoints asks the one colleague who knows that part. A change to a single model needs no such approval.

**To remember.** Require an owner’s approval where a change affects others who cannot see it. Elsewhere, a fast ordinary review serves the project better.

### Twelve weeks of one report

The report of thirteen findings in §5 also shows how review works under load. It was published on 17 September 2026. A comment of 11 December describes the state of the main branch one day earlier [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)], 84 days after publication. Fixes had been merged for findings 8, 10, 11, and 13, and for a part of finding 3. For the other eight, fixes had been proposed and none was merged [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)]. Among them were the four calls with a wrong group (Megatron-LM issue 7452).

For several findings, writing the code was not what delayed the repair. A fix for one part of finding 4 and one for finding 5 had two approvals and could be merged [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)]. For three findings two competing fixes existed, of which only one should be merged [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)]. One of the three merged fixes for finding 3 is switched off by default [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)], so in the case that it repairs, an existing user keeps the old behaviour.

Other proposed fixes conflicted with the main branch [Megatron-LM issue 7452, Comment (Connor-XY, 2026-12-11)]. The numbers do not measure the care of this project. The report arrived as one long text that was mostly generated by an AI system [Megatron-LM issue 7452, Description (ezyang, 2026-09-17)], and some of its configurations may not matter to the project [Megatron-LM issue 7452, Description (ezyang, 2026-09-17)], whereas others are in use [Megatron-LM issue 7452, Description (ezyang, 2026-09-17)]. We know of it because the project works in public. Comparable records of other frameworks were not examined.

**To remember.** A fault that is known, or even repaired in a proposal, may still be present in the version you run. Look up the state of the version, not of the discussion.

### Automated authors and reviewers

Reports, fixes, and reviews can now be produced by agents, and projects have begun to write rules for this. vLLM accepts code written with AI tools if the person who submits it has reviewed every changed line and tested the result [vLLM, governance process, AI Assisted Contributions].

Two related projects answer differently whether an automated approval is enough. torchtitan’s file of owners gives every path a human owner, because otherwise the approval of a review program would be sufficient for a merge (torchtitan, CODEOWNERS). PyTorch permits it for a listed group of authors if one rule covers all changed files: the approval of an automated reviewer then satisfies the rule alone [PyTorch, contributing guide, GreenLight]. No source reports the rate of errors of either practice. Lecture 9.9 treats agents in the work of a laboratory in general.

An agent finds a fault that stops the program by itself, whereas a silent one is left to the reviewer. In our view, the interfaces of §5 therefore gain value when more code is written automatically.

**To remember.** Agents make changes cheap, but not the judgement whether a change belongs in the code. Let programs find what programs can find, so that reviewers can use their time for the rest.

Fixed versions of other projects

A laboratory’s code uses other codebases that change without asking it. A common measure is to fix, or *pin*, the version of each dependency. torchtitan’s releases name the version of PyTorch with which they were tested [torchtitan README, or], and recipes of verl, a library for reinforcement learning, name an exact version or commit [verl README, Getting Started]. Pinning protects a long run from changes that it does not need. It also keeps repairs away from it, so somebody has to follow the reports about the pinned version.

**To remember.** Pin versions for the duration of a run, and assign one person to read the lists of known faults for the pinned versions.

Rules for approval in six projects

| Project     | Who approves                                                                                        | If tests or answers are missing                                                                                        |
|:------------|:----------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------|
| DeepSpeed   | the file of owners serves for notification                                                          | not stated in the file or the contributing guide                                                                       |
| Megatron-LM | core teams own the core library, with teams for its areas                                           | after two business days [Megatron-Core, contributing guide, Response Time for Issues and PRs], a team on duty is asked |
| PyTorch     | a maintainer, or an automated reviewer for listed authors [PyTorch, contributing guide, GreenLight] | failures present when the merge starts can be ignored [PyTorch, contributing guide, Keep PR stacks small] on request   |
| SGLang      | one owner for each changed file that has owners [SGLang, maintenance model, ¶6]                     | a person on duty can merge without tests or approvals [SGLang, maintenance model, ¶6]                                  |
| torchtitan  | one owner of every changed file                                                                     | not stated in the file                                                                                                 |
| vLLM        | at least one committer [vLLM, governance process, Merging Code]. Owners should review their files   | lead maintainers can merge after an unrelated failure [vLLM, governance process, Merging Code]                         |

Sources, read on 23 December 2026: (DeepSpeed, CODEOWNERS) (Megatron-LM, CODEOWNERS) (Megatron-Core, contributing guide) (PyTorch, contributing guide) (SGLang, maintenance model) (torchtitan, CODEOWNERS) (vLLM, governance process).

SGLang explains why many people have the right to go around the rules: its tests are unreliable and its file of owners is too coarse [SGLang, maintenance model, Other Notes]. Whoever breaks the main branch in this way loses the right for at least two days [SGLang, maintenance model, CI Control Labels].

**To remember.** Every rule for approval needs a stated exception, and the use of the exception should be visible.

A rewrite compared with the running service

The largest change of a codebase is a rewrite. In November 2026 Anthropic described how it moved the service behind its Messages API from Python to Rust. The company’s model wrote a first version of the central part in about a week [Anthropic 2026, migration to Rust, ¶3]. The comparison with the old service began in April [Anthropic 2026, migration to Rust, Inner loop], and public traffic moved to the new version in September [Anthropic 2026, migration to Rust, ¶31].

The existing tests were not a sufficient reference. They had to be changed together with the code, and an audit found more than 100 weakened checks [Anthropic 2026, migration to Rust, Tests]. In April the new version passed about 98% of its tests, while about a quarter of the inputs from real traffic matched those of the old version [Anthropic 2026, migration to Rust, Detecting parity with production]. The company explains the gap partly by cases that the tests did not cover [Anthropic 2026, migration to Rust, Detecting parity with production]. The two shares also count different things, since a frequent fault is counted in every request that it affects.

The old service became the reference. Because a model can answer the same request differently, the model was run once and its output replayed to the new version [Anthropic 2026, migration to Rust, Detecting parity with production]. An automated comparison could still be satisfied in the wrong way. An agent proposed to copy a missing text into a file [Anthropic 2026, migration to Rust, Inner loop] instead of calling the service that supplies it. The inputs to the model then matched, and an engineer rejected the change. By August, 99.6% of the inputs matched [Anthropic 2026, migration to Rust, Tests]. The sample of requests changed during this time. The account is the company’s own and concerns its own product and model. A training framework has no such traffic, but stored inputs and outputs of the old version can take its place (see Lecture 1.5 §3).

**To remember.** Tests that are changed together with the code are not an independent reference. Keep outputs of the old version.

## 7. Choosing a division

**In short.** The right division depends on the number of layouts, models, and programs that share the code. A small team with one layout needs little. The order below adds each measure when its first reason appears. All recommendations are ours.

How far should the team of six go? It has one model family, two layouts and soon a third, and a server that others maintain. The table shows the order in which we would add the measures.

| When this happens                       | Add this                                                                                                    | Because otherwise                                          |
|:----------------------------------------|:------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|
| the first run                           | typed configuration that refuses unknown names, and the resolved form in each checkpoint                    | an experiment without a difference is not noticed (§4)     |
| the first restart                       | the comparison of the saved with the new configuration, and the same commit                                 | one run becomes two experiments (§4)                       |
| the second layout                       | one complete table or declaration of the division, names compared at loading, and a comparison with one GPU | each change needs several places, some of them silent (§1) |
| a second model in the same program      | groups as required arguments or carried by the data, and a test with crossed groups                         | a default is right for one layout only (§5)                |
| the first server                        | one definition, or two with a comparison of their numbers                                                   | the trained model is not the one that is served (§3)       |
| more authors than one person can follow | owners for the common parts, and a place for experiments                                                    | nobody knows all users of a part (§6)                      |

A larger laboratory meets the same reasons in a different proportion. With hundreds of authors and many layouts, the common part is used daily by people who have never read it, and the checks at its borders replace the conversation between colleagues.

The opposite error exists as well. A general part that serves one user has to be understood by all readers and helps none of them. MaxText’s return to separate files for each family (box in §3) and vLLM’s proposal to write fused operations directly (§2) are answers to abstractions that had, in the view of their authors, grown too costly.

**To remember.** Add a general part when its second user exists, and a check when its first silent fault is conceivable.

## 8. Summary

**In short.** A change is cheaper and safer if each fact about the model is stated once, for every weight, and the rest is derived from it or checked against it. In our small example, five places became three with one complete table and two with a declared layout. A forgotten entry was no longer silent, but a wrong one was. The same idea applies to the server, the configuration, and the arguments of a function. The evidence consists mostly of accounts by developers.

- **Division of code.** A layout written into the model adds a version of the attention for each layout. A declared one does not. Two of the three silent places were lists of exceptions, and one complete table removes these in either form (§1).
- **Frameworks.** Published codebases state the layout in layers, beside them, in the options of training, or in annotations. They disagree on whether a program should insert communication, and several make exceptions for fused operations (§2).
- **Trainer and server.** Share what has to change together, and keep an independent reference (§3).
- **Configuration.** Refuse unknown and ineffective options, store the resolved form, and compare it before a restart (§4).
- **Interfaces.** An omitted group is silent if a default exists and the sizes fit. Require it, or let the data carry it (§5).
- **Review.** Owners are needed where a change affects others who cannot see it. In the one history that we followed, repairs waited for review and merging (§6).

## 9. Open questions

- **How can the ease of change be measured?** The history of a repository shows which files a change touched. Nobody has yet compared the same change across frameworks in this way, as far as we found.
- **How much of a frontier model fits a declaration?** Fused operations and layouts that change during a run lie at its edge.
- **Can one definition serve everywhere at full speed?** The published comparisons cover few models, and they come from the projects themselves.
- **How many faulty runs does strictness prevent, and how much research does it delay?** A laboratory could count the runs that each check has stopped.
- **Does cheap writing change the balance between sharing and copying?** The discussion of vLLM’s proposal contains arguments for both sides and no data.

## 10. Check yourself

1.  A new weight is held whole on each of four ranks and used only for the heads of the rank. What happens to its copies if the gradient is not summed? Why does the loss not show it?
2.  A team makes four changes like that of §1, and keeps three layouts in which the attention is written separately, plus three rules. It adds no new layout. How many places does it touch if the rules are separate lists, if they are one complete table, and if the layout is declared? Which mistakes stay silent in the last form?
3.  Somebody finds that a new option has no effect on the score. What should be checked before the conclusion is accepted?
4.  A function `scatter(x, group=None)` has worked for two years on thousands of GPUs. Why can it be wrong tomorrow, and which test would have shown it?
5.  A trainer and a server share one definition, and their outputs are identical. Is the model correct?
6.  How many layouts do 512 ranks allow by the count of §4, and what does the number not say?

Answers

1.  Each copy receives only the contribution of its own heads, so the four copies become different weights. Each head is still trained with a usable gain, so the loss falls almost as before. The fault appears when the copies are compared, or when the checkpoint is joined and only one copy is kept.
2.  Written into the model: each change touches three versions and three rules, so six places, and four changes touch 24. With one table: three versions and one entry, so 16. Declared: two places for each change, so 8. [Calculation: The exercise with three layouts: Separate lists: 4 × (3 + 3) = 24; One table: 4 × (3 + 1) = 16; Declared: 4 × 2 = 8] In the last form, a wrong entry and a computation that ignores the new weight stay silent.
3.  Whether the option reached the model. The resolved configuration of both runs has to differ in this option, and the model has to contain the new weights or the new operation.
4.  The default was right as long as each program had one layout. A second model with other groups makes it wrong, and the shapes still fit if the groups have equal sizes. A test in which the module’s groups cross the default ones would have shown it.
5.  Not necessarily. A fault in the shared definition is the same on both sides. A comparison with an independent implementation is needed.
6.  $512=2^9$, so there are 220 layouts. [Calculation: Layouts of 512 ranks: (12 × 11 × 10) ÷ (3 × 2 × 1) = 220] The number does not say which of them are fast, useful, or tested, and it leaves out the layouts of experts.

## 11. Limits of the evidence

This lecture rests on descriptions more than on measurements. The box lists the main statements with their support.

The main statements and their support

| Statement                                                             | Support                                                                   | Limits                                                                                                                                 |
|:----------------------------------------------------------------------|:--------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| A complete table or declaration makes a forgotten entry visible (§1)  | our small programs, which were run, and one matching fault in Megatron-LM | programs constructed for this purpose. One change, one kind of layer, two ranks, one seed. One wrong entry was tried and stayed silent |
| The chance of a silent fault in a quarter is about 22% (§1)           | arithmetic                                                                | the 2% for each place and their independence are assumed. 11% if the two lists are forgotten together                                  |
| A compact framework needed fewer turns of an agent in most tasks (§2) | medians of three attempts, two agents                                     | made by the authors of one of the frameworks. No upkeep, no shared changes                                                             |
| New models need hundreds to thousands of lines in a server (§3)       | 13 changes to vLLM                                                        | selected by the authors of an alternative                                                                                              |
| A shared definition can be as fast as a special one (§3)              | the developers’ tests                                                     | three models of one family                                                                                                             |
| Default groups cause silent faults (§5)                               | the project’s guide, four findings with reproductions, and our test       | one report, not repeated by us in the real code                                                                                        |
| Misuse and configuration are large classes of faults (§5)             | three studies of public reports                                           | different classes and samples. Unnoticed faults are missing                                                                            |
| Strict interfaces, owners, or approvals reduce faults (§5, §6)        | none found                                                                | plausible, but never tested as an intervention                                                                                         |

**To remember.** That a certain fault can occur is well supported. How often it occurs, and how much a better division of the code saves over years, has not been measured.

## Further reading

- For the case against global groups, with a table of replacements: Megatron-LM’s guide to `parallel_state` (Megatron-LM, Deprecating parallel_state).
- For the move to declared layouts, in the developers’ words: torchtitan’s two development notes of August 2026 (Config-Based Sharding and Full DTensor Adoption in TorchTita) (SPMD types in TorchTitan).
- For the case against shared layers with many options: the design document of MaxText’s m3 (MaxText, m3 design document).
- For both sides of the question of copies: vLLM’s proposal 42770 with its comments (vLLM issue 42770, model proposal).
- For the tests that belong to these designs: Lecture 1.5.

## References

- AI21, vLLM Mamba debugging post. One token to corrupt them all: a vLLM debugging tale. https://www.ai21.com/blog/vllm-debugging-mamba-bug/
- allenai/OLMo-core. allenai/OLMo-core. https://github.com/allenai/OLMo-core
- Anthropic 2026, migration to Rust. Migrating our Messages API to Rust. https://www.anthropic.com/research/migrating-api-to-rust
- CaMFuzz paper. CaMFuzz: Testing Distributed Training Frameworks via Abundant Configuration-Model Interactions. http://www.wingtecher.com/themes/WingTecherResearch/assets/papers/paper_from_27/CaMFuzz_eurosys_camera_ready.pdf
- Config-Based Sharding and Full DTensor Adoption in TorchTita. Config-Based Sharding and Full DTensor Adoption in TorchTitan. https://docs.pytorch.org/devlogs/distributed/2026-08-17-config-based-sharding-full-dtensor/
- DeepSpeed, AutoTP tutorial. deepspeedai/DeepSpeed: docs/_tutorials/autotp-training.md. https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/autotp-training.md
- DeepSpeed, CODEOWNERS. deepspeedai/DeepSpeed: CODEOWNERS. https://github.com/deepspeedai/DeepSpeed/blob/master/CODEOWNERS
- DeepSpeed, config.py. deepspeedai/DeepSpeed: deepspeed/runtime/config.py. https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/config.py
- DeepSpeed, config_utils.py. deepspeedai/DeepSpeed: deepspeed/runtime/config_utils.py. https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/config_utils.py
- DeepSpeed, getting started. deepspeedai/DeepSpeed: docs/_tutorials/getting-started.md. https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/getting-started.md
- Gao et al. 2025 (LLM training systems, abstract). An Empirical Study of Issues in Large Language Model Training Systems. https://www.microsoft.com/en-us/research/publication/an-empirical-study-of-issues-in-large-language-model-training-systems/
- Hugging Face 2026, vLLM backend post. Native-speed vLLM transformers modeling backend. https://huggingface.co/blog/native-speed-vllm-transformers-backend/raw/main/README.md
- JAX, pmap migration guide. JAX documentation. https://docs.jax.dev/en/latest/migrate_pmap.html
- Lai et al. 2026a. PithTrain: A Compact and Agent-Native MoE Training System. https://arxiv.org/abs/2605.31463
- Liang et al. 2024. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. https://arxiv.org/abs/2410.06511
- Ma et al. 2025c. A Comprehensive Study of Bugs in Modern Distributed Deep Learning Systems. https://arxiv.org/abs/2512.20345
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- MaxText documentation, architecture. Architecture overview. https://maxtext.readthedocs.io/en/latest/reference/architecture/architecture_overview.html
- MaxText, m3 design document. AI-Hypercomputer/maxtext: src/maxtext/m3/DESIGN.md. https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/m3/DESIGN.md
- MaxText, m3 README. AI-Hypercomputer/maxtext: src/maxtext/m3/README.md. https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/m3/README.md
- Megatron-Core, contributing guide. Contributing to Megatron-LM. https://docs.nvidia.com/megatron-core/developer-guide/nightly/developer/contribute.html
- Megatron-Core, mlp.py. NVIDIA/Megatron-LM: megatron/core/transformer/mlp.py. https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/mlp.py
- Megatron-Core, spec_utils.py. NVIDIA/Megatron-LM: megatron/core/transformer/spec_utils.py. https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/spec_utils.py
- Megatron-Core, transformer_block.py. NVIDIA/Megatron-LM: megatron/core/transformer/transformer_block.py. https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/transformer_block.py
- Megatron-LM issue 7452. Silent numerical-correctness bugs in Megatron Core parallelism composition (nvidia/megatron-lm #7452). https://github.com/nvidia/megatron-lm/issues/7452
- Megatron-LM, arguments.py. NVIDIA/Megatron-LM: megatron/training/arguments.py. https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/arguments.py
- Megatron-LM, CODEOWNERS. NVIDIA/Megatron-LM: .github/CODEOWNERS. https://github.com/NVIDIA/Megatron-LM/blob/main/.github/CODEOWNERS
- Megatron-LM, Deprecating parallel_state. NVIDIA/Megatron-LM: docs/developer/parallel-state-deprecation.md. https://github.com/NVIDIA/Megatron-LM/blob/main/docs/developer/parallel-state-deprecation.md
- NeMo AutoModel README. NVIDIA-NeMo/Automodel. https://github.com/NVIDIA-NeMo/Automodel
- NVIDIA 2025, NeMo Run CLI guide. NeMo Run CLI Guide#. https://docs.nvidia.com/nemo-framework/user-guide/25.04/nemorun/guides/cli.html
- OLMo-core, release notes. allenai/OLMo-core releases. https://github.com/allenai/OLMo-core/releases
- PyTorch, contributing guide. pytorch/pytorch: CONTRIBUTING.md. https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md
- SGLang, maintenance model. sgl-project/sglang: .github/MAINTAINER.md. https://github.com/sgl-project/sglang/blob/main/.github/MAINTAINER.md
- SPMD types in TorchTitan. SPMD types in TorchTitan. https://docs.pytorch.org/devlogs/distributed/2026-08-26-spmd-types-in-torchtitan/
- Sun et al. 2026c. No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference. https://arxiv.org/abs/2612.18018
- TitanRL README. pytorch/torchtitan: torchtitan/rl/README.md. https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/README.md
- torchtitan README. pytorch/torchtitan. https://github.com/pytorch/torchtitan
- torchtitan, CODEOWNERS. pytorch/torchtitan: .github/CODEOWNERS. https://github.com/pytorch/torchtitan/blob/main/.github/CODEOWNERS
- torchtitan, config_utils.py. pytorch/torchtitan: torchtitan/models/common/config_utils.py. https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/config_utils.py
- torchtitan, configuration guide. pytorch/torchtitan: torchtitan/config/README.md. https://github.com/pytorch/torchtitan/blob/main/torchtitan/config/README.md
- torchtitan, decoder_sharding.py. pytorch/torchtitan: torchtitan/models/common/decoder_sharding.py. https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/decoder_sharding.py
- torchtitan, direction page. pytorch/torchtitan: .claude/rules/direction.md. https://github.com/pytorch/torchtitan/blob/main/.claude/rules/direction.md
- torchtitan, experiments guide. pytorch/torchtitan: torchtitan/experiments/README.md. https://github.com/pytorch/torchtitan/blob/main/torchtitan/experiments/README.md
- torchtitan, model guide. pytorch/torchtitan: torchtitan/models/README.md. https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/README.md
- torchtitan, override guide. pytorch/torchtitan: torchtitan/config/OVERRIDE.md. https://github.com/pytorch/torchtitan/blob/main/torchtitan/config/OVERRIDE.md
- torchtitan, validation.py. pytorch/torchtitan: torchtitan/config/validation.py. https://github.com/pytorch/torchtitan/blob/main/torchtitan/config/validation.py
- verl README. verl-project/verl. https://github.com/verl-project/verl
- vLLM documentation, architecture. Architecture Overview¶. https://docs.vllm.ai/en/latest/design/arch_overview/
- vLLM issue 42770, model proposal. [RFC]: Changes in vLLM Model Development (vllm-project/vllm #42770). https://github.com/vllm-project/vllm/issues/42770
- vLLM, governance process. vllm-project/vllm: docs/governance/process.md. https://github.com/vllm-project/vllm/blob/main/docs/governance/process.md
- Yu et al. 2025d. Towards Understanding Bugs in Distributed Training and Inference Frameworks for Large Language Models. https://arxiv.org/abs/2506.10426
