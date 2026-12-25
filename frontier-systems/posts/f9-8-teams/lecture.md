# Organisation of teams

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-8-teams/ · Version 0.10 (2026-12-25) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Amershi et al. 2019 (Microsoft), C. ML Modularity], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture explains which work has to be done to build and run a model, how it can be divided among people, and what each division costs. Reading time about 45 minutes at the default depth, without the folded boxes. Choose a depth at the top of the page: Intuition (a short summary before each section), Mechanism (the default, with worked numbers), or Research (all details). Closed boxes contain further cases, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. This lecture builds on 0.1 (the stages of a model) and continues the example of 9.1 and 9.5. Lecture 9.2 treats the review of code, 9.4 the decision to release, and 9.9 agents that take part in the work.*

## Introduction

Building and running a large model requires many kinds of work: collecting data, writing the training program, keeping thousands of accelerators in operation, evaluating the result, protecting it, and serving it. One person can do a little of each for a small model. For a large one the work is divided, and the division has a price. Whatever lies inside one group can usually be settled directly. Whatever lies between two groups has to be passed on, understood, and decided by somebody, and it can wait or be forgotten without anybody having made a mistake.

This lecture asks which work has to be done, how it can be divided, and what each division costs. In our view, the question matters more for large models than for most software. The main training run is usually carried out only once, so a matter that was left open between two groups may be found only after the most expensive stage (see Lecture 0.1 §4). The behaviour of a model also depends on the data, the training, and the evaluation together, so the groups that shape it cannot work independently of one another.

**Running example.** The invented team of Part 9 has six members, 64 GPUs, and a model of one billion parameters (see Lecture 9.1). In this lecture it grows, first to 40 members with 1,024 GPUs and a model of 7 billion parameters, and later to 400 members with 16,384 GPUs and a model of 70 billion. We follow who does which work at each size, and how long the team needs to deal with one fault in its data. All numbers of the example are invented, and the waiting times in §3 were chosen so that the effect of a border becomes visible. They are no picture of a real laboratory.

**Sources.** Little is published about the organisation of teams that train large models, and no study was found that compares ways of organising them. The lecture therefore explains the subject on the example and with calculations, and it discusses the evidence in §7, sorted by what each kind of source can show. Advice of our own is marked as ours, and general practice for which we hold no source is named as such.

**Outline.** The background defines group, owner, handoff, and review. §1 lists the work and shows how six members cover it. §2 compares three ways to divide it (Figure 1). §3 follows one fault through several groups at three sizes (Figure 2). §4 treats handoffs, and §5 decisions and reviews. §6 calculates the compute for each researcher, the people needed for on-call duty, and the pairs that would have to talk to each other. §7 examines the evidence, and §8 proposes what to settle at which size.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

A division of work decides which matters can be settled inside a group and which have to cross a border. Every matter that crosses a border needs an owner.

## Background: groups, owners, and handoffs

**In short.** A group has a remit, the set of matters that it may decide. An owner is the one person or group responsible for a matter. Work passes between groups at a handoff. A review is a judgement by somebody who did not do the work, and it is different from a decision.

### Group, remit, and owner

A *group* in this lecture is a part of the team with a common task. Most sources call it a team. Its remit is the set of matters for which it is responsible and which it may decide. The *owner* of a matter is the one person or group in whose remit it lies. An owner need not do all of the work, but answers the question whether it is done.

A group can be formed around a *stage* in the life of a model, such as pretraining or evaluation (see Lecture 0.1 §1), or around a *component* of the technical system, such as the training program or the server (see Lecture 0.2 §1). One component serves several stages, so the two divisions differ.

### Handoff

A handoff is the point at which one group passes an artefact or a duty to another. An artefact is a product of the work, for example a data mixture, a checkpoint, or a table of scores. A duty is, for example, the operation of a service. If the same group does two tasks one after the other, there is no handoff.

### Review and decision

A *review* is a judgement of a plan or a result by somebody other than its author. A *decision* settles what happens next. The two can lie with different people: a reviewer may only advise, or may be able to refuse. If the producer of a result is not allowed to be the one who checks it, this is called separation of duties.

For any matter, three questions can be asked separately: who does the work, who is asked for a judgement, and who decides. The owner is the person who can name all three.

## 1. The work and a team of six

**In short.** About ten kinds of work are needed for a model, and they exist whether or not a group is named after them. In a team of six, one member covers one or two of them. Hardly any handoff is needed, but the absence of one member can leave a whole kind of work undone. Substitutes reduce this risk considerably.

Before work can be divided, it has to be listed. A list made from the names of existing groups is not sufficient, because it leaves out precisely the work that nobody has been given.

### Ten kinds of work

The table orders the work in two parts. The first five kinds are done anew for each model. The other five continue as long as the team exists, also when no model is being trained. The list is ours. It follows the stages of Lecture 0.1 §1 and the components of Lecture 0.2 §1, and other divisions are possible.

| Work                                | What it delivers                             |        6 members |               40 | 400 |
|:------------------------------------|:---------------------------------------------|-----------------:|-----------------:|----:|
| Data                                | mixtures with a known origin and content     |                1 |                8 |  48 |
| Pretraining, with the architecture  | a base model                                 |                1 |                9 |  56 |
| Post-training                       | a model that follows instructions            |                1 |                7 |  56 |
| Evaluation                          | scores that others can rely on               |                1 |                5 |  40 |
| Tests for harm, and release         | a version that users may receive             |  with evaluation |    with the lead |  24 |
| Training code, cluster, and storage | a machine on which runs work                 |                1 |                8 |  80 |
| Service for users                   | answers within the promised time             |             none | with the cluster |  48 |
| Security                            | weights and data that stay where they belong | with the cluster | with the cluster |  16 |
| Rights in data, and legal duties    | a record for each source                     |    with the data |    with the lead |   8 |
| Plan, budget, and staff             | a decision on what is done next              |                1 |                3 |  24 |

The ten kinds of work in the example team, with the number of members who mainly do them. The numbers are invented.

At every size each kind of work appears somewhere, with the exception of the service, because the team of six publishes no model. What changes is whether it has people of its own. Where the table says “with the lead”, somebody does this work beside another task, and in a busy week it is the first to be postponed. Security, rights in data, and the documentation of the training system are typical examples, because their absence is not visible in any score. This is our reading of the material in Part 9 and not a measurement.

List the work before the groups. Work that is done “beside something else” needs a named owner first, since nothing shows when it is not done.

### Six members with direct contact

In the team of six, each member covers one of the six kinds of work with a 1 in the table, and some cover a second one. All work in one room and discuss every run. The member who prepares the data also hears that the evaluation has a new set of questions. The member who starts a run knows which server failed yesterday. There is almost no coordination to pay for, and decisions take minutes.

This arrangement has two weaknesses. The first is that knowledge exists once. If the member who maintains the training code is ill, a run that fails stays down.

Suppose that each member is absent on 15% of the working days, for holidays, illness, or travel, and that the absences are independent. Then all six are present on only 38% of the days, and on the other 62% at least one kind of work has nobody. If the members form three pairs who can replace each other, a kind of work is left without anybody only when both members of a pair are absent. This happens on 7% of the days.Days on which some work has nobody \| All six present: 0.85 × 0.85 × 0.85 × 0.85 × 0.85 × 0.85 = 0.38 \| Somebody absent: 1 − 0.38 = 0.62 \| Both members of one pair absent: 0.15 × 0.15 = 0.0225 \| At least one of three pairs absent: 1 − 0.9775 × 0.9775 × 0.9775 = 0.07

The price of a substitute is time: a member who can replace another has to know that member’s work, for example by doing it for one week in every quarter.

The second weakness concerns judgement. The member who evaluates a model has helped to plan it, and nobody in the room is without an interest in the result. A team of six cannot separate the roles completely. It can, however, fix the criterion before the run (see Lecture 9.1 §1), which costs little time.

A small team saves coordination and pays with dependence on single people. For each kind of work, name a second member who has done it at least once.

## 2. Three ways to divide the work

**In short.** Groups can be formed by stage, by component, or for one run. Each division keeps some matters inside one group and turns others into matters between groups. Some decisions concern two stages and several components at once, so none of the three divisions, as drawn here, gives them an owner. They have to be assigned by name.

With 40 members, informal conversation is no longer sufficient, and the team forms groups. The question is where to draw the borders. Every border makes the matters within it easier and the matters across it harder, so the choice of a division is a choice of which matters will be hard.

### By stage, by component, or by run

Three principles can be distinguished, and they can be mixed. In pure form they are:

| Division     | Groups, for example                                          | Settled inside one group                                           | Has to cross a border                                                                          |
|:-------------|:-------------------------------------------------------------|:-------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|
| By stage     | data, pretraining, post-training, evaluation, release        | everything about one stage, such as the choice of a learning rate  | tools that all stages use, and a loss of quality that arises in one stage and shows in another |
| By component | data tools, model code, trainer, evaluation programs, server | the technical quality of one part, used the same way in all stages | any decision about a model, since it touches several parts                                     |
| By run       | base model, post-trained model                               | everything from the data to the score of one model                 | whatever outlives the run: records, tools, and experience for the next one                     |

A division by run also has the second weakness of the team of six: whoever scores the model has an interest in it. A division by component has the opposite weakness, because nobody is responsible for the model as a whole.

At 40 members the example team mixes two principles. Four groups follow the stages: data with 8 members, pretraining with 9, post-training with 7, and evaluation with 5. A fifth group of 8, called the platform group, maintains the training code, the cluster, and the storage for all of them. Three members form the lead. They are responsible for the plan, for the release, and for the rights in data.

Name what crosses the borders before choosing a division. The matters that cross most often, or are most expensive when they wait, should lie inside one group.

### Decisions that belong to nobody

Figure 1 follows three events through a team that has been divided by each principle in its pure form. For every task it shows the group whose remit contains it.

**Figure 1.** Tasks that follow from one event, and the group that owns each of them. A magenta square marks a matter that lies in no group’s remit. *Try:* keep the new variant of attention, change the division, and look for the decision that stays without an owner in all three. *Simplified:* the team is invented and has neither a lead nor a joint meeting. The owners are our judgement, and some tasks could be assigned differently. The figure says nothing about the time or the quality of the work.

In the first state, a new variant of attention has been written twice, once for training and once for the server. Someone has to decide whether both versions compute the same result, and if they do not, which of them changes. The question concerns two components that are used in different stages, so it lies in no remit under any of the three divisions. The same is true when post-training discovers that the model has lost an ability, which is called a regression. Whether to repair it there or to go back to pretraining concerns both groups, and each has a reason to prefer that the other one acts.

A single group for the whole model, from the data to the server, would own both matters. In the example it would contain almost the whole team, and the question would return inside it. Such matters are therefore no fault of one particular division. They remain open only as long as nobody above the groups assigns them, and they can be found in advance: take two or three events of the past and follow each through the groups, as in the figure.

Each of the three divisions leaves some decisions without an owner, in particular those that concern two stages at once. Find them by following past events, and assign each to one person by name.

### Why a model is harder to divide than a program

Software can be divided along interfaces. If the interface states what a part accepts and returns, two groups can change their parts independently (see Lecture 0.2 §2). In software engineering, separate modules are therefore often assigned to separate teams [Amershi et al. 2019 (Microsoft), C. ML Modularity]. An old observation, known as Conway’s law, says that the structure of a system comes to resemble the structure of the organisation that builds it.

Models resist this. Researchers at Microsoft observed in 2019, for products with several models, that “even if separate teams built each model, they would have to collaborate closely” [Amershi et al. 2019 (Microsoft), C. ML Modularity], because the results of one affect the training of another. We think that the same holds for the groups that shape one large model. A report on post-training data describes the difficulty: a local change can have non-local effects on the behaviour as a whole [Rajbahadur et al. 2026, Section 1 Introduction]. More examples of programming may lower the score in mathematics, and this appears only in the trained model. No interface between the two groups could have stated it.

It follows that code, cluster, and storage can be given to separate groups with a tested interface. For data, pretraining, post-training, and evaluation, a border is possible, but it needs frequent contact and a common evaluation of the whole model.

Divide where a test can state what one side owes the other. Where only the trained model shows whether both sides fit, keep the groups in close contact and evaluate the whole model often.

## 3. One fault across several groups

**In short.** The same fault in the data requires 22 hours of work at every size of the example team. With the waiting times that we assume, it is finished after 3 working days with six members, after 10 with 40, and after 20 with 400. With agreed owners, the team of 400 needs 5 days. The example shows how waiting enters the duration, and not how long matters wait in reality.

What a division costs becomes visible when something has to pass through all of its parts. The example is a fault that Lecture 2.2 §7 and §8 describe: the evaluation finds that some of its questions were in the training data, which is called contamination.

### The work

A member who evaluates the model notices that it solves 40 of the questions in mathematics unusually well and fails when their numbers are changed. From there, seven steps are needed, whatever the size of the team:

| Step                                                              | Who can do it |    Work |
|:------------------------------------------------------------------|:--------------|--------:|
| 1\. Confirm the finding with reworded questions                   | evaluation    | 4 hours |
| 2\. Find the file that contains the questions, and how it came in | data          | 5 hours |
| 3\. Find all copies of the file and all runs that read it         | platform      | 3 hours |
| 4\. Repair every copy, and add a filter                           | data          | 4 hours |
| 5\. Score the affected models without the questions               | evaluation    | 3 hours |
| 6\. Decide which results and models are given up                  | lead          |  1 hour |
| 7\. Inform everybody who has used the scores                      | evaluation    | 2 hours |

The work of one fault, 22 hours in all. The hours are invented, and the steps assume the run records of Lecture 9.1 §2.

The steps depend on one another. The file cannot be repaired before all of its copies are known, and the decision needs the new scores. No run has to be repeated for these scores, because the saved checkpoints can be evaluated again without the 40 questions. This does not repair the models, which have read them, and what happens to the models is therefore a decision of its own.

The steps are those of Lecture 9.5 §1, where the team of six had overlooked step 3 the first time. As there, a first measure follows as soon as the finding is confirmed: no new run may start from the mathematics data until every copy is repaired, or from an affected model until step 6. We add a warning to those who use the score. This limits the harm while the matter waits. We assume that it takes little time at every size, and do not count it.

Here we assume that every step is known and done well, so that only one thing differs between the sizes: how long the matter waits before the next group takes it up. We chose these waiting times. That the duration grows with the size of the team is therefore an assumption of the example and not a result.

### Six, 40, and 400 members

**Six members.** The finding is discussed on the spot. The matter waits twice for an hour, because a member is busy, and is finished at the end of the third day.

**Forty members.** The table follows the same steps through the five groups, in working days of eight hours.

| Day     | What happens                                                                                                                                                  | Waiting before it |
|:--------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------|
| 1       | The evaluation group confirms the finding by midday, warns the users of the score, has new runs on the mathematics data stopped, and writes to the data group | none              |
| 3 and 4 | The data group has finished its work of the week, takes the matter up, and finds the file                                                                     | 16 hours          |
| 5       | The platform group, which receives the question a day later, lists copies and runs. The data group repairs them the same day                                  | 8 hours           |
| 7       | The evaluation group scores three models again                                                                                                                | 12 hours          |
| 10      | The lead decides at its next meeting. Those who used the scores are informed                                                                                  | 20 hours, then 2  |

The work is still 22 hours. With the 58 hours of waiting that we assume, 80 hours pass, or 10 working days.Duration with 40 members \| Work: 4 + 5 + 3 + 4 + 3 + 1 + 2 = 22 hours \| Waiting (assumed): 16 + 8 + 12 + 20 + 2 = 58 hours \| 22 + 58 = 80 hours = 10 days of 8 hours \| Share of work: 22 ÷ 80 = 28%

**Four hundred members.** The evaluation group does not know which of six data groups owns the source, and asks two of them in turn. The platform has a queue of requests. Two members of the lead each believe that the other one decides. If the matter waits 138 hours, as we assume here, 20 working days pass, or four weeks.Duration with 400 members \| Waiting (assumed): 32 + 24 + 8 + 24 + 40 + 10 = 138 hours \| 22 + 138 = 160 hours = 20 days of 8 hours \| Share of work: 22 ÷ 160 = 14%

**Figure 2.** The same 22 hours of work in four cases. Green parts are work, grey parts are waiting. The waiting times were chosen by us, so the figure shows how waiting enters the duration, and not that larger teams are slower. *Try:* select a case and see below which group works on which day, and before which step the matter waits longest. *Simplified:* the amount of work is the same in all cases, although a larger team can have more copies and more runs to check.

Nobody in this account worked slowly. Each group finished what it had begun, which is sensible from its own point of view, and a group that interrupted its work for every request would achieve little.

The comparison favours the small team in two respects. It assumes that all members concerned are present, which by §1 is not the case on every day. It also leaves out what a larger team gains: it can replace an absent member, train a larger model, and separate reviewers from producers (§5).

A matter that crosses a border can join the queue of the next group. Its duration is the work plus all waiting, so estimate both parts before deciding which one to shorten.

### What shortens the duration

Two remedies can be compared for the team of 400. The result depends on the share of waiting, which we assumed to be large. Better tools that halve the work of every step save 11 hours of 160, or 7%. Halving the waiting saves 69 hours, or 43%.Two remedies for the team of 400 \| Half the work: 22 ÷ 2 = 11 hours saved, 11 ÷ 160 = 7% \| Half the waiting: 138 ÷ 2 = 69 hours saved, 69 ÷ 160 = 43%

The team chooses four rules, and the last row of Figure 2 shows the effect that we assume for them:

- One person owns the matter from the finding to the last message, whichever group is working on it. Here it is the member of the evaluation group who found the fault.
- Every group names one contact for each week, who answers such requests within half a day.
- Every data source has a named owner, listed where the run records are.
- It is written down in advance who decides about contaminated results, namely the head of pretraining for a base model.

If the waiting falls from 138 to 18 hours, which is again our assumption, the fault is dealt with in 5 working days.Duration with agreed owners \| Waiting (assumed): 4 + 4 + 4 + 4 + 2 = 18 hours \| 22 + 18 = 40 hours = 5 days of 8 hours \| Share of work: 22 ÷ 40 = 55%

The rules have a price as well. The contact of each group is interrupted during that week, and the list of owners has to be maintained. The team therefore does not apply them to every request, but to matters that affect results on which others rely. For events that cannot wait at all, the roles and the on-call duty of Lecture 9.5 §4 apply.

Measure this in your own team: record for one real matter how many hours were work, and when each group received it and took it up. If the share of work is small, name an owner for the whole path before buying faster tools.

## 4. Handoffs between groups

**In short.** At a handoff, knowledge about the artefact can stay behind if it is not passed on deliberately. Two published cases show evaluations that came too late and an implementation that failed in certain versions of the software environment. Interviews in 28 organisations that build products with a learned component found training data to be the most common point of friction. We propose four things that should pass with an artefact.

The fault of §3 waited at the borders. A handoff can also fail in a second way: the artefact arrives in time, but something that the first group knew does not arrive with it. The receiver then finds out late, or never.

### Published cases

We found few descriptions of such an event. Two accounts come close.

**Evaluations that came late.** The authors of SmolLM3, a model with 3 billion parameters, report on their post-training. They had a tight deadline and rushed ahead with training before many of the evaluations were implemented [Hugging Face, Smol Training Playbook, \[First Things First: Evals Before Everything Else\](https://huggingfacetb-smol-training-pl…]. In hindsight, they write, they should have discussed with the pretraining team which core evaluations should be preserved across post-training [Hugging Face, Smol Training Playbook, \[First Things First: Evals Before Everything Else\](https://huggingfacetb-smol-training-pl…], and implemented them long before the base model was finished. The cause that they name is the deadline. Read as a handoff, the base model was passed on without an agreement about which of its abilities had to survive (our reading). What the delay cost is not reported.

**An implementation in another environment.** The project team of the model Apertus chose an activation function, a small formula used in every layer. When the model was run at scale, the implementation of this function was incompatible with the compiler in certain versions of the software environment, which prevented execution [Coles et al. 2026, III-D Custom activation function implementation]. Engineers of the computing centre found the cause and wrote a replacement that restored compatibility [Coles et al. 2026, III-D Custom activation function implementation]. Its authors tell the episode as an example of successful cooperation, which it is. It also shows what the receiver knows and the producer does not: the environment in which the artefact has to work.

### Handoffs of data in 28 organisations

The most detailed study that we found concerns software products with a learned component, and not the training of large models. Its authors interviewed 45 participants from 28 organisations [Nahar et al. 2022 (ICSE), Section 3 RESEARCHDESIGN], most of them outside the big technology companies [Nahar et al. 2022 (ICSE), Section 3 RESEARCHDESIGN]. The authors point out that they spoke with few managers and no dedicated data experts [Nahar et al. 2022 (ICSE), Section 3 RESEARCHDESIGN], so the handoff of data is described mainly by those who receive them (our reading). Three observations fit the example.

- Disagreements about training data were the most common problem of collaboration in the interviews [Nahar et al. 2022 (ICSE), Section 6.2 Negotiating Data Quality and Quantity]. In most of these organisations, the group that builds the model is not the one that collects, owns, and understands the data [Nahar et al. 2022 (ICSE), Section 6 COLLABORATION POINT: TRAININGDATA].
- There was little written agreement on expectations [Nahar et al. 2022 (ICSE), Section 6.2 Negotiating Data Quality and Quantity], even where a data team had been hired for the purpose.
- Model teams often said that they were not responsible for the quality of the product [Nahar et al. 2022 (ICSE), Limited confidence without transparent model evaluation], and in several organisations the product teams did not plan a test of the whole system either [Nahar et al. 2022 (ICSE), Limited confidence without transparent model evaluation].

The third observation is a matter without an owner, as in §2, found in practice. That the same happens between the groups of a large model is plausible, but the study does not show it.

### What should pass with an artefact

We propose a list of four items for the handoff between two stages. SmolLM3 lacked the second and Apertus the fourth. The first follows from the records of Lecture 9.1, and the third is our addition. We found no test of whether such a list reduces faults.

1.  **The artefact and its origin**: the checkpoint or data set with its hash and its run record (see Lecture 9.1 §2).
2.  **What has to be preserved**: a few evaluations with their present scores, agreed before the first stage starts. This is what SmolLM3’s authors wished they had discussed.
3.  **What is known to be weak**: failed experiments, abilities that were given up, parts of the data that are in doubt. The producer knows them, and we expect that they are easily lost if nobody asks.
4.  **A test in the receiver’s environment**, run before the producer turns to other work. For Apertus this would have meant the software versions of the large run.

In the example, the pretraining group passes a base model to post-training. With item 2, both agree that mathematics must stay above 300 of the 960 questions that remain. With item 3, the note says “file with 40 evaluation questions repaired on day 5, model trained before that date”. The post-training group then knows that part of the original score in mathematics is not real. It learns this from the note, and not four weeks later from a surprise.

A handoff of a duty needs one thing more, namely time during which both sides are present.

Handing over a service: Google’s review before operation

Google’s engineers for reliability, who run services that other groups have developed, describe how they take over a service. Before they accept it, a production readiness review is a prerequisite [Google SRE book, engagement model, The PRR Model]. One to three reviewers [Google SRE book, engagement model, Engagement] examine the service with a checklist made for it [Google SRE book, engagement model, Analysis]. The responsibilities then pass step by step [Google SRE book, engagement model, Onboarding], while the developers remain available for advice for a period of time [Google SRE book, engagement model, Onboarding].

The procedure fits a service that runs for years. A base model is handed over once for each version. Two parts can be transferred to it, in our view: the receiver tests before accepting, and the producer stays available for a stated time.

A duty has passed only when the receiver has performed it once while the previous owner was still available.

Pass on the artefact with its origin, what must be preserved, what is known to be weak, and the result of a test in the receiver’s environment. Ask expressly for the third item, because the artefact itself does not show that it is missing.

## 5. Decisions and reviews

**In short.** Who prepares a decision, who is asked, and who decides should be known before the question arises. In our view, a review is more convincing if the reviewer has no interest in the result and if the criterion was written before the result was known. Separating producers from reviewers protects a measurement, but it adds a handoff. It is worth its price where the measurement decides about something that cannot be undone.

In §3, we assumed that the longest wait of the team of 400 precedes a decision that takes one hour, because two people each believe that the other one is responsible. A decision with two owners can wait as long as one with none.

### Three roles in a decision

A decision between groups becomes quicker and easier to understand later if three roles are named beforehand. This is general practice, for which we cite no source.

- **One person prepares it**: describes the options, their cost, and what is not known.
- **Some are asked.** They are the groups that have to carry the consequences. Their objections are written down, also if they are overruled.
- **One person decides**, by a date. A committee can take this role if it has a rule for disagreement.

In the example, the evaluation group prepares the decision about the contaminated results, and data and post-training are asked. Under the rules that the team of 400 agreed in §3, the head of pretraining decides within a day: the model is kept, its score in mathematics is replaced by the one without the 40 questions, and the next run uses the repaired data. Post-training would have preferred a new base model. The record says so, with the reason why this was not done: a new run at 70 billion parameters would have delayed the plan by a month. The head of pretraining has an interest in keeping the model. We consider this acceptable here, because the evaluation group supplies the new score and the objection is recorded.

Name for each kind of decision one person who prepares it and one who decides. Record overruled objections, because they are the first thing to read if the decision proves wrong.

### Separating producers from reviewers

The people who produced a result have expectations about it and often an interest in it. One remedy is to keep them away from the check. The report on Llama 3, by Meta (2024), contains one of the few paragraphs on this that we found. The pretraining data were prepared by a separate team with a strong incentive to keep benchmark material out of them [Grattafiori et al. 2024, Section 10 Conclusion], and human evaluations were open only to “a small set of researchers who do not contribute to model development” [Grattafiori et al. 2024, Section 10 Conclusion]. The authors found such decisions pivotal to the development [Grattafiori et al. 2024, Section 10 Conclusion]. This is their own judgement, and they report no comparison.

Both rules protect a measurement. Both also create a border, with the costs of §3 and §4: findings have to be carried back, and the reviewers know less about how the model was made. A separation therefore pays where an error in the measurement would lead to something that is hard to undo, such as a release or the start of a main run. For the daily comparison of small experiments it would mostly add waiting (our view).

The team of six cannot afford a group of its own for this. It keeps 200 questions of the evaluation in a place that only one member can read, and that member takes no part in the main runs. The team of 40 has an evaluation group of 5. The team of 400 also separates the tests for harm from the groups that developed the model, since a release depends on them.

Separate the producer from the reviewer where the result decides about something irreversible. Elsewhere, in our view, a criterion written in advance is usually the better choice, since it needs no further handoff.

### Reviews at two moments

**Before a main run.** After the start, a change of the data or the architecture costs a repair or a restart, so the plan has to be examined before. The report on Beam, a model by Reflection (2026), describes the procedure. Every launch had one owner, responsible for the preparation, the tracking of changes, and the check that all is ready [Team et al. 2026c, Section 6.8 Operations, ‘6.8.2 Launch Preparation’]. Before the full cluster was committed, the final configuration ran at reduced scale, and loss, time per step, and memory were compared with their estimates [Team et al. 2026c, Section 6.8 Operations, ‘Pre-Launch Validation’]. We would add the group for post-training to this review, because the case of SmolLM3 in §4 shows what it needs to say before the start.

**Before a change enters.** An industrial report on post-training data describes a criterion that was written in advance. New examples of programming could replace at most 2% of about 650,000 existing ones [Rajbahadur et al. 2026, Section 3.1 Setting: a bounded patch on a live system (C1, C3)], and they were accepted only if the scores in programming improved while two tests of mathematics fell by no more than one point [Rajbahadur et al. 2026, Section 3.1 Setting: a bounded patch on a live system (C1, C3)]. The rule states what is protected, by how much it may fall, and how large the change may be. Nobody then has to negotiate between two groups after the result is known. Whether one point can be measured at all depends on the number of questions (see Lecture 8.1 §2).

Reviews of code are the subject of Lecture 9.2, automatic gates for checkpoints that of Lecture 9.3, and the decision to release that of Lecture 9.4.

Reviewers and deciders in six safety frameworks

Developers publish frameworks for severe risks, which say who examines a risk and who accepts what remains of it. The table gives the latest version that we hold of each, in alphabetical order. All of them are statements by the companies about what is to be done, and not records of what was done. Anthropic calls its policy voluntary [Responsible Scaling Policy, Introduction] and treats laws in separate documents [Responsible Scaling Policy, 1. Our Recommendations for Industry-Wide Safety]. Microsoft traces its framework to voluntary commitments of 2024 [Frontier Governance Framework, 1. Evidence-based management of frontier risk], and in 2026 it aligned the scope with regulations [Frontier Governance Framework, Appendix II - Change log]. xAI describes practices that are to meet applicable laws [xAI Frontier Artificial Intelligence Framework, 4. Governance]. OpenAI has a second document for its legal duties [OpenAI, Frontier Governance Framework, ¶19], which refers to the framework in the table for decisions on deployment [OpenAI, Frontier Governance Framework, ¶195]. We found no such statement in the texts of Google DeepMind and Meta.

| Developer, date                             | Who reviews                                                                                                                                                                                   | Who decides                                                                                                                                                                                                                                                   |
|:--------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Anthropic, version 3.4, July 2026           | internal feedback [Responsible Scaling Policy, 3.4. Procedures], group not named, and in certain cases an external review [Responsible Scaling Policy, 3.6. External Review]                  | the chief executive and a responsible officer [Responsible Scaling Policy, 3.4. Procedures]. The board and a trust must approve as well [Responsible Scaling Policy, 3.4. Procedures] if a comparison with the risks from other developers plays a major role |
| Google DeepMind, version 3.1, April 2026    | legal, compliance, and safety reviews [Google DeepMind 2026, FSF v3.1, Section 4.1 Governance structure], groups not named                                                                    | “the appropriate governance function” [Google DeepMind 2026, FSF v3.1, Section 3.1.2 Deployment Mitigations], not named                                                                                                                                       |
| Meta, version 2.1, October 2026             | the research or product teams concerned, and others as needed [Meta Superintelligence Scaling Framework, Make a Decision on Deployment]                                                       | the head of AI or the director responsible for risk [Meta Superintelligence Scaling Framework, Make a Decision on Deployment]. Another passage requires the approval of the head of AI [Meta Superintelligence Scaling Framework, Section 2.3 Accountability] |
| Microsoft, no version number, February 2026 | not named. The executives receive the test results with a recommendation [Frontier Governance Framework, Risk-informed deployment decision]                                                   | executive officers or their delegates [Frontier Governance Framework, Risk-informed deployment decision]                                                                                                                                                      |
| OpenAI, version 2, April 2025               | an advisory group of company leaders [OpenAI 2025, Preparedness Framework v2, Section 1 Introduction]                                                                                         | the chief executive or a person designated by them [OpenAI 2025, Preparedness Framework v2, B Decision-making practices]. The board may reverse the decision [OpenAI 2025, Preparedness Framework v2, B Decision-making practices]                            |
| xAI, no version number, June 2026           | Legal and compliance reviews [xAI Frontier Artificial Intelligence Framework, 4. Governance] examine whether the framework is followed. For the assessment of the risks, no reviewer is named | no office named                                                                                                                                                                                                                                               |

Sources: (Responsible Scaling Policy), (Google DeepMind 2026, FSF v3.1), (Meta Superintelligence Scaling Framework), (Frontier Governance Framework), (OpenAI 2025, Preparedness Framework v2), (xAI Frontier Artificial Intelligence Framework).

The decisions are not of one kind. Anthropic’s concerns a report every three to six months [Responsible Scaling Policy, 3.1. Scope and Timing], and the plans for deployment and development [Responsible Scaling Policy, 3.4. Procedures] that follow from it. Google DeepMind, Meta, Microsoft, and OpenAI describe a decision before a deployment. xAI proceeds only if the risks are determined to be acceptable [xAI Frontier Artificial Intelligence Framework, 2.3. Systemic risk acceptance determination], and does not say who determines this. In the texts of Anthropic, Meta, and OpenAI, reviewers advise and executives decide (our reading). OpenAI promises to document the decision and the reasoning of its advisory group [OpenAI 2025, Preparedness Framework v2, Section 5.1 Internal governance], and Anthropic to pass the internal feedback to its board and the trust together with the decision [Responsible Scaling Policy, 3.4. Procedures]. In none of the six did we find a promise to mark or publish a decision as one taken against the reviewers.

Ask of any such document who may say no, and whether an overruled objection is written down.

Review a plan while it can still be changed, and write the criterion of a review before its result is known.

## 6. The size of a team in numbers

**In short.** Three quantities change in different ways as a team grows. GPUs per researcher can increase while the number of experiments per researcher falls, if each experiment is run at the size of the team’s model. A rota with two people on duty, each for a quarter of the time, needs eight people at any size. The number of pairs who could talk to each other grows with the square of the number of members, so in a large team the contacts have to be chosen.

How many people a model needs cannot be calculated from its size. Three limits can be calculated, however, and they show at which size a way of working stops being possible. We take them in turn for the example team, with every assumption stated.

### Compute for each researcher

To compare the sizes, we count test runs. A test run trains a model of the team’s current size on 20 billion tokens. For one billion parameters it takes 96 GPU-hours (see Lecture 9.1 §1). We assume that the cost is proportional to the number of parameters, and that 85% of the available GPU-hours reach a test run. At six members, all 64 GPUs are available for tests. At 40, half of the 1,024 are reserved for the main run. At 400, three quarters of the 16,384 are.

| Members | GPUs for tests | Researchers who start runs | GPUs for each | Cost of a test run | Test runs for each per week |
|--------:|---------------:|---------------------------:|--------------:|-------------------:|----------------------------:|
|       6 |             64 |                          6 |            11 |       96 GPU-hours |                          16 |
|      40 |            512 |                         24 |            21 |      672 GPU-hours |                         4.5 |
|     400 |          4,096 |                        160 |            26 |    6,720 GPU-hours |                         0.5 |

Compute for each researcher in the example. The researchers are those who work on data, pretraining, and post-training, and at six members everybody.

For 40 members, 512 GPUs provide about 73,100 usable GPU-hours in a week, enough for 109 test runs, or 4.5 for each of 24 researchers.Test runs for each researcher, 40 members \| 512 GPUs × 168 hours × 0.85 = 73,114 GPU-hours per week \| Cost of a test run: 7 × 96 = 672 GPU-hours \| 73,114 ÷ 672 = 109 test runs \| 109 ÷ 24 = 4.5 The same steps give 16 for the team of six, and about one run in two weeks for each researcher in the team of 400.Test runs for each researcher, the other sizes \| 6 members: 64 × 168 × 0.85 = 9,139 GPU-hours, ÷ 96 = 95 runs, ÷ 6 = 16 \| 400 members: 4,096 × 168 × 0.85 = 584,909 GPU-hours \| Cost of a test run: 70 × 96 = 6,720 GPU-hours \| 584,909 ÷ 6,720 = 87 runs, ÷ 160 = 0.5

Each researcher of the large team has more than twice as many GPUs as in the team of six, and can start about one thirtieth as many test runs. In the small team, the researcher’s time is probably the limit, since 16 separate questions a week can hardly be prepared and evaluated with care. In the large one the limit is the compute. A comparison needs at least two runs, and more if the variation between runs is to be known, so a researcher there waits about four weeks or longer for one answer. A decision about which question deserves a run then becomes a matter between groups, and somebody has to take it. Large teams reduce the problem by testing on smaller models and transferring the result, with the uncertainty that this brings (see Lecture 3.0 §6).

Who receives the compute can be decided by a queue, by priorities, or by budgets. Ai2, the institute that develops the Olmo models, reported in October 2026 on a change between the last two. It manages thousands of GPUs for about 150 researchers [Ai2 2026, GPU scheduling, Overcommitting], and requests exceed the supply two to three times [Ai2 2026, GPU scheduling, Overcommitting]. When teams chose the priority of their own jobs, in the end all scheduled jobs had the highest [Ai2 2026, GPU scheduling, Overcommitting]. Now shares of GPU time are fixed in advance, within a project by its lead researcher and between programmes by a manager or the chief executive [Ai2 2026, GPU scheduling, Budgets not schedules]. In a test of 30 days, teams received 98% of the GPU-hours owed to them [Ai2 2026, GPU scheduling, Results]. The time owed is the budget, limited in each hour to what the team requested. By the institute’s own figures, the budgets were therefore carried out. Whether the compute went to the most valuable work was not measured. Lecture 5.5 §4 treats the scheduling itself.

Calculate experiments per researcher and week, and not GPUs per researcher. If the number is below one, the choice of experiments is a common decision and needs an owner.

### People on call

A main run and a service continue at night. If somebody has to be reachable at every hour, the duty rotates among several people, which is called a rota. How many are needed follows from two numbers: how many are on duty at the same time, and which share of the time each may spend on duty.

The handbook of Google’s engineers for reliability sets the share at no more than 25% [Google SRE book, being on call, Balance in Quantity]. With two people on duty at any time, one as a reserve, and shifts of a week, at least eight are needed [Google SRE book, being on call, Balance in Quantity], and each is on duty for one week in four.People for a rota \| 2 on duty ÷ 0.25 of the time = 8 people \| 1 on duty ÷ 0.25 = 4 people \| 2 on duty among 6 people: 2 ÷ 6 = 33% of the time \| 1 on duty among 6 people: 1 ÷ 6 = 17% The same handbook mentions that night shifts have detrimental effects on health [Google SRE book, being on call, Balance in Quantity], and recommends two sites in different time zones where the size permits it, with at least six people each [Google SRE book, being on call, Balance in Quantity]. The limit of 25% follows from the aim to keep at least half of the time for engineering [Google SRE book, being on call, Balance in Quantity] and to leave up to another quarter for other operational work [Google SRE book, being on call, Balance in Quantity]. These values are the experience of one company with services, and the eight include no reserve for absences. How often the person on duty is called matters as much as the share (see Lecture 9.5 §4).

The number of people in a rota does not depend on the size of the team, and this is what makes it expensive for a small one:

- **Six members.** Two on duty would mean a third of everybody’s time, above the handbook’s limit. The team decides against duty at night. A run on 8 GPUs that fails at 18:00 and waits until 9:00 loses 120 GPU-hours, a little more than one test run, and only occasionally.
- **40 members.** The main run uses 512 GPUs, and the same night costs 7,680 GPU-hours. The platform group has exactly the eight people for one rota. A second rota for another purpose would have nobody.
- **400 members.** The main run uses 12,288 GPUs, and one night costs 184,320 GPU-hours. Four rotas, for the run, the cluster, the service, and security, involve 32 people, or 8% of the team, each for a quarter of the time. For the 40 members, one rota involved 20%.Cost of a night without duty, and share of the rotas \| From 18:00 to 9:00: 15 hours \| 15 × 8 = 120 GPU-hours \| 15 × 512 = 7,680 GPU-hours \| 15 × 12,288 = 184,320 GPU-hours \| 8 ÷ 40 = 20% \| 4 × 8 = 32, and 32 ÷ 400 = 8%

We would begin with an automatic restart, so that nobody is needed for a common failure (see Lecture 5.3 §4). A rota is for what remains. A group with fewer than eight people should, in our view, not run one with two on duty by itself. It can share the duty with a related group, provided that the members of both practise each other’s tasks, or it can do without duty at night and say so to those who depend on it.

People for a rota = people on duty at once ÷ the share of time that each may spend on duty. With two on duty and a quarter of the time this is eight, for a team of 40 as for one of 400.

### Pairs that would have to talk to each other

In a team of six, everybody can know what everybody else is doing. The number of pairs shows how long this can last. Each of $n$ members can form a pair with $n - 1$ others, and each pair is counted once, so there are

$$
\frac{n(n-1)}{2}
$$

pairs. A study of Windows Vista quotes the formula from a book by Brooks as the number of theoretical paths of communication among the engineers who work on the same code [Nagappan et al. 2008 (Windows Vista), 4. ORGANIZATIONAL METRICS].

Six members form 15 pairs, 40 form 780, and 400 form 79,800. If every pair talked for only ten minutes a week, each member would spend 50 minutes in the team of six, 6.5 hours in the team of 40, and 66.5 hours in the team of 400, more than a working week contains.Pairs, and time in conversation \| 6 × 5 ÷ 2 = 15 pairs, 5 × 10 minutes = 50 minutes each per week \| 40 × 39 ÷ 2 = 780 pairs, 39 × 10 minutes = 6.5 hours \| 400 × 399 ÷ 2 = 79,800 pairs, 399 × 10 minutes = 66.5 hours

The division into groups reduces this. The 40 members work in six groups, if the lead counts as one, and six groups form 15 pairs, as many as the six members did at the beginning. The 400 members work in 50 groups of eight, which form 1,225 pairs. This is again too many, so the groups are combined into ten areas with 45 pairs.Pairs of groups \| 6 × 5 ÷ 2 = 15 \| 400 ÷ 8 = 50 groups, 50 × 49 ÷ 2 = 1,225 \| 10 × 9 ÷ 2 = 45

A pair is a possible contact and not a necessary one, and one meeting or one written note can serve many pairs. The formula therefore measures neither the cost of coordination nor the right size of a group. It shows that separate contact between all pairs becomes impossible as a team grows. Contacts then have to be chosen, and one that is left out can be a border at which a matter waits. Each additional level, from groups to areas, also adds a step between the person who finds a fault and the person who decides.

Groups reduce the number of contacts, and this is their purpose. Decide explicitly which pairs of groups must talk every week, and write down for the others whom to ask.

## 7. What is known about real organisations

**In short.** Public sources show little about how teams that train large models are organised. Contributor lists count names and not working time. Job advertisements show that a group exists, frameworks show intentions, and a statement by an employee is one view. Two studies of software teams find that organisation and results go together, but they do not show causes, and they did not examine teams that train large models.

What is known about real teams depends on the kind of source, because each was written for another purpose.

| Kind of source                                   | What it can show                                                       | What it cannot show                                                               |
|:-------------------------------------------------|:-----------------------------------------------------------------------|:----------------------------------------------------------------------------------|
| List of contributors in a report                 | who is named, and into which areas the authors divided the work        | working time, who decided, how many people were necessary                         |
| Paragraph on organisation in a report            | an arrangement that its authors considered important                   | how well it worked compared with another                                          |
| Job advertisement                                | that a company sought somebody for a group with this task on this date | the size of the group, whether the position was filled, how work passes to others |
| Interview or article by an employee or a founder | one view, on one date                                                  | whether others share it, and whether it still holds                               |
| Published framework or policy                    | the intended roles                                                     | what was done                                                                     |
| Study of software teams                          | regularities in many projects                                          | that they hold for teams that train models                                        |

Kinds of sources and their limits. The assessment is ours.

The names of companies in this section are examples of kinds of sources. A company that publishes little is not thereby organised worse than one that publishes much.

### Contributor lists and reports

The table shows what seven reports state about the division of work.

| Report                      | What it states                                                                                                                                                                                                                                                                                       | What remains open                |
|:----------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------|
| PaLM, Google, 2022          | three phases: preparation, training, and the work after it, such as evaluation and writing the paper [Chowdhery et al. 2022, Appendix A Contributions]                                                                                                                                               | how one phase passed to the next |
| GPT-4, OpenAI, 2023         | six areas from pretraining to deployment, and leads for single properties such as the stability of the run [OpenAI et al. 2023, Authorship, Credit Attribution, and Acknowledgements] and the correctness of the hardware [OpenAI et al. 2023, Authorship, Credit Attribution, and Acknowledgements] | what each lead could decide      |
| Llama 3, Meta, 2024         | two tiers by time: at least two thirds or at least one fifth of the runtime of the project [Grattafiori et al. 2024, Contributors and Acknowledgements]                                                                                                                                              | areas of work                    |
| DeepSeek-V3, DeepSeek, 2024 | three functions: research and engineering, data annotation [DeepSeek-AI et al. 2024b, Appendix A Contributions and Acknowledgments], and business and compliance [DeepSeek-AI et al. 2024b, Appendix A Contributions and Acknowledgments]                                                            | any division by stage            |
| Gemini 2.5, Google, 2025    | over 3,000 individuals, including operations staff [Comanici et al. 2025, Section 7 Contributors and Acknowledgments], in random order [Comanici et al. 2025, Section 7 Contributors and Acknowledgments]                                                                                            | who worked in which field        |
| Olmo 3, Ai2, 2025           | the main role or roles of each author [Olmo Team 2025 (Olmo 3), Author Contributions] in nine areas, with fluid contributions across formal team boundaries [Olmo Team 2025 (Olmo 3), Author Contributions]                                                                                          | what the formal teams were       |
| Beam, Reflection, 2026      | names in alphabetical order, and in the text one owner for each launch [Team et al. 2026c, Section 6.8 Operations, ‘6.8.2 Launch Preparation’]                                                                                                                                                       | areas of work                    |

Seven reports in the order of their dates. “Remains open” refers to the passages on contributions and organisation. Anthropic is missing because we hold no report of it with such a passage.

Where areas are given, most follow the stages, and others, such as infrastructure, serve several stages. This resembles the mixture of the example team in §2. In Olmo 3, 32 of the 67 people are named in more than one area, so the areas are not closed groups. We counted the different names in the nine lists. How closely two areas worked together does not follow from this.

**Names are not working time.** A study of the cost of training had to turn names into staff. For all models but one, it assumed an interval of 90% for the time that each contributor gave: between 5% and 80% of full working time, with a median of 20% [Cottier et al. 2024, Section 2.5 Total amortized model development cost, ‘2.5.1 R&D staff costs’]. For the 284 contributors of GPT-4 [Cottier et al. 2024, Section 3.5 R&D staff are a significant fraction of costs over the whole model developmen…] this gives between 14 and 227 full-time positions if the same share holds for everybody, a range of a factor of 16.Names and working time, GPT-4 \| 284 × 0.05 = 14 full-time positions \| 284 × 0.20 = 57 \| 284 × 0.80 = 227 \| 0.80 ÷ 0.05 = 16 The shares are themselves an assumption of the study, so names alone do not determine the staff. Llama 3 is an exception, since it states thresholds. Its 236 core contributors and 321 others (our count) correspond to at least 221 people on average during the project. This assumes that everybody listed met the threshold, and it still counts people and not full working time.A lower bound for Llama 3 \| 236 people × 2/3 of the project = 157.3 \| 321 people × 1/5 of the project = 64.2 \| 157.3 + 64.2 = 221.5 people on average, at least

**Names are not a need.** The authors of the guide to SmolLM3, who work on models themselves, think that two or three people are probably enough to pretrain a model like Llama 3 today [Hugging Face, Smol Training Playbook, \[Superpower: Speed and Data\](https://huggingfacetb-smol-training-playbook.hf.space/#super…], given enough compute, and that each further field needs a few more [Hugging Face, Smol Training Playbook, \[Superpower: Speed and Data\](https://huggingfacetb-smol-training-playbook.hf.space/#super…]. This is one opinion about one stage, with the software of its time. The long list of Llama 3 covers a family of models with all of its stages, so the two statements do not contradict each other.

A list of contributors supports statements about names and areas. Before drawing a conclusion about staff, ask for the rule by which people were included and for their share of working time.

### Job advertisements

An advertisement describes a group in the words of the company that seeks a new member. We read two each by OpenAI and Anthropic, in December 2026, and use them only for the existence and the stated task of a group.

- **OpenAI** advertised for a group that develops the core software for training models [Software Engineer, Platform Systems, About the Team], and for one that designs the runtime of distributed training and works with the teams for the model stack, research, and platforms [Training Performance Engineer, Training Performance Engineer].
- **Anthropic** advertised for a group for distributed systems within the engineering of reinforcement learning [Research Engineer / Performance Engineer, RL Distributed Sys, About the role], and for one that evaluates models during post-training and is to be “the clearest, most trusted view of model quality during training” [Anthropic, job advertisement, post-training evaluations, ¶14].

From these four texts it follows that both companies had groups for training systems. It does not follow how large the groups are, how many others exist, or who decides when they disagree.

We use no interviews with founders or employees. We held none that describes a division of work closely enough to be checked against a second source.

An advertisement proves a wish to employ somebody for a task. It is weak evidence for how the work of a company is divided, and none for how well this functions.

### Studies of software teams

For software in general there are studies with data. Three of them concern the relation between organisation and results.

- **Windows Vista, 2008.** Measures of the organisation behind each *binary*, a part of the program compiled from many source files, predicted which binaries would fail after the release. One such measure is the number of engineers who had changed it. The prediction had a precision of 86.2% and a recall of 84.0% [Nagappan et al. 2008 (Windows Vista), (v) Pre-release defects Model]. This was better than five other groups of measures, among them the coverage by tests and the amount of change in the code (Nagappan et al. 2008 (Windows Vista)).
- **Development and operations, 2021.** In 30 companies, forms of organisation that the authors ranked as more mature went together with a shorter time from a change to its use [López-Fernández et al. 2021, V-A Implications of patterns on software delivery performance (RQ2), ‘V-A 2 Correlation b…]. The same held, less strongly, for the time to recover from a failure [López-Fernández et al. 2021, V-A Implications of patterns on software delivery performance (RQ2), ‘V-A 2 Correlation b…]. For the frequency of releases there was no significant relation [López-Fernández et al. 2021, V-A Implications of patterns on software delivery performance (RQ2), ‘V-A 2 Correlation b…].
- **Products with learned components, 2022.** The interviews of §4 describe recurring problems, and found no clear global pattern across organisations [Nahar et al. 2022 (ICSE), Section 4 DIVERSITY OF ORG. STRUCTURES].

The first two results are associations. A binary that many groups change may be the most difficult one, and it might fail as often if a single group maintained it. A company with short delivery times may have reached its form of organisation because it was already successful. None of the studies examined teams that train large models, whose product is not a set of files that can be changed separately (§2). We use them as reasons to ask a question and not as proof of an answer.

The Vista study in more detail

The study covers 3,404 binaries with more than 50 million lines of code [Nagappan et al. 2008 (Windows Vista), Section 5.1 Description]. For each binary it calculated eight measures of the organisation behind it, among them the number of engineers who had touched the binary, and the level in the hierarchy of the person whose staff had made more than three quarters of the changes.

Precision is the share of the binaries predicted to fail that did fail. Recall is the share of the failing binaries that had been predicted. The best other group of measures by precision was the coverage by tests, with 83.8% and a recall of only 54.4%.

The authors name the limits themselves: all data come from one software system [Nagappan et al. 2008 (Windows Vista), 6. THREATS TO VALDITY], and the results cannot be assumed to hold beyond the environment of the study [Nagappan et al. 2008 (Windows Vista), 7. CONCLUSION AND FUTURE WORK].

A measure of the organisation can tell where to look for faults. It does not tell that changing the organisation would remove them.

In two studies of software teams, organisation and results were related, and neither shows a cause. For the training of large models, we found no published comparison that supports one way of organising the work over another.

## 8. Organising step by step

**In short.** Most of what this lecture recommends costs a page of writing and not an additional group. A team of six needs substitutes and written criteria. At 40 members, owners for the matters between groups are added, and at several hundred, contacts, budgets, and separate reviewers. The order is our advice and has not been tested.

The three sizes of the example need different things, and we advise against introducing the rules of the largest at the smallest. The table collects our advice from the previous sections.

| Matter                            | About 6                                 | About 40                                          | Several hundred                                                       |
|:----------------------------------|:----------------------------------------|:--------------------------------------------------|:----------------------------------------------------------------------|
| Work without a group (§1)         | a list with one name for each kind      | the same, reviewed for each model                 | owners for security, rights in data, and documentation as a main task |
| Absence (§1)                      | a second member for each kind of work   | at least two in each group for each critical task | the same                                                              |
| Decisions between groups (§2, §5) | everybody hears, one decides            | a page with the owner of each                     | the same for each area, and one person for conflicts between areas    |
| Handoffs (§4)                     | none, but records of runs               | the four items for each base model                | also a stated time during which the producer stays available          |
| Requests between groups (§3)      | on the spot                             | one contact in each group                         | also an owner for the whole path, and a measured waiting time         |
| Compute (§6)                      | by agreement                            | shares for the main run and the tests             | budgets for areas, reviewed at fixed dates                            |
| Duty at night (§6)                | none, automatic restart                 | one rota of eight                                 | one for each critical system                                          |
| Independent review (§5)           | questions that only one member can read | an evaluation group                               | separate groups for tests before a release                            |

What to settle at which size. Advice of ours.

After the fault of §3, the team of 40 wrote a table with one line for each border. Two of the lines read: “Base model to post-training. Owner: head of pretraining. Test by the receiver: 1,000 examples of post-training on the last checkpoint but one. Decides in a dispute: the lead.” And: “Trainer to server. Owner: platform group. Test: equal outputs for 100 fixed inputs. Decides: the lead.” It then followed the fault through the table once more and found that a line for contaminated data was still missing.

The test in the last sentence is available to every team. Take a fault that has happened, follow it through the table of owners, and mark each place at which nobody would have acted. By our estimate it takes about an hour, and it tests the table and not the people.

Introduce a rule when a border has made a matter wait, and test it on a fault that has already happened. A rule that no past fault would have needed can wait.

## 9. Summary

**In short.** Work has to be divided when a model and its team grow, and each division creates borders at which matters can wait or be lost. Owners, a common test, and a criterion written in advance keep the borders passable. What a team needs at which size can partly be calculated, but we found no evidence for one best form of organisation.

- **The work.** About ten kinds of work exist at every size. Those without a group of their own need a name first.
- **Division.** By stage, by component, or by run. Each leaves other matters between the groups, and decisions about two stages have no natural owner.
- **Waiting.** In the example, 22 hours of work took 3, 10, and 20 working days, and 5 days with agreed owners. The waiting times were assumed. What carries over is the method: record work and waiting separately.
- **Handoffs.** The artefact with its origin, what must be preserved, what is weak, and a test in the receiver’s environment.
- **Decisions.** One person prepares, some are asked, one decides. Overruled objections are recorded.
- **Separation.** Independent reviewers protect a measurement and cost a handoff. They are worth it before irreversible steps.
- **Numbers.** In the example, test runs at the size of the team’s model fall from 16 to 0.5 per researcher and week. A rota with two on duty, each for a quarter of the time, needs eight people. 400 people form 79,800 pairs, so contacts have to be chosen.
- **Evidence.** Lists count names, advertisements show wishes, frameworks show intentions, and studies of software teams show associations.

## 10. Open questions

- **Does the form of organisation affect the result?** A comparison would need several laboratories that relate faults found after a handoff to the number of groups that had touched the artefact. We found no public data of this kind.
- **How long do matters wait in reality?** Our times are invented. A laboratory could measure them from its own records, by noting when a matter was passed on and when it was taken up.
- **How many faults arise between groups, and how many within one?** Postmortems could record this in one field (see Lecture 9.5 §6). We found no published count.
- **How often does a review change a decision?** In the six frameworks of §5 we found no promise to publish it.
- **What changes when software agents do part of the work?** An agent can work at night, but its results still need an owner and somebody who examines them. Lecture 9.9 treats this question.

## 11. Check yourself

**Explain**

1.  In the example, why did the repair of the same fault take longer with 400 members than with six, although nobody worked more slowly? Does it follow that large teams are slower?
2.  Why does none of the three divisions of §2 give an owner to the question whether a lost ability is repaired in post-training or in a new pretraining?

**Estimate**

3.  A team has 2,048 GPUs, of which half are reserved for the main run, and 64 researchers who start runs. A test run costs 672 GPU-hours, and 85% of the GPU-hours are usable. How many test runs can each researcher start in a week?
4.  A group of five people is asked to keep two people on duty at all times. Which share of the time is each on duty? How many people would be needed for a share of one quarter, and what else could the group propose?
5.  A matter requires 12 hours of work in four steps, and waits 8, 24, and 36 hours between them. How many working days of eight hours pass? How many would pass with half the work, and how many with half the waiting?
6.  A report names 100 people who gave at least half of the project’s time and 200 others who gave at least a tenth. What follows for the average number of people?

**Diagnose**

7.  After each new base model, the post-training group discovers within a few weeks that another ability has been lost. Both groups work carefully. What is probably missing?
8.  A colleague writes: “The report lists 40 of 300 people under pretraining, so pretraining needs 40 people.” What is wrong?

**Decide**

9.  A team of 12 wants to set up an independent group of three for evaluation. What speaks for it, what against it, and what would you propose?
10. A study finds that parts of a program changed by many groups fail more often. A manager wants to merge the groups in order to halve the failures. What do you answer?

Answers

1.  The work was the same, and we assumed that the matter waits longer at the borders, in the queue of the next group or until somebody is responsible. It does not follow that large teams are slower: all waiting times are invented (§3).
2.  It concerns two stages and several components. Each remit contains only a part of it, so somebody above the groups has to decide, or has to name the person who does (§2).
3.  1,024 × 168 × 0.85 = 146,227 GPU-hours per week, or about 218 test runs. For 64 researchers this is 3.4 each (§6).
4.  2 ÷ 5 = 40%. For a quarter, 2 ÷ 0.25 = 8 people are needed. The group could share the rota with a related group, have one person on duty at a time (20% each), or give up duty at night and rely on an automatic restart (§6).
5.  12 + 68 = 80 hours, or 10 days. With half the work, 74 hours or a little more than 9 days. With half the waiting, 46 hours or a little less than 6 days (§3).
6.  At least 100 × 0.5 + 200 × 0.1 = 70 people on average, if everybody listed met the threshold. It does not say how much of their working time they gave (§7).
7.  An agreement on what has to be preserved: a few evaluations with scores, fixed with both groups before the pretraining and run on its checkpoints (§4).
8.  The number counts names under a heading, by a rule that we do not know. It gives neither working time nor the number that would have been enough, and a person may stand under several headings (§7).
9.  For it: nobody then grades their own model. Against it: a quarter of the team, a new border, and three people cannot keep up a rota or replace each other easily. A possible answer is a criterion fixed in advance, a set of questions that only one member can read, and a separate review only before a release (§5).
10. The study shows an association in one product. The parts that many groups change may be difficult for other reasons, which a merger does not remove. The factor of one half does not come from the study (§7).

## 12. Limits of the evidence

**The example is constructed.** The numbers of members, the hours of work, and above all the waiting times were chosen to show an effect. The result that waiting dominates follows from this choice. Whether it also dominates in real laboratories is not known to us. The example shows only how work and waiting add up.

**The calculations rest on simple assumptions.** The cost of a test run is taken as proportional to the number of parameters, absences as independent, and conversations as equally long for every pair. A quarter of the time as the limit for duty is the rule of one company.

**Published accounts are selected.** Reports tell what their authors considered worth telling, and we found few accounts of faults that arose between two groups. The two cases of §4 therefore do not show how common such events are.

**The studies come from other fields.** None of those in §4 and §7 examined teams that train large models. We transfer single observations, and say so where we do.

**A search is not a proof.** That no study compares ways of organising such teams is the result of one web search on 23 December 2026.

Evidence for the main statements

| Statement                                            | Source                                | Kind of source                                 | Year       |
|:-----------------------------------------------------|:--------------------------------------|:-----------------------------------------------|:-----------|
| Evaluations that came too late                       | authors of SmolLM3                    | own account                                    | 2025       |
| An implementation that failed in another environment | computing centre and users of Apertus | own account                                    | 2026       |
| Training data as the most common friction            | Nahar et al.                          | 45 interviews, mostly outside big companies    | 2022       |
| Separate groups for data and human evaluation        | Llama 3 team                          | technical report, own judgement of the benefit | 2024       |
| Owner of a launch, test before the start             | Beam team                             | technical report                               | 2026       |
| Reviewers and deciders                               | six developers                        | own frameworks, statements of intent           | 2025, 2026 |
| Budgets of GPU time                                  | Ai2                                   | the institute’s own figures for 30 days        | 2026       |
| Eight people for a rota                              | Google                                | handbook, experience of practitioners          | 2016       |
| Working time of contributors                         | Cottier et al.                        | assumption of the authors                      | 2024       |
| Measures of the organisation predicted failures      | Nagappan et al.                       | one product, association                       | 2008       |

## Further reading

- The study by Nahar et al. (Nahar et al. 2022 (ICSE)) is the most detailed account of the borders between data, model, and product groups.
- The chapter on on-call duty in Google’s handbook (Google SRE book, being on call) derives the size of a rota and discusses what duty at night does to people.
- Ai2’s article on GPU budgets (Ai2 2026, GPU scheduling) describes how a rule for sharing compute was exploited and replaced.
- The contribution sections of Olmo 3 (Olmo Team 2025 (Olmo 3)) and GPT-4 (OpenAI et al. 2023) are good exercises in reading a list for what it does and does not say.

## References

- Ai2 2026, GPU scheduling. Impactful scheduling for GPU clusters. https://allenai.org/blog/impactful-scheduling
- Amershi et al. 2019 (Microsoft). Software Engineering for Machine Learning: A Case Study. https://www.microsoft.com/en-us/research/wp-content/uploads/2019/03/amershi-icse-2019_Software_Engineering_for_Machine_Learning.pdf
- Anthropic, job advertisement, post-training evaluations. boards-api.greenhouse.io/v1/boards/anthropic/jobs/5198255008. https://boards-api.greenhouse.io/v1/boards/anthropic/jobs/5198255008
- Chowdhery et al. 2022. PaLM: Scaling Language Modeling with Pathways. https://arxiv.org/abs/2204.02311
- Coles et al. 2026. An Engineering Journey Training Large Language Models at Scale on Alps: The Apertus Experience. https://arxiv.org/abs/2604.12973
- Comanici et al. 2025. Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities. https://arxiv.org/abs/2507.06261
- Cottier et al. 2024. The rising costs of training frontier AI models. https://arxiv.org/abs/2405.21015
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- Frontier Governance Framework. Frontier Governance Framework. https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/msc/documents/presentations/CSR/Frontier-Governance-Framework-Feb-2026.pdf
- Google DeepMind 2026, FSF v3.1. Frontier Safety Framework. https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/strengthening-our-frontier-safety-framework/frontier-safety-framework_3-1.pdf
- Google SRE book, being on call. Being On-Call. https://sre.google/sre-book/being-on-call/
- Google SRE book, engagement model. The Evolving SRE Engagement Model. https://sre.google/sre-book/evolving-sre-engagement-model/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- López-Fernández et al. 2021. DevOps Team Structures: Characterization and Implications. https://arxiv.org/abs/2101.02361
- Meta Superintelligence Scaling Framework. Meta Superintelligence Scaling Framework. https://research.meta.ai/static/meta-superintelligence-scaling-framework
- Nagappan et al. 2008 (Windows Vista). THE INFLUENCE OF ORGANIZATIONAL STRUCTURE ON SOFTWARE QUALITY: AN EMPIRICAL CASE STUDY. https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2008-11.pdf
- Nahar et al. 2022 (ICSE). Collaboration Challenges in Building ML-Enabled Systems: Communication, Documentation, Engineering, and Process. https://www.eecg.utoronto.ca/~shuruiz/forcolab/paper/ICSE22seai.pdf
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OpenAI 2025, Preparedness Framework v2. Preparedness Framework. https://cdn.openai.com/pdf/18a02b5d-6b67-4cec-ab64-68cdfbddebcd/preparedness-framework-v2.pdf
- OpenAI et al. 2023. GPT-4 Technical Report. https://arxiv.org/abs/2303.08774
- OpenAI, Frontier Governance Framework. . https://cdn.openai.com/pdf/e37d949b-8c9f-4d76-b99e-4272f4631a7e/openai-frontier-governance-framework.pdf
- Rajbahadur et al. 2026. LLM Post-Training as Brownfield Maintenance: An Industrial Perspective on Dataware Engineering. https://arxiv.org/abs/2608.31102
- Research Engineer / Performance Engineer, RL Distributed Sys. Research Engineer / Performance Engineer, RL Distributed Systems. https://job-boards.greenhouse.io/anthropic/jobs/5438030008
- Responsible Scaling Policy. Responsible Scaling Policy. https://assets.claude.com/0bacdc8440ea96e62a8766d99ebe1d4eea6d5f3a.pdf
- Software Engineer, Platform Systems. Software Engineer, Platform Systems. https://openai.com/careers/software-engineer-platform-systems-san-francisco/
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Training Performance Engineer. Training Performance Engineer. https://openai.com/careers/training-performance-engineer-san-francisco/
- xAI Frontier Artificial Intelligence Framework. xAI Frontier Artificial Intelligence Framework. https://media.x.ai/v1/website/xai-frontier-artificial-intelligence-framework-30-june-2026-f1f0c916.pdf
