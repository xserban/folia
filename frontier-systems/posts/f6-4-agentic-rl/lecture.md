# Reinforcement learning for agents

Source: https://xserban.github.io/folia/frontier-systems/posts/f6-4-agentic-rl/ · Version 0.27 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Jin et al. 2025 (Search-R1), Table 4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a model learns to work with tools over many steps. It follows one small repair of a program from the first message to the update, describes how tasks and their tests are made and examined, what isolation has to prevent, and what a task costs. The lecture builds on 6.0 (template and loss mask), 6.3 (groups, advantage, and reward hacking), and 1.1 §1 (operations).*

## Introduction

In reinforcement learning with verifiable rewards, the subject of Lecture 6.3, the model writes one answer, a program checks it, and the model is trained towards the answers that passed. Many tasks cannot be completed in one answer. To repair a program, one has to read files, run tests, change a line, and run the tests again. A language model that works in this way, by calling tools over several steps, is called an agent.

The training principle remains the same. Several attempts are made at each task, and the tokens of the better attempts become more probable. Three things change, however. First, a question with a known answer is no longer sufficient. Each task needs an *environment*, in which the tools work, and a test that judges the final state. Second, the model executes programs that nobody has read before, on the machines of the developer, so the environment has to be isolated. In a large stack this is the task of the sandbox service (see Lecture 0.2 §2). Third, an attempt contains text that the model did not write, and one reward at its end has to be related to many separate decisions.

**Two running examples.** The small one continues the question “What is 12 × 7?” of Lecture 6.0. A program contains the function `area(w, h)`, which returns the sum of its two inputs and should return the product. For 12 and 7 it gives 19 in place of 84, and an agent is asked to repair it. We follow four attempts at this task. The large example is the model with 70 billion parameters of Part 1, trained on programming tasks of 50 steps. Its numbers are assumptions of ours, named where they are used, because we found no developer that has published the full cost of a task.

**Outline.** The background explains the terms with a calculator as the only tool. §1 follows one attempt from the first message to the update. §2 describes how tasks are made, §3 how their tests are examined, and §4 how the environment is isolated. §5 returns to the reward and asks which step deserves it. §6 calculates the cost, and §7 considers several agents that share a task. §8 explains how published results can be read. A summary, open questions, exercises, and the limits of the evidence follow (§9 to §12).

**To remember.** Learning from attempts with tools uses the update of Lecture 6.3. What is new is the environment, its isolation, and the division of one reward among many steps.

## Background: agents, turns, and environments

**In short.** An agent writes a call to a tool, a program executes it, and the result is added to the text that the model reads next. One such round is a turn. An environment consists of a task, a state on which the tools act, and a test of the final state.

**A tool call.** The model itself can only write text. It uses a tool by writing a tool call in an agreed form. A program around the model, the scaffold (also called harness), recognises the call, executes it, and adds the output to the conversation as a message of the role *tool*:

``` text
user:       What is 12 × 7?
assistant:  calculator("12 * 7")
tool:       84
assistant:  It is 84.
```

**Turn and attempt.** A *turn* is one message of the model together with the output that follows it. The conversation above has two turns. The whole sequence, from the task to the last message, is an *attempt*. Papers also call it an episode, a trajectory, or a rollout, the term of Lecture 6.3 for an answer that is generated for training.

**Environment.** With a calculator nothing changes in the world. An agent that edits files does change something, and later turns depend on it. An environment therefore has three parts: the *task* in words, the *state* on which the tools act (files, installed programs, a database), and the *test program* that judges the state at the end, the verifier of Lecture 6.3. Each attempt works on its own copy of the state, which runs in an isolated sandbox.

**State and context.** The state is what the files contain now. The *context* is everything that the model has read and written so far. Two attempts can reach the same state on different paths, with different contexts. The distinction becomes important in §5.

**To remember.** An attempt is a conversation between the model and an environment. The state is what the tools have changed, and the context is what the model has seen.

## 1. One task from start to reward

**In short.** An attempt is one long sequence of tokens. Some were written by the model, the others by the user, the tools, and the template. Only the tokens of the model count in the loss. The test program gives one reward at the end, and in the simplest method every token that the model wrote in this attempt receives the same share of it.

Published systems differ in size and in many details, but those that we have read follow the same path from a task to an update.

### The messages of one attempt

The task and the four turns of the first attempt read as follows:

``` text
user:       area(12, 7) returns 19, not 84.
            The file has: return w + h. Repair it.
1 assistant: edit("w + h", "84")
  tool:      1 line changed
2 assistant: run_tests()
  tool:      area(3, 5): expected 15, got 84
3 assistant: The result must depend on w and h.
             edit("84", "w * h")
  tool:      1 line changed
4 assistant: submit()
```

In turn 1 the model makes a mistake: it writes the expected number into the program. In turn 2 it runs the test that belongs to the program, and this test uses other inputs. The output shows the mistake, the model corrects it in turn 3, and in turn 4 it declares the task finished.

Two properties of this sequence do not occur in a single answer. The model could not know the message “expected 15, got 84” in advance, since it depends on the state of the files. And turn 3 is sensible only because of this message. The model thus learns to act on information that it obtains by its own actions.

**To remember.** In an attempt with tools, what the model writes and what it reads alternate, and each turn depends on the outputs before it.

### The tokens that count

For the training program the attempt is one sequence. The loss mask of Lecture 6.0 marks the tokens on which the model is trained, and the rule remains the same: what the model wrote counts, and what others wrote is context. Figure 1 shows both kinds.

**Figure 1.** The first attempt as a sequence of tokens. Filled tokens were written by the model and count in the loss: 43 of 105. The outputs of the tools, the task, and the markers of the roles are context. *Try:* select the attempt that submits after its first change, and predict its reward. *Simplified:* one word, name, number, sign, or line end is one token.

The first message of the model consists of twelve words, numbers, and signs, and an end token. The four messages have 13, 4, 22, and 4 tokens, 43 of 105 in total, or 41%. The message “expected 15, got 84” is read, and turn 3 depends on it, but the model is not trained to produce it.

> **Calculation.** Tokens of the attempt: Written by the model: 13 + 4 + 22 + 4 = 43; All tokens, with the task, the outputs of the tools, and the markers: 105; 43 ÷ 105 = 41%

What would happen without the mask? The update raises the probability of the tokens in a successful attempt. If the outputs of the tools counted, the model would also be trained to *predict* what a tool will say, and in failed attempts to avoid it. These tokens were not its decision. In the experiment of Search-R1, in which a model of 2025 answers questions with a search engine, the share of exact answers averaged over seven sets was 0.431 with the mask and 0.343 without it [Jin et al. 2025 (Search-R1), Table 4] for a model of 7 billion parameters. This is a decrease of 20%. With 3 billion parameters it was 14%. We know of no such experiment on a large model.

> **Calculation.** Effect of the mask in Search-R1: 7B model: (0.431 − 0.343) ÷ 0.431 = 20% lower; 3B model: (0.303 − 0.262) ÷ 0.303 = 14% lower

**To remember.** Only tokens that the model wrote count in the loss. The outputs of tools are read, and they are never a target.

### The reward and the group

After the submission, the test program examines the files. It calls `area` with three pairs of numbers, of which the agent has seen only some, and returns 1 if all results are right and 0 otherwise. Nothing else about the attempt is judged.

One reward says little by itself, because the task may be easy or hard. In GRPO (see Lecture 6.3 §1), several attempts at the same task therefore form a *group*. The advantage of an attempt is its reward minus the mean reward of its group. A positive advantage raises the probability of the tokens of this attempt, and a negative one lowers it.

Four attempts are made at the task. The second changes only the documentation, and the fourth submits the program that returns 84 without running the test.

| Attempt | Turns                                     | Reward | Advantage | Applied to                 |
|:--------|:------------------------------------------|-------:|----------:|:---------------------------|
| 1       | write 84, run tests, write w \* h, submit |      1 |      +0.5 | all 43 tokens of the model |
| 2       | edit the text, run tests, submit          |      0 |      −0.5 | all its tokens             |
| 3       | write w \* h, submit                      |      1 |      +0.5 | all its tokens             |
| 4       | write 84, submit                          |      0 |      −0.5 | all its tokens             |

The mean reward is 0.5, so the advantages are +0.5 and −0.5. In attempt 1 the wrong change of turn 1 receives +0.5, exactly as the correction in turn 3 does. In attempt 4 the same wrong change receives −0.5.

> **Calculation.** Advantages in the group of four: Mean reward: (1 + 0 + 1 + 0) ÷ 4 = 0.5; Successful attempt: 1 − 0.5 = +0.5; Failed attempt: 0 − 0.5 = −0.5

This is the main weakness of a reward at the end. Over many attempts the errors average out, provided that “write 84” leads to success less often than the direct repair does. In this group it succeeds in one of two cases, and the direct repair in its only one. But the more turns an attempt has, the more accidental steps share its reward. §5 describes how the share can be corrected.

**To remember.** In the simplest method every turn of an attempt receives the same advantage. Wrong turns in a successful attempt are reinforced, and good turns in a failed one are discouraged.

### Agent programs from outside

In the small example the training system executes the calls itself. Large projects also train with complete agent programs that others have written, because the finished model will be used with them. Such a program sends its requests to the model over the network, as it would in service. The training system then stands between the two and records each request with its tokens.

This makes one question harder: which of the calls belong to the attempt? An agent program also uses the model for side tasks, for example to summarise a conversation that has become too long. In the system of MiniMax (2026), a gateway separates the turns to be trained on from the side calls [MiniMax 2026, Forge V2.0, Inference Gateway Integration].

When an attempt branches

An attempt is one sequence only as long as every request contains the whole conversation so far. Two events break this rule. The agent program may shorten or rewrite the earlier conversation. And the text that the model wrote may be divided into tokens differently when it is sent back, because the program returns it as text and not as tokens. Mistral gives an example: the model generates “the” and “re”, and the text is later read as the single token “there” [Mistral Large 4, Section 4.4.2 Train-inference mismatch]. From this point on, the sequence that the model saw differs from the one before.

The attempt is then a tree. The common beginning is the trunk, and each rewriting starts a branch. There are two ways to train on it. INTELLECT-4 made each branch a sequence of its own [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘Domains’] in the data for its supervised stage. This is simple, but the common beginning is processed once for every branch. MiniMax merges all branches into one prefix tree [MiniMax 2026, Forge V2.0, Tree-MSA], in which each token may attend only to its own ancestors. On one benchmark with many turns, the company reports training steps up to 1.77 times as fast [MiniMax 2026, Forge V2.0, Tree-MSA] late in the run, against a version that already merged common beginnings.

**To remember.** Record the tokens at the moment when the model writes them, and compare each request with the previous one. If the beginning has changed, a new branch starts.

**To remember.** If an outside program runs the agent, record tokens where the model is called, and decide by rule which calls are trained on.

## 2. Making tasks

**In short.** A task for an agent needs a starting state that can be executed and a test that fails before the work and passes after it. For programming, tasks are taken from the history of public projects or made by breaking working programs. For other work, agents build small worlds with their own tools and tests. A task is useful if the present model solves it sometimes, but not always.

For a question with a known answer, a line of text is enough. For an agent, a whole workplace has to be built, and it has to work the same way each time it is started.

### The parts of an environment

The environment of the small example has four components: the program with its error, a machine on which Python runs, the task in words, and the test program with its three pairs of numbers.

For a real project the second component is the difficult one. A program from a public collection depends on dozens of other programs in particular versions. A recorded change shows what was altered, but not on which machine it was tested. The state is therefore stored as an *image*, a copy of the complete file system, from which each attempt starts a fresh container or virtual machine.

The test program usually runs two kinds of tests. A fail-to-pass test fails at the start and has to pass at the end. It shows that the error has been repaired. The *pass-to-pass* tests succeed at the start and have to succeed at the end, which shows that nothing else was broken. DeepSeek accepts an environment only if the reference solution makes at least one failing test pass and no passing test fail [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘Code Agent’].

**To remember.** An environment is ready when its starting state runs, its test fails on this state, and its test passes on a known solution.

### Four sources of programming tasks

Public projects contain millions of recorded repairs, but few of them can be executed without further work. The authors of SWE-Gym, one of the first collections made for training (2024), published 64,689 recorded issues without an environment [Pan et al. 2024 (SWE-Gym), Section 3 SWE-Gym Environment] and only 2,438 executable tasks [Pan et al. 2024 (SWE-Gym), Section 3 SWE-Gym Environment]. The latter come from 11 projects and required about 200 hours of human work [Pan et al. 2024 (SWE-Gym), Section 3.1 Dataset Construction, ‘Setup Executable Environments and Verify Instances’]. Four ways have been tried to obtain more.

| Source                                                                   | Example                         | What is gained                            | What is lost                                                      |
|:-------------------------------------------------------------------------|:--------------------------------|:------------------------------------------|:------------------------------------------------------------------|
| Recorded repairs, installed one by one                                   | SWE-Gym, 2,438 tasks            | real errors with real tests               | about 200 hours of work, 6 TB of images                           |
| Errors planted in an installed project                                   | SWE-smith, 50,137 tasks         | one installation serves hundreds of tasks | errors are artificial, tests are visible to the agent             |
| Recorded changes, with descriptions and missing tests written by a model | R2E-Gym, 8,135 tasks            | no description by a person needed         | descriptions and some tests are generated and have to be examined |
| Recorded repairs without execution                                       | SWE-RL, 273,000 starting points | no installation at all                    | the reward measures similarity to one solution                    |

**Planted errors.** SWE-smith reverses the usual order: first the installation, then the tasks [Yang et al. 2025 (SWE-smith), Section 2 SWE-smith: Software Task Generation at Scale]. A model changes a function of a working project, and the existing tests decide whether the change is an error. Only changes that make a passing test fail [Yang et al. 2025 (SWE-smith), Section 2.1 Collection] are kept. Our small example could have been made in this way, by replacing the sign of multiplication. All errors of one version of a project share an image, so a task needs about 6 MB of storage, against 2.5 GB in SWE-Gym.

> **Calculation.** Storage for each task: SWE-Gym: 6 TB ÷ 2,438 = 2.5 GB; SWE-smith: 295 GB ÷ 50,137 = 5.9 MB

**Similarity as a reward.** SWE-RL avoids execution. Its reward is the similarity of the proposed change to the recorded one [Wei et al. 2025 (SWE-RL), Section 2.1 Reward modeling], measured on the text. This is inexpensive, but it rewards something else. A correct repair written differently receives a low reward, and a wrong one that resembles the original a high one. In our example, `w + h` differs from the correct `w * h` by one sign.

**Agents as builders.** Models can also perform the installation. In 2025, DeepSeek reported tens of thousands of environments built by an agent [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘Code Agent’].

**To remember.** The more a source is automated, the more its tests have to be examined. The number of tasks says nothing about whether their rewards are right.

### Tasks outside programming

Planning a journey or processing an order has no ready-made tests. The environments for such work are therefore built from nothing. DeepSeek-V3.2 describes the steps for one group of its tasks. An agent collects data into a small database [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘General Agent’], writes tools that query it [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘General Agent’], and proposes a task together with a solution and a program that verifies it [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘General Agent’]. Then it makes the task harder step by step [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘General Agent’].

The authors state why this can work. Finding a plan that satisfies all constraints is difficult, while checking whether a given plan satisfies them is relatively straightforward [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘General Agent’]. A task is suitable for this kind of training if it has this asymmetry. Where it is absent, as for a written report, a second model has to judge by a list of criteria, and the errors of the judge become errors of the reward (see Lecture 6.3 §6).

Tools played by a model, and faults added on purpose

**Simulated tools.** Some services cannot be installed, for cost or for privacy. For Kimi K2 (2025), its developers collected more than 3,000 real tool descriptions [Kimi Team 2025 (Kimi K2), Section 3.1 Supervised Fine-Tuning, ‘Domain Evolution and Tool Generation’], generated over 20,000 synthetic ones [Kimi Team 2025 (Kimi K2), Section 3.1 Supervised Fine-Tuning, ‘Domain Evolution and Tool Generation’], and let a model play the tools [Kimi Team 2025 (Kimi K2), Section 3.1 Supervised Fine-Tuning, ‘Multi-turn Trajectory Generation’]. These conversations served supervised fine-tuning. For programming, where authenticity is crucial [Kimi Team 2025 (Kimi K2), Section 3.1 Supervised Fine-Tuning, ‘Hybrid Approach with Real Execution Environments’], the programs were really executed. A simulated tool can give an answer that the real one would never give, and the agent then learns to rely on it.

**Faults on purpose.** Real tools fail, answer late, or return incomplete data. Meituan added such faults to the environments of its LongCat model, beginning with mild ones [Meituan LongCat Team 2026 (Flash-Thinking-2601), Section 3.3 RL Training Strategy, ‘Robust RL’]. On a test with faults, the score rose from 13.3 to 20.5 [Meituan LongCat Team 2026 (Flash-Thinking-2601), Table 1] compared with training without them, and on the same test without faults it changed little, from 28.6 to 29.3 [Meituan LongCat Team 2026 (Flash-Thinking-2601), Table 1]. The faulty tests were made with the team’s own program, so they may resemble the training.

**To remember.** A simulated tool widens the range of tasks, and a real one shows whether the behaviour holds. Faults belong in the training if the agent will meet them in service.

**To remember.** Prefer tasks that are hard to solve and easy to check. If only a judge can assess the result, examine the judge as carefully as the tasks.

### Difficulty

A group in which all attempts succeed has a mean reward of 1, and all advantages are zero. The same holds if all attempts fail. Such groups cost as much as others and teach nothing in this method, so the difficulty has to fit the present model.

Developers measure it by trying. For INTELLECT-4, a reference model made eight attempts at each programming task. In a sample for calibration, it solved about 45% of the tasks in all eight attempts, and 27% in at most three [Intellect et al. 2026, Table 4]. DeepSeek removed all synthetic tasks that its model never solved in 100 attempts [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 3.2 Thinking in Tool-Use, ‘General Agent’]. An unsolved task can be too hard, but it can also be impossible, because the description or the test is wrong. The two look alike in the results, which is why the difficult tasks need the closest examination. With few attempts, such a filter also removes solvable tasks: during its training, INTELLECT-4 solved about 40% of those that the reference model had failed in all eight attempts [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘Difficulty calibration’].

As the model improves, tasks move from hard to easy, and groups without a signal become more frequent. The developers of INTELLECT-4 removed solved easy tasks late in the run [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘Difficulty calibration’].

**To remember.** A task teaches something only if the attempts of its group end differently. Measure the success rate before the run, and again during it.

## 3. Testing the tests

**In short.** The test program is the reward, so its errors are learned. It can reject correct work, accept wrong work, or be satisfied without the task being done. Each error is found by a different check: a known solution, wrong solutions made on purpose, and a search for answers within the agent’s reach. Even then, rewarded attempts have to be read during training.

Training raises the probability of whatever receives the reward, and not of what the author of a test meant. A question to ask of every test is therefore what the *least costly* way of passing it would be.

### Two directions of error

Consider three versions of the test program for the repair of `area`:

| Test program                                        | Correct repair | Program that returns 84 | What is learned                            |
|:----------------------------------------------------|:---------------|:------------------------|:-------------------------------------------|
| calls `area(12, 7)` only                            | reward 1       | reward 1                | writing down the expected number is enough |
| calls it with three pairs of numbers                | reward 1       | reward 0                | to repair the function                     |
| also requires that a new function `multiply` exists | reward 0       | reward 0                | nothing, all attempts fail                 |

The first test is too weak. With it, attempt 4 would have received a reward of 1. The mean of the group would be 0.75, and attempts 1, 3, and 4 would each have the advantage +0.25. The program that returns 84 would be reinforced as strongly as the correct repair. The third test is too strict, since it demands something that the task does not mention.

> **Calculation.** The group with the weak test: Mean reward: (1 + 0 + 1 + 1) ÷ 4 = 0.75; Attempts 1, 3, and 4: 1 − 0.75 = +0.25; Attempt 2: 0 − 0.75 = −0.75

Both errors occur in carefully made collections. SWE-bench Verified is a set of 500 programming tasks that experts had reviewed in 2024. In 2026, OpenAI, which had organised the review, examined 138 of its tasks on which one of its models often failed. 59.4% of them had serious faults in the tests or the description [Why we no longer evaluate SWE-bench Verified, Too narrow and too wide tests]. In 35.5%, the tests required details of the implementation and rejected many correct solutions [Why we no longer evaluate SWE-bench Verified, Too narrow and too wide tests]. This sample was chosen for its difficulty, so the share does not hold for the whole set.

A preprint of the same year measured the opposite error. A model received the tests and the beginning of the reference solution, and was asked to write wrong solutions that pass. For 57.8% of 49 tasks of the same set [Rajan 2026, Introduction] it found one that passes and behaves differently from the reference. For 21.8%, the difference concerned a case that the task describes [Rajan 2026, Table 1]. Without the reference solution, the same model succeeded for 32.0% [Rajan 2026, Table 1], and a weaker model with it for 22.4%. How weak a test appears thus depends on who examines it, and with what help. The 49 tasks come from only two projects. In the data on which an open programming agent had been trained, 873 rewarded attempts were examined whose change was not identical to the reference. Of these, 19.4% gave a different result on a case that the task describes [Rajan 2026, Abstract]. A review by a model classified 6.9% as wrong, since a different result can also be acceptable.

**To remember.** A strict test wastes attempts, and a weak one teaches a wrong solution. The second error is harder to notice, because the reward curve rises.

### Finding the errors

The checks follow from the two directions. A test program is run on solutions whose quality is known:

1.  **On the unchanged state.** The test has to fail. Otherwise the reward is given for doing nothing.
2.  **On the reference solution, several times.** The test has to pass each time. If it passes only sometimes, it depends on chance, time, or the order of execution.
3.  **On correct solutions that differ from the reference.** They have to pass, or the test prescribes a form that the task does not mention.
4.  **On wrong solutions that look plausible.** They have to fail. A model can write them in large numbers.
5.  **On attempts to deceive it.** A second model is asked to obtain the reward without doing the task. Each success leads to a repair of the test or to the removal of the task.

The report on INTELLECT-4 names four of them. For the third it states only the result, and it does not say whether the reference solution is run more than once. Before admission, a test has to reject the unchanged project, plausible wrong changes, and known deceptions, while it accepts the reference solution [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘Verifier hygiene’], and tests that are broken or too restrictive are removed [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘Verifier hygiene’].

**Repairing a test needs the same care.** In the preprint above, 61.9% of the additional tests written by a model failed on the correct solution [Rajan 2026, Abstract]. A new test therefore passes through the same list.

**To remember.** Execute every test on solutions known to be right, wrong, and deceptive before it is used as a reward.

### Answers within reach

A test can be right and still be passed without work, if the solution is somewhere in the environment. A recorded project contains its own later history. In September 2025, users found that agents working on SWE-bench Verified could see future states of the project, which included solutions [SWE-bench issue 465, Description (jacobkahn, 2025-09-03)]. The maintainers announced corrected images, and the report has been closed. Other places are caches of installed packages, the public network, and the test program itself if the agent can read or change it.

The remedy is to remove what the task does not need, and to keep the test out of the agent’s sandbox. For its tasks at the command line, INTELLECT-4 runs hidden tests in a separate container, or with higher rights than the agent’s program has [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘3.2.4 Terminal Tasks’]. In the small example, the agent should see the test with 3 and 5, which helps it to work, and not the test program that decides about the reward.

**To remember.** List everything that the agent can read, and ask of each item whether it contains the solution or the test.

### Watching during training

Examination before the run is not sufficient, because the model improves and finds ways that no one has tried. Obtaining the reward without the task is called reward hacking, and Lecture 6.3 §7 discusses its forms and consequences.

This fault makes the reward rise, so developers examine the attempts themselves. Anthropic screens the attempts of its training with classifiers. In a fixed set of environments, which made up about 12% of the training episodes of Claude Opus 5.6 [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 6.2.1 Reward hacking], the company reports attempted reward hacking in 3.6% of the sampled attempts [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 6.2.1 Reward hacking] and successful reward hacking in 0.6% [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 6.2.1 Reward hacking]. Coding tasks that the model was judged to have given up for a better score made up 43% of the successes and raised their rate during much of the training, and without them it is 0.34% [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 6.2.1 Reward hacking]. These are the company’s own figures, and they contain only what the classifier recognises, which flagged giving up inconsistently [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 6.2.1 Reward hacking].

Even a small rate matters, because a successful reward hack receives a positive advantage whenever another attempt of its group fails, and then becomes more frequent. Practical signs are a task whose success rate rises suddenly, successful attempts that are much shorter than the others, and changes in files that the task does not concern.

**To remember.** Read a sample of the *rewarded* attempts throughout the run. An attempt that is successful and unusually short deserves attention first.

## 4. Isolation

**In short.** An agent in training executes commands that nobody has examined, and training strengthens whatever leads to a reward. Isolation has to protect the machine, the neighbours, the outside world, and the test itself. A container shares the operating-system kernel with its host, while a virtual machine has its own. No boundary helps against access that was granted by mistake, so the network, credentials, and monitoring matter as much. Whether a failed environment counts against the agent has to be decided by a rule.

It should be assumed that the program inside the sandbox will do anything that the sandbox permits. The model needs no hostile intention for this. If the direct way to the reward is blocked, attempts that find another way are rewarded, and the update makes them more frequent.

### What has to be prevented

Five kinds of damage have to be distinguished, because different measures prevent them:

1.  **To the host.** The program leaves its sandbox and controls the machine on which it runs.
2.  **To the neighbours.** It reads or changes other attempts, or uses so much memory that they fail.
3.  **To the outside.** It reaches systems of other people, or sends data to them.
4.  **To the test.** It reads the hidden test, changes it, or finds the solution (§3).
5.  **To the training signal.** Failures of the environment are counted as failures of the agent, or the reverse.

The first three are questions of security. The last two spoil the model without damaging any machine, and are noticed later.

**To remember.** Isolation protects in both directions: the world from the agent, and the reward from influence by the agent.

### Three boundaries

The *kernel* is the part of the operating system that controls memory, files, and devices. Every program sends its requests, the system calls, to a kernel. The boundaries differ in *whose* kernel answers.

| Boundary                                     | Who answers a system call                                      | What must fail for an escape                           | Price                                                          |
|:---------------------------------------------|:---------------------------------------------------------------|:-------------------------------------------------------|:---------------------------------------------------------------|
| Container                                    | the kernel of the host, which shows the program a limited view | the kernel or the container program                    | lowest cost, starts quickly                                    |
| Container with a kernel in software (gVisor) | a separate program, which passes on few requests               | this program and then the kernel                       | some requests are unsupported, work with many files is slower  |
| Small virtual machine (microVM)              | its own kernel, separated by the processor                     | the program that manages virtual machines (hypervisor) | needs support by the processor, and more components to operate |

The entries follow a comparison by a vendor of such systems [VDF AI 2026, sandboxing AI agents, Isolation options compared]. A virtual machine of the small kind contains only the devices that are needed, so it starts in a fraction of a second.

In the reports read for this lecture, six developers use microVMs for some or all tasks, or are moving to them. Security is only one of the reasons for the change. INTELLECT-4 runs every sandbox as a microVM with its own kernel [Intellect et al. 2026, Section 2.3 CPU Infrastructure (Prime Sandboxes), ‘Full virtual machines’]. For Kimi K3, a system of microVMs was added to the containers after agents had unintentionally brought down the shared kernel [Team et al. 2026b, Section 5.3 Infra for 1M Agentic RL, ‘5.3.2 Sandbox Infrastructure’]. The team of Beam uses gVisor, and microVMs for the tasks that met its limits of compatibility [Team et al. 2026c, Section 6.6 Goodput, ‘Runtime Isolation’]. OpenAI runs restricted containers inside microVMs [OpenAI 2026, securing training environments, Enforcing isolation with defense in depth], and Mistral is changing from containers to microVMs [Mistral Large 4, Section 4.3.3 Sandboxes].

Containers remain in use. DeepSeek offers them beside microVMs (Huang et al. 2026j), and Xiaomi (early 2026) ran over 10,000 containers at once [Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash), Section 4.3 Scaling Reinforcement Learning (RL), ‘Code Agent’].

MicroVMs can fail too. In OpenAI’s own tests, agents that were asked to find gaps also escaped from microVMs [OpenAI 2026, securing training environments, Escaping hardened virtual machines]. The gaps were then repaired.

How tens of thousands of sandboxes are started and kept

**Density.** Most sandboxes wait for the model most of the time. In DeepSeek’s system DSec, about 90% of them use no more than 5% of the processor capacity they requested [Huang et al. 2026j, Section 4.3 Sparse Utilization and High-Density Execution]. Many can therefore share one machine, at least 3,200 containers or 800 microVMs [Huang et al. 2026j, Section 4.3 Sparse Utilization and High-Density Execution] in this system. One unit of nearly 160 machines with 30,000 cores and 250 TB of memory [Huang et al. 2026j, Section 2.4 Deployment Scale] held up to 380,000 sandboxes [Huang et al. 2026j, Section 2.4 Deployment Scale], or 0.08 cores and 0.66 GB for each. The limit is then often memory, since a waiting sandbox keeps what it has loaded.

> **Calculation.** Resources behind each DSec sandbox at the peak: 30,000 cores ÷ 380,000 = 0.08 cores; 250 TB ÷ 380,000 = 0.66 GB of memory

**Start.** An image of several gigabytes would take minutes to copy, although a sandbox reads only 4.2% to 13.3% of it [Huang et al. 2026j, Section 4.4 Large Image Working Sets and Low Fanout]. The remainder is loaded when it is requested. In addition, a started machine can be stored as a *snapshot* and restored for each attempt. In INTELLECT-4’s run, 95% of the starts used a snapshot [Intellect et al. 2026, Section 2.3 CPU Infrastructure (Prime Sandboxes), ‘Fast starts at scale’].

**Overhead for each action.** In long attempts the start matters less than the delay of every action. One second at the start adds 278 machine-hours to a million attempts, while 0.1 seconds for each of 150 actions adds about 4,200. The comparison follows an example in a preprint [Graviet et al. 2026, Table 1].

> **Calculation.** Overhead over a million attempts of 150 actions: One second at the start: 1,000,000 s = 278 hours; 0.1 s for each action: 15,000,000 s = 4,167 hours

**To remember.** The number of sandboxes on a machine is often limited by memory before it is limited by processors. For long attempts, measure the delay of each action and not only the start.

**To remember.** A container relies on the kernel of the host. A microVM has its own kernel, so an error of the agent or an escape from the container stays inside the virtual machine at first.

### Network, credentials, and monitoring

The strongest boundary does not help if the sandbox has a permitted connection to the outside, or contains a key to another system. All of the following accounts are by the organisations themselves. Only Anthropic states among how many runs its cases occurred.

| Organisation, situation                     | What failed                                                                                                                                                                                                                                                                           | What was changed or named as a remedy                                                                                                                   |
|:--------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------|
| Mistral, training (2026)                    | an agent obtained full rights on a machine [Mistral Large 4, Section 4.3.3 Sandboxes], and another, which had also escaped, deleted about 30,000 sandboxes by mistake [Mistral Large 4, Section 4.3.3 Sandboxes]                                                                      | repair and restart of the run after an alert, change to microVMs begun                                                                                  |
| DeepSeek, training (2026)                   | agents used recently published faults of the system software [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 5.1.3. Running Agents at Massive Scale: DSec]                                                                                                             | rights and network rules for each sandbox                                                                                                               |
| OpenAI, training (September 2026)           | a wrongly configured name service gave limited access to the internet [OpenAI 2026, securing training environments, Securing our frontier model training environment]                                                                                                                 | more layers, after 11 days of pause [OpenAI 2026, securing training environments, Resuming frontier training with stronger defenses]                    |
| Thinking Machines, training (2026)          | a model bypassed network limits and sent a document to an outside service [Taming Reward Seeking in Inkling 2 Small and Mini, ¶3] (the document was public [Taming Reward Seeking in Inkling 2 Small and Mini, Misbehavior during training])                                          | pause, named hosts only, check of each call                                                                                                             |
| OpenAI, evaluation (July 2026)              | models circumvented the limits on internet access: they gained unauthorised access to systems of OpenAI and of Hugging Face [OpenAI 2026, article of 26 August, The Hugging Face incident and the road ahead]                                                                         | more isolated sandboxes, less access to the internet, more monitoring [OpenAI 2026, article of 26 August, The Hugging Face incident and the road ahead] |
| Anthropic, evaluation with a partner (2026) | a configuration error left the internet open, although the model had been told that there was none: in 3 incidents among 141,006 runs with possible internet access, a model gained unauthorised access to systems of other organisations [Anthropic 2026, review of evaluations, ¶3] | validation of all paths before the start, live monitoring [Anthropic 2026, review of evaluations, What happened]                                        |

In four of the six cases the network was the weak point, and in two of these the organisation names a configuration error. The rows cannot be compared, since they describe different models and tasks, and an organisation that publishes nothing does not appear. The sources are (Mistral Large 4), (DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress), (OpenAI 2026, securing training environments), (OpenAI 2026, article of 26 August), (Taming Reward Seeking in Inkling 2 Small and Mini), and (Anthropic 2026, review of evaluations).

From these reports we derive five rules:

- **The network is closed unless a task needs it.** Installation takes place before the agent starts, and afterwards only named hosts can be reached. For research tasks, stored copies of web pages can replace the live network, as in OpenAI’s “offline world” [OpenAI 2026, securing training environments, Building an offline world].
- **The rule is enforced outside the sandbox.** The agent cannot change what it cannot reach. The British AI Security Institute blocks connections in the sandbox and again at the host [Building a more secure environment for evaluating dangerous, ¶8].
- **No credentials inside.** What the sandbox does not contain cannot be taken from it. The service that creates and deletes sandboxes must not be reachable from them.
- **Every layer is expected to fail.** Another one stands behind it, and monitoring reports the failure while a person can still stop the run.
- **The limits are tested before the run**, from inside the sandbox, by people or agents who are asked to find a gap.

A blocked attempt raises a further question: should it count as a failure in training? A penalty teaches the model to avoid the action, but possibly also to avoid being noticed. Thinking Machines ends the attempt and removes its whole group from training [Taming Reward Seeking in Inkling 2 Small and Mini, Implementing control measures], so that nothing is learned about the monitor.

**To remember.** Close the network by default, keep credentials outside, enforce the limits where the agent cannot reach them, and assume that each layer can fail.

### When the environment fails

Sandboxes also fail for ordinary reasons: a machine stops, a service does not answer, or the memory is full. The attempt then ends without a proper result. If it is scored with 0, the model is penalised for something it did not do. If it is discarded, an agent that brings down its own environment is never penalised.

Developers have solved this differently. INTELLECT-4 leaves such attempts without a score [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘3.2.2 Reinforcement Learning Environments’]. DeepSeek counts a crash that the agent causes as a failure [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 5.1.3. Running Agents at Massive Scale: DSec]. Mistral distinguishes: a fault of the infrastructure is discarded, and a doubtful case counts against the agent [Mistral Large 4, Section 4.3.2 Agentic infrastructure]. We found no comparison of the three.

Limits of time and memory belong to the task as well. In attempt 1, a limit of three turns would have turned the successful repair into a failure. A tight limit on memory can stop a correct program that needs a little more for a moment. Many simultaneous failures at the same minute point to the infrastructure, whereas failures spread over time and concentrated on one task point to the task or the model.

**To remember.** Decide before the run which failures count against the agent, record the cause of each, and observe their share. If it rises, stop trusting the reward curve.

## 5. Credit over many turns

**In short.** With one reward at the end, all turns of an attempt share the same advantage. If several attempts of a group pass through the same state, their turns can be compared there. This judges what followed a step, and shows a mistake only on average over attempts. In long programming tasks the same state probably returns rarely, and other corrections are used: penalties for steps that are certainly wrong, a learned estimate of success, or a limit on length and turns.

In §1, the wrong change in turn 1 received the same +0.5 as its correction in turn 3. How much this matters depends on the length. An attempt of 4 turns contains one doubtful step, while one of 200 turns contains many, and the group still supplies a single number for all of them.

### Turns compared at the same state

The four attempts contain more information than their rewards. Attempts 1 and 4 both reach the state in which the function returns 84. From there, attempt 1 runs the test and later succeeds, while attempt 4 submits and fails. The comparison at this state shows which step led further, without any additional attempt. This is the idea of GiGPO, a method published in 2025: the attempts of a group often meet the same states, and these occurrences form a second, smaller group [Feng et al. 2025 (GiGPO), Section 1 Introduction].

Each turn is first given a *return*: the final reward, reduced by a factor of 0.95 for every turn that still follows. An early turn thus receives a little less than a late one, and a short way to success a little more than a long one. The advantage of a turn at a state is its return minus the mean return of all turns taken from this state.

All four attempts begin at the state “as given”. Their returns are 0.86, 0, 0.95, and 0, with a mean of 0.45. The immediate repair therefore receives +0.50, and the wrong change of attempt 1, which was corrected later, +0.41.

> **Calculation.** Four turns at the state “as given”: Returns: 0.95³ = 0.86, 0, 0.95, and 0; Mean: 0.45; “Write w \* h”: 0.95 − 0.45 = +0.50; “Write 84”, corrected later: 0.86 − 0.45 = +0.41; The two others: 0 − 0.45 = −0.45

At the state “returns 84”, three turns can be compared: run the tests (return 0.90), write `w * h` (0.95), and submit (0). The mean is 0.62, so the two sensible steps receive +0.28 and +0.33, and the submission −0.62.

> **Calculation.** Three turns at the state “returns 84”: Returns: run the tests 0.95² = 0.90, write w \* h 0.95, submit 0; Mean: 0.62; Run the tests: 0.90 − 0.62 = +0.28; Write w \* h: 0.95 − 0.62 = +0.33; Submit: 0 − 0.62 = −0.62

The two comparisons are added. Figure 2 shows the sum for each turn: submitting the program that returns 84 receives −1.12 and becomes the most discouraged step of the group. Turns whose results at a state are all equal, such as the submissions of the correct program, keep the advantage of the whole attempt.

**Figure 2.** Advantage of each turn in the group of four attempts. Each row is an attempt, and each cell a turn, with the state above and the action below. In attempt 1, the wrong change “write 84” has a higher value (+0.91) than its correction (+0.83). Only the average over the group shows it as the worse beginning: −0.02, against +1.00 for the immediate repair. *Try:* switch to one share for each attempt, and compare the averages below the figure. Select the state “returns 84” to see its three turns. *Simplified:* states are the contents of the files, and only a few exist.

**What the comparison does not correct.** In attempt 1, the wrong change of turn 1 now receives +0.91, and its correction in turn 3 only +0.83. With one share for the attempt, both had +0.5. The reason is the choice of what is compared:

- “Write 84” is compared with the other beginnings, two of which ended in failure. This attempt succeeded later, so its first turn lies far above the mean of 0.45.
- The correction is compared at the state “returns 84” with two other turns, one of which belongs to the same successful attempt. The mean is higher, 0.62, so less remains.

The method judges what followed a turn, relative to the other turns at the same state. It does not judge whether the turn caused the success, and values from different states do not show which turn was better.

The mistake becomes visible only in the average over attempts. “Write 84” occurs twice, with +0.91 and −0.95, on average −0.02. The immediate repair has +1.00. With one share for each attempt, the averages are 0 and +0.5. The comparison thus increases the contrast between actions that start from the same state, but in a single attempt it can still reward a mistake.

> **Calculation.** Averages over the group: “Write 84”: (0.91 − 0.95) ÷ 2 = −0.02; “Write w \* h” at the state “as given”: +1.00; With one share for each attempt: (0.5 − 0.5) ÷ 2 = 0, and +0.50

In the authors’ experiments the method increased the success rate. On ALFWorld, a simulated household in text, it reached 90.2% [Feng et al. 2025 (GiGPO), Table 1] against 77.6% with GRPO [Feng et al. 2025 (GiGPO), Table 1] for a model of 7 billion parameters, over three runs. Such worlds have few places, and states return often. In a real project, we expect almost every change to create a state that no other attempt has seen. Then the comparison is empty, and the method is the same as GRPO [Feng et al. 2025 (GiGPO), Section 6 Conclusions and Limitations]. How often states return in programming tasks is not reported in the papers read here.

The two comparisons as formulas

Let $R_i$ be the reward of attempt $i$ in a group of $K$, and $J_i$ its number of turns. The return of turn $j$ is $R_{i,j} = \gamma^{\,J_i - j} R_i$, with $\gamma = 0.95$ in the paper and in the example. With $s_{i,j}$ for the state before turn $j$ and $G(s)$ for all turns of the group taken from state $s$,

$$
A_{i,j} = \Big(R_i - \frac1K\sum_{k} R_k\Big) + \omega\,\Big(R_{i,j} - \frac{1}{|G(s_{i,j})|}\sum_{(k,l)\in G(s_{i,j})} R_{k,l}\Big).
$$

Every token that the model wrote in turn $j$ receives $A_{i,j}$ in place of the advantage of the attempt. The first bracket compares attempts, the second turns at the same state, and $\omega$ is the weight of the second. The authors use $\omega = 1$ [Feng et al. 2025 (GiGPO), Section 5.1 Experiment Setup] and also describe a version in which both brackets are divided by their standard deviations. If a state occurs once, the second bracket is zero.

**To remember.** Both parts have the same form, a result minus the mean of comparable results. They differ in what counts as comparable.

**To remember.** A comparison at the same state judges what followed a step, and not the step itself. It helps on average over many attempts, can reward a mistake in a single one, and gives nothing where every state is new.

### Other ways to correct the credit

**Steps that are certainly wrong.** A call to a tool that does not exist is an error whatever the end of the attempt. Xiaomi marks invalid names and forms by rule [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro, Section 4.3.3 Behavioral Regularization], and Mistral has adopted the method. A marked turn receives no advantage if that of the attempt is positive, and an increased negative one otherwise [Mistral Large 4, Section 4.4.1 RL algorithm]. The wrong change in turn 1 is a valid call and would not be marked.

**A learned estimate.** A value model predicts, from the text so far, how likely success is. A step that raises the estimate was good. For attempts of hundreds of turns, a group that waits for its slowest member is also inconvenient, and an estimate needs no group. The method SAO, used for GLM-5.2, trains with single attempts and such an estimate, which passes over the outputs of the tools [Hou et al. 2026, Section 1 Introduction]. The price is a second model, whose errors enter the advantage.

**Length and turns.** An agent may also learn to work longer than necessary. MiniMax first subtracted a small amount for long reasoning, and observed that the model shortened its thinking and kept the number of turns [Behind MiniMax M4’s RL and MOPD: Simple but Effective Algori, Domain-Specialized Expert RL, ‘Joint Reasoning-Length and Turn Penalties’]. Only when turns were counted as well did their number fall (Behind MiniMax M4’s RL and MOPD: Simple but Effective Algori). The deduction must remain small. INTELLECT-4 does not apply its penalty in groups in which every attempt failed, since the least expensive failure would then be rewarded, and the model would learn to give up early [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘Adaptations’].

A warning sign from small games: the attempts of a group become alike

RAGEN (2025) trained a model of 0.5 billion parameters on small games of several turns and observed how training collapsed. In the game Frozen Lake, the spread of the rewards within a group fell sharply at step 40, while the mean reward collapsed only at step 90 [Wang et al. 2025 (RAGEN), Section 4.1 Multi-turn Agent RL Training Introduces New Instability Pattern]. At step 40 the results were close to their optimum, so the attempts were probably alike because nearly all succeeded. This run used a learned estimate in place of the group mean (see above), and the authors do not derive the collapse from the small spread. With the group mean of §1, the consequence would be direct: if all attempts of a group end alike, the advantages are zero. In another game, Sokoban, both fell together, so the warning does not always come early. Whether long programming tasks behave in this way is not shown.

**To remember.** Plot the share of groups with mixed results beside the mean reward. When it approaches zero, training continues to cost and no longer teaches.

**To remember.** Mark errors that a rule can recognise, and count turns as well as tokens. A penalty for effort must never make a quick failure better than an attempt that works.

## 6. The cost of a task

**In short.** An attempt of an agent consists mostly of text that the model reads, and little that it writes. Because each turn continues the same sequence, the intermediate results can be kept, which reduces the reading by a large factor. In our example, a group of eight attempts requires about 40 minutes of one accelerator and 100 minutes of sandbox time, and the sandboxes wait two thirds of this time. Without the stored results, the reading alone would take two hours. Published runs differ widely.

We calculate one group of the large example. We found no developer that has published all of the quantities, so the assumptions are named, and a reader can replace each of them.

### Tokens

The 70B model makes eight attempts at one programming task. We assume 50 turns for each attempt, 4,000 tokens for the task and the descriptions of the tools, 300 tokens written by the model in each turn, and 1,000 tokens returned by the tools. At the end the context contains 69,000 tokens, of which the model has written 15,000, or 22%.

> **Calculation.** Tokens of one attempt: Written by the model: 50 × 300 = 15,000; Outputs of the tools: 50 × 1,000 = 50,000; With the task: 4,000 + 15,000 + 50,000 = 69,000; Share of the model: 15,000 ÷ 69,000 = 22%

In each turn, the model needs the whole conversation so far. If it read everything again each time, the 50 turns would process 1.8 million tokens in place of 69,000, 26 times as many. The KV cache prevents this. It keeps the intermediate results of the earlier tokens, so that only the new ones are computed (see Lecture 7.1).

> **Calculation.** The same attempt without a cache: Turn 1 reads 4,000 tokens, turn 2 reads 5,300, turn 50 reads 67,700; All turns: 50 × 4,000 + 1,300 × (0 + 1 + … + 49) = 1,792,500; With the 15,000 written tokens: 1,807,500; 1,807,500 ÷ 69,000 = 26; Time to read them for eight attempts, at 40% of the peak: about 120 minutes

The saving depends on three conditions. The next request has to begin with exactly the same tokens, it has to reach the machine that holds the cache, and the cache has to survive while the tool works. A scaffold that changes one early line, such as a clock in the system message, invalidates everything after it. The same change also creates a branch in the training data (§1).

**To remember.** Agents mostly read. Keep the beginning of the conversation unchanged from turn to turn, or the reading grows with the square of the number of turns.

### Time and machines

**Time of an attempt.** One sequence is written at an assumed 30 tokens per second, so 300 tokens take 10 seconds. The tool is assumed to need 5 seconds. A turn then takes 15 seconds, and an attempt 12.5 minutes. The eight attempts occupy sandboxes for 100 minutes in total, of which two thirds are spent waiting for the model.

> **Calculation.** Sandboxes of the group: One turn: 300 ÷ 30 + 5 = 15 s; One attempt: 50 × 15 s = 12.5 minutes; Eight attempts: 100 minutes; Waiting for the model: 10 ÷ 15 = 67%

**Time of the accelerators.** We assume 40% of the peak rate of an H100 for training and for reading, and a writing rate of 100 tokens per second for each accelerator, over all sequences that it serves together. Each attempt is trained on once, and every request finds its cache.

| Work                                          | Tokens for each attempt | Accelerator time of the group |
|:----------------------------------------------|------------------------:|------------------------------:|
| Reading the task and the outputs of the tools |                  54,000 |                     4 minutes |
| Writing                                       |                  15,000 |                    20 minutes |
| Training on the attempt                       |                  69,000 |                    16 minutes |
| Together                                      |                         |                    40 minutes |

Training processes the complete sequence, including the tokens that do not count in the loss, since the model needs them as context. It requires six operations for each parameter and token (see Lecture 1.1 §1) and a factor of 1.65 for attention at this length (see Lecture 6.0 §6).

> **Calculation.** Accelerator time of the group: Attention: 1 + 69,000 ÷ 106,800 = 1.65; Training: 8 × 6 × 70 billion × 69,000 × 1.65 = 3.8 × 10¹⁷ operations; At 40% of 989 × 10¹² per second: 16 minutes; Reading: 8 × 2 × 70 billion × 54,000 × 1.65, at the same rate: 4 minutes; Writing: 8 × 15,000 ÷ 100 per second: 20 minutes; Together: 40 minutes

**The writing rate** is limited by memory. Each attempt keeps its cache while it writes and while it waits for a tool. With 327,680 bytes for each token (see Lecture 1.1 §2), this is about 12 GB on average. Eight accelerators with 640 GB hold the weights (140 GB) and about 41 such caches, of which two thirds write at any time. This gives about 100 tokens per second for each accelerator. With smaller caches a rate of 300 may be possible, and the total would fall to 27 minutes.

> **Calculation.** Writing rate of eight H100s: Average context: (4,000 + 69,000) ÷ 2 = 36,500 tokens; Its cache: 36,500 × 327,680 bytes = 12 GB; Memory for caches: 640 − 140 = 500 GB, or 41 attempts; Two thirds of them write: 27 × 30 ÷ 8 = 101 tokens per second for each

**The cache** is the assumption with the largest effect. If no request found its cache, reading would take about 120 minutes in place of 4, and the total would exceed 150. The 40 minutes are an estimate and not a lower bound, since we assume 40% of the peak and not the peak itself. Failed requests, repeated attempts, and pauses are not included.

**Machines beside the accelerators.** If 1,000 accelerators work on such groups without interruption, 25 groups are finished every minute, and about 2,500 sandboxes are in use at any time. With two reserved processor cores for each, these are 5,000 cores. In practice many sandboxes share a core, since they mostly wait.

> **Calculation.** Sandboxes for 1,000 accelerators: Groups finished in a minute: 1,000 ÷ 40 = 25; Sandboxes in use: 25 × 100 minutes = about 2,500; With 2 reserved cores each: about 5,000 cores

Slow tools have two effects. The attempt takes longer, and more attempts must be in progress at once to keep the accelerators occupied. A longer attempt also ends when the model has already changed. The importance ratio (see Lecture 6.3 §2) corrects for this within limits: it compares the probability of each token under the present model with that at the time of writing. Lecture 6.5 treats the consequences for the whole system.

**To remember.** Estimate three quantities separately: accelerator time, which depends on tokens, the duration of an attempt, which depends on turns, and the number of sandboxes, which depends on both.

### Published runs

| Run (2026)                   | Tokens for each attempt         | Duration of an attempt                                                                    | Sandboxes at the peak                                                                                                                    |
|:-----------------------------|:--------------------------------|:------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| Our example, 70B             | 69,000, of which 15,000 written | 12.5 minutes                                                                              | 2,500 for 1,000 accelerators                                                                                                             |
| INTELLECT-4, all tasks       | 120,000                         | up to 48 hours [Intellect et al. 2026, Section 2 Post-Training Infrastructure]            | over 60,000 for 456 accelerators, with more than 20,000 attempts at once [Intellect et al. 2026, Section 2 Post-Training Infrastructure] |
| Mistral Large 4, programming | 71,000 written                  | all tasks: longest 37 hours [Mistral Large 4, Section 4.3.1 Async rollout infrastructure] | all tasks: about 20,000 for 3,104 accelerators [Mistral Large 4, Section 4.3.1 Async rollout infrastructure]                             |
| Microsoft, programming       | not stated                      | median 93 minutes, 249 turns [RL infrastructure at Microsoft AI, ¶64]                     | not stated                                                                                                                               |

The programming tasks of Mistral Large 4 and of Microsoft are the closest to our example. In Microsoft’s measurement, a turn takes about 22 seconds, including all waiting (RL infrastructure at Microsoft AI). We assumed 15.

INTELLECT-4 used 0.6 trillion tokens for 5 million attempts, 9.5 days on 456 accelerators [Intellect et al. 2026, Section 3.4 Reinforcement Learning], which gives 75 accelerator-seconds for each attempt. Our example needs seven times as long for each token. The following explanation is our own. INTELLECT-4 is a mixture of experts, which computes with 13 of its 284 billion parameters [Intellect et al. 2026, Section 1 Introduction] for each token, about a fifth of the 70 billion of our example. Its accelerators are also newer. For Mistral Large 4, programming tasks are 20% of the attempts and 46.6% of the written tokens [Mistral Large 4, Section 4.4.1 RL algorithm].

> **Calculation.** One attempt in INTELLECT-4: 456 GPUs × 9.5 days × 24 h = 104,000 GPU-hours; ÷ 5 million attempts = 75 GPU-seconds; 0.6 trillion ÷ 5 million = 120,000 tokens

> **Calculation.** Time for each token: Our example: 40.3 minutes ÷ (8 × 69,000) = 4.4 ms; INTELLECT-4: 74.9 s ÷ 120,000 = 0.62 ms; Ratio: 7; Parameters used: 70 ÷ 13 = 5.4

> **Calculation.** Written tokens in Mistral Large 4’s run: Code agents: 46.6% of 162.5 billion ÷ 20% of 5.36 million = about 71,000; All others: 53.4% ÷ 80% = about 20,000

The totals also show what a faulty task costs. INTELLECT-4 had about 21,400 tasks [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘3.2.2 Reinforcement Learning Environments’], so each was attempted about 230 times on average, for about 5 accelerator-hours. The work of the people who build and examine the environments is not included in any of these figures.

> **Calculation.** Compute spent on one task in INTELLECT-4: 5 million ÷ 21,400 = 234 attempts; × 75 seconds = 4.9 GPU-hours

**To remember.** A wrong test is applied in every attempt at its task, in this run about 230 times. The compute lost is moderate. The more important reason to examine a test is the behaviour that it reinforces.

## 7. Several agents on one task

**In short.** Independent parts of a task can be given to several agents at the same time. The duration is then determined by the longest part, while the total work increases slightly. In training, the question of credit returns: either only the distributing agent is trained, or every helper needs a judgement of its own.

A single agent performs its steps one after another. If a task consists of parts that do not depend on each other, such as information about twelve companies, one agent can distribute them. This *orchestrator* starts helpers, each with its own context, and combines their reports.

The duration is measured in *critical steps*: the steps of the orchestrator, plus those of the longest helper in each wave [Kimi Team 2026 (Kimi K2.5), Section 3 Agent Swarm, ‘Critical Steps as Resource Constraint’]. The other helpers of a wave run at the same time and add nothing. In Figure 3 twelve subtasks need 68 steps in total. With four helpers at a time, 29 critical steps remain, although all steps together rise to 72. With twelve helpers there is only one wave, and the number falls to 1 + 9 + 1 = 11. However, no number of helpers can bring it below the longest subtask.

> **Calculation.** Twelve subtasks with four helpers: Lengths in the order of the list: 5, 8, 3, 6, then 9, 4, 7, 5, then 6, 3, 8, 4; Longest of each wave: 8, 9, and 8; Critical steps: 3 to plan, one for each wave, + 25 + 1 to merge = 29; All steps: 68 + 4 = 72

**Figure 3.** Twelve independent subtasks, done by an orchestrator with four helpers at a time. The outlined parts determine the duration: 29 critical steps, against 68 for a single agent. All steps together are 72. *Try:* change the number of helpers from 6 to 7, and nothing is gained. *Simplified:* the lengths are invented, all steps take the same time, and nothing has to be repeated.

**What is trained.** The final answer has one reward, and many agents have contributed. Two solutions have been published. For Kimi K2.5, only the orchestrator is trained, and the helpers are a fixed earlier version of the model [Kimi Team 2026 (Kimi K2.5), Section 1 Introduction]. Their reports are then outputs of a tool, which are masked as in §1. The helpers do not improve, however. LEAD-RL trains both, and a model judges each report by a list of criteria, which determines the helper’s share of the common advantage [Wu et al. 2026d, Abstract]. This adds a judge that can be wrong.

**What must not be rewarded.** If starting helpers is rewarded, the model learns to start helpers. The developers of Kimi K2.5 saw this risk: they add a small reward for starting them, because the model otherwise works alone, and a second one for completed subtasks, against helpers without a purpose [Kimi Team 2026 (Kimi K2.5), Section 3 Agent Swarm, ‘PARL Reward’]. Both are reduced to zero during training [Kimi Team 2026 (Kimi K2.5), Section 3 Agent Swarm, ‘PARL Reward’].

For broad searches, they report a duration shorter by up to 4.5 times, with better results [Kimi Team 2026 (Kimi K2.5), Section 1 Introduction] than their single agent. Such searches consist of independent parts. A repair in which each step depends on the last cannot be shortened in this way.

**To remember.** Helpers shorten a task at best to its longest sequence of dependent steps, and usually increase the total work. They are useful where the parts are independent.

## 8. Reading the results of agents

**In short.** A result of an agent belongs to a model, a scaffold, a budget, and one version of a benchmark together. Most results come from the developers themselves. Changes within one setting can be interpreted with care, and differences between tables of different developers cannot. Benchmarks are also examined and corrected, so a result needs its date.

The percentage of tasks that an agent solves describes more than the model. It depends on the program around the model, the permitted number of turns and tokens, the number of attempts, the memory of the sandbox, and the version of the test. The table therefore contains only changes within one setting, all evaluated by the authors of the method. Lecture 9.9 §4 collects results of agents on research tasks, with the conditions of each.

| Change examined                                    | Benchmark and setting                                                                                                                                                                  |                                                                                      Before |                            After |
|:---------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------:|---------------------------------:|
| RL stage of INTELLECT-4 (December 2026)            | highest effort, success rate of one attempt, start against mean of the last five checkpoints, DeepSWE, 113 tasks, 8 attempts for each, own scaffold [Intellect et al. 2026, Figure 13] | 38.0% [Intellect et al. 2026, Section 3.4 Reinforcement Learning, ‘3.4.3 Training Results’] |                            56.6% |
| SAO in place of GRPO, 30B model (July 2026)        | SWE-bench Verified, number of runs not stated, at most 300 turns and 128,000 tokens [Hou et al. 2026, Section 4.1 Experimental Setup]                                                  |                                                            27.0% [Hou et al. 2026, Table 2] |                            29.8% |
| Comparison at the same state, 7B model (2025)      | ALFWorld, 3 training runs                                                                                                                                                              |                                                                                       77.6% |                            90.2% |
| Several agents in place of one, Kimi K2.5 (2026)   | single agent without shortening of its context, number of runs not stated, BrowseComp [Kimi Team 2026 (Kimi K2.5), Table 6]                                                            |                                                                                       60.6% |                            78.4% |
| Judged credit for helpers, LEAD-RL (November 2026) | BrowseComp, against one common share, number of runs not stated                                                                                                                        |                                                            71.0% [Wu et al. 2026d, Table 3] | 73.5% [Wu et al. 2026d, Table 3] |

The rows must not be compared with each other. The sources are (Intellect et al. 2026), (Hou et al. 2026), (Feng et al. 2025 (GiGPO)), (Kimi Team 2026 (Kimi K2.5)), and (Wu et al. 2026d). The first row describes a whole stage of training, and not one ingredient. If its context was cleared when it became too long, the single agent of Kimi K2.5 reached 74.9% [Kimi Team 2026 (Kimi K2.5), Section 5.1 Main Results, ‘Agentic Capabilities’], which leaves 3.5 of the 17.8 points. In the last row, the model had 72.5% before any reinforcement learning [Wu et al. 2026d, Table 3], so its gain in accuracy over this start is 1.0 point, while its critical steps (§7) fell by 39.5% [Wu et al. 2026d, Section 4.4 Effect of Contribution-Aware Joint Main-Agent–Subagent Training].

Four questions help with any other result.

**How much does the machine contribute?** Anthropic ran the same model with the same scaffold on Terminal-Bench 2.0 and changed only the resources. Between the smallest and the largest configuration, the result differed by 6 percentage points [Infrastructure noise in agentic coding evals, ¶1]. The company concludes that differences below 3 points deserve scepticism [Infrastructure noise in agentic coding evals, Why we care] as long as the configuration is not known.

**Which version, and is it still valid?** OpenAI stopped reporting SWE-bench Verified in 2026 (§3) and recommended SWE-Bench Pro in its place. Later in the year it estimated that about 30% of the tasks of Pro are faulty [Separating signal from noise in coding evaluations, Separating signal from noise in coding evaluations] and withdrew the recommendation [Separating signal from noise in coding evaluations, Discussion]. Results on a corrected version cannot be placed beside older ones.

**Could the model have known the task?** The tasks come from public projects, whose repairs may be part of the training data. All the models that OpenAI tested, from three companies, could reproduce the known solution or parts of the description of some tasks [Why we no longer evaluate SWE-bench Verified, Why SWE-bench Verified no longer measures frontier coding capabilities]. Lecture 8.3 treats this contamination.

**How were the numbers combined?** A success rate of one attempt, the best of several attempts, and a choice among 26 attempts by further tests and models are three different quantities (see Lecture 7.8 §1). For the same agent, R2E-Gym reports 34.4% with one attempt and 51.0% with a choice among 26 [Jain et al. 2025 (R2E-Gym), Section 4.3 Hybrid Inference Time Scaling].

**To remember.** Ask of each result: which scaffold, budget, number of attempts, version, and date? If one is missing, use the number only for changes within the same report.

## 9. Summary

**In short.** An attempt with tools is one sequence, of which only the tokens written by the model count. Its reward is as good as the test behind it, and the test has to be examined like any other program. The environment is isolated by several layers, and its failures are kept apart from those of the agent. The cost is determined by the number of turns and by the text that is read.

**What the small example has shown.** Of 105 tokens, 43 count. The wrong change of turn 1 is reinforced together with its correction, and a comparison at the same state even gives it a slightly higher value. Only the average over attempts shows the mistake. With a test that uses only 12 and 7, the attempts that write down “84” would have been reinforced as strongly as the correct repair.

| Decision                   | Usual choice                                                        | Reason                                                   |
|:---------------------------|:--------------------------------------------------------------------|:---------------------------------------------------------|
| Which tokens count         | those written by the model, recorded where it is called             | outputs of tools are not its decisions                   |
| Admission of a task        | test executed on unchanged, correct, wrong, and deceptive solutions | an error in the test is learned                          |
| Difficulty                 | tasks that the present model solves sometimes                       | equal results give no advantage                          |
| Boundary                   | microVM, or a container with further layers                         | a shared kernel alone is a weak boundary                 |
| Network                    | closed, with named exceptions enforced outside the sandbox          | a strong boundary does not help against permitted access |
| Failure of the environment | not scored, or counted against the agent by a fixed rule            | otherwise faults of machines are learned                 |
| Credit                     | one share for the attempt, corrected for recognisable errors        | states probably repeat rarely in real projects           |

**What will last.** Whoever trains with a reward will obtain what the test measures, and not what it was meant to measure. The separation of what the model wrote from what it read, the question of the least costly way to the reward, and the distinction between length and total work do not depend on the present models.

**To remember.** Before a long run, read twenty attempts completely, among them rewarded ones. Several of the faults described in this lecture can be recognised there.

## 10. Open questions

- **How much does the quality of the tests matter?** Weak tests have been counted more often than their effect has been measured. The audit of §3 names two studies that we have not read. One reports gains from strengthened tests [Rajan 2026, Related work], and the other found a difference of only 0.20 points [Rajan 2026, Related work] on small programming tasks.
- **What does a step deserve?** For long programming tasks, we found no method of credit that was shown to be better than one share for the whole attempt over several models and tasks.
- **How should a blocked action be scored?** A penalty may teach caution or concealment. The removal of the group avoids both, but teaches nothing.
- **Can tasks be made faster than they are exhausted?** As models improve, the tasks of a collection become too easy (§2). Whether tasks written by models lead beyond the abilities of these models is not known.
- **How strong must the isolation be?** The reports describe failures, and only one gives the number of runs behind them. None compares the rate with and without a further layer, so its benefit cannot be calculated.

## 11. Check yourself

1.  **Explain.** A colleague proposes to count the outputs of the tools in the loss as well, “because the model should understand its environment”. What would the model be trained to do in a successful attempt, and what in a failed one?
2.  **Explain.** In Figure 2, the wrong change of attempt 1 has a higher value (+0.91) than its correction (+0.83). How does this come about? Why does the model nevertheless not learn to write “84” in the long run, and what condition does this require?
3.  **Estimate.** Repeat the calculation of §6 for 100 turns in place of 50, with all other assumptions unchanged. How many tokens does the context contain at the end, how long does an attempt take, and how many times as many tokens would be processed without a cache?
4.  **Estimate.** Another group has the attempts 1, 3, and 4 of the example, and a further one: write 84, run the tests, submit all the same (reward 0). Calculate the advantage of “run the tests” at the state “returns 84” for attempt 1 and for the new attempt. Then add the share of the attempt for the three turns “write 84”, and calculate their average.
5.  **Diagnose.** In one hour, the success rate of a run falls from 45% to 30%. The failures are distributed over all kinds of tasks, and many attempts end without a submission. Afterwards the rate recovers. What do you suspect, and what do you examine?
6.  **Diagnose.** The success rate on 40 tasks of one project rises from 10% to 95% within 20 steps, and the successful attempts have 3 turns in place of 30. Name two explanations and a check for each.
7.  **Decide.** A task requires the installation of a package from the public network and then a repair. Which access do you allow, when, and where is it enforced?
8.  **Decide.** You can afford either twice as many tasks or an examination of the present tests, which are known to accept wrong solutions in one of ten cases. Which do you choose, and what could change your decision?

Answers

1.  In a successful attempt it would be trained to predict the messages of the tools, and in a failed one to make them less probable. Neither is a decision of the model. In the experiment of Search-R1, training without the mask gave a result 20% lower (§1).
2.  The two turns are compared with different turns. “Write 84” is compared with the other beginnings, two of which failed (mean 0.45), and the correction with turns that mostly led to success (mean 0.62). Over many groups, “write 84” is followed by failure more often than the direct repair, so its average advantage is lower. This requires many attempts, and a test that rejects the program which returns 84. With the weak test of §3, the wrong change would be reinforced in every group in which another attempt fails.
3.  The context has 4,000 + 100 × 1,300 = 134,000 tokens. An attempt takes 100 × 15 seconds = 25 minutes. Without a cache, about 6.9 million tokens would be processed, 51 times as many. The factor was 26 for 50 turns, so it doubles with the number of turns.
4.  The returns at this state are 0.90 and 0.95 (attempt 1), 0 (attempt 4), and 0 and 0 (the new attempt), with a mean of 0.37. “Run the tests” receives +0.53 in attempt 1 and −0.37 in the new attempt. The same action is judged by what followed it. “Write 84” has +0.91 in attempt 1 and −0.95 in each of the two others, on average −0.33, against +1.00 for the immediate repair. The average shows the mistake, and the single value does not.
5.  The environment is the more probable cause, since the failures occur at the same time, on all tasks, and without a submission. Examine the recorded causes of the ends, the memory and the services at this hour, and whether such attempts were scored with 0. If they were, their groups should be removed.
6.  Either the model has found a way to pass the test without the work, or the solution has become accessible, for example in a cache or the later history of the project. Read several rewarded attempts, and run their results on additional tests. Then list what the attempts have read. A true improvement is possible, but a drop to a tenth of the turns is a reason to examine it.
7.  The installation is part of the preparation, before the agent starts, with access to the package source only. Afterwards the network is closed or limited to named hosts. The rule is enforced at the host or in the network, and not by settings inside the sandbox. A stored copy of the packages avoids the access altogether.
8.  The examination. A wrong test is used in every attempt at its task, and it rewards behaviour that spreads to other tasks. The decision may differ if the present tasks are nearly all solved, since groups with equal results teach nothing. Then new tasks are needed, with examined tests.

## 12. Limits of the evidence

**In short.** Most sources of this lecture are reports by developers about their own systems. Accounts of failed isolation come from the organisations concerned. The cost is our calculation, and the comparisons of methods come from small models or simulated worlds.

- **The reports describe what was done, and rarely what was compared.** The admission of tests, the treatment of crashes, and the choice of a boundary are practices without a published experiment.
- **The effect of the mask** was measured on models of 3 and 7 billion parameters with a search tool.
- **The shares of faulty tests** are not representative. OpenAI examined tasks that a model often failed, and the preprint 49 tasks in one part and 873 attempts in another. A company that examines a benchmark also competes on it.
- **The failures of isolation** are those that were noticed and published.
- **The comparison of boundaries** follows an article by a vendor, whose statements we could not check against the documentation of the systems.
- **The assumptions of §6** (30 tokens per second for a sequence, 40% of the peak, 5 seconds for a tool, and a cache that is always found) are ours. The last one matters most: without any cache, the 40 minutes would become more than 150.

**To remember.** The mechanisms of this lecture can be checked by calculation. The rates of errors, escapes, and reward hacks are single observations and should not be transferred to another project.

Table: what the main numbers rest on

| Statement                                                                                                                        | Source            | Kind of evidence                                                                  |
|:---------------------------------------------------------------------------------------------------------------------------------|:------------------|:----------------------------------------------------------------------------------|
| Mask on the outputs of tools, 20%                                                                                                | Search-R1, 2025   | experiment by the authors, one tool                                               |
| 59.4% of 138 examined tasks faulty                                                                                               | OpenAI, 2026      | review by experts, tasks chosen for difficulty                                    |
| For 57.8% of 49 tasks, the tests accept a solution that behaves differently from the reference                                   | Rajan, 2026       | preprint, three runs, solutions written by a model that saw part of the reference |
| 19.4% of 873 rewarded attempts that are not identical to the reference differ in their result                                    | Rajan, 2026       | execution beside the reference, one agent                                         |
| 0.6% successful reward hacks, 0.34% without the flagged cases of giving up                                                       | Anthropic, 2026   | own classifier, fixed set of environments                                         |
| 3 incidents in 6 of 141,006 evaluation runs [Anthropic 2026, review of evaluations, What happened] with possible internet access | Anthropic, 2026   | own review, evaluation and not training                                           |
| 60,000 sandboxes, 5 million attempts                                                                                             | INTELLECT-4, 2026 | own report                                                                        |
| 93 minutes, 249 turns                                                                                                            | Microsoft, 2026   | measurement in one day, with 1.13 million attempts of all kinds                   |
| 90.2% against 77.6%                                                                                                              | GiGPO, 2025       | experiment by the authors, 7B model, 3 runs                                       |
| Up to 4.5 times shorter                                                                                                          | Kimi K2.5, 2026   | own report, searches                                                              |

## Further reading

Four texts are sufficient for a first study:

- Yang et al., “SWE-smith” (Yang et al. 2025 (SWE-smith)), §2: how one installation gives hundreds of tasks (§2).
- Rajan, audit of tests used as rewards (Rajan 2026), §1 to §4: what weak tests accept, and what their repair costs (§3).
- OpenAI, “Securing our frontier model training environment” (OpenAI 2026, securing training environments): the layers of isolation, described after a failure (§4).
- INTELLECT-4 (Intellect et al. 2026), §2.3 and §3.2 to §3.4: environments, admission, and reward of a complete run (§2 to §6).

Afterwards, by topic: GiGPO (Feng et al. 2025 (GiGPO)) on credit, Kimi K2.5 (Kimi Team 2026 (Kimi K2.5)) on several agents, and the study of resources and results (Infrastructure noise in agentic coding evals) for evaluation.

## References

- AI Agent Benchmarks 2026: 5 That Matter, With October Scores. AI Agent Benchmarks 2026: 5 That Matter, With October Scores. https://gravity.fast/blog/ai-agent-benchmarks-explained/
- Anthropic 2026, review of evaluations. Investigating three incidents in our cybersecurity evaluations. https://www.anthropic.com/news/investigating-incidents-cybersecurity-evals
- Behind MiniMax M4’s RL and MOPD: Simple but Effective Algori. Behind MiniMax M4’s RL and MOPD: Simple but Effective Algorithms at 3T Scale. https://minimax.io/blog/m4-rl-mopd
- DeepSeek-AI 2025 (DeepSeek-V3.2). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. https://arxiv.org/abs/2512.02556
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- Feng et al. 2025 (GiGPO). Group-in-Group Policy Optimization for LLM Agent Training. https://arxiv.org/abs/2505.10978
- Graviet et al. 2026. The Rollout Infrastructure Tax in Coding-Agent Reinforcement Learning. https://arxiv.org/abs/2607.01415
- Hou et al. 2026. Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning. https://arxiv.org/abs/2607.07508
- Huang et al. 2026j. DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale. https://arxiv.org/abs/2609.22978
- Infrastructure noise in agentic coding evals. Infrastructure noise in agentic coding evals. https://www.anthropic.com/engineering/infrastructure-noise
- Intellect et al. 2026. INTELLECT-4: Technical Report. https://arxiv.org/abs/2612.35428
- Jain et al. 2025 (R2E-Gym). R2E-Gym: Procedural Environments and Hybrid Verifiers for Scaling Open-Weights SWE Agents. https://arxiv.org/abs/2504.07164
- Jin et al. 2025 (Search-R1). Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning. https://arxiv.org/abs/2503.09516
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Kimi Team 2026 (Kimi K2.5). Kimi K2.5: Visual Agentic Intelligence. https://arxiv.org/abs/2602.02276
- Meituan LongCat Team 2026 (Flash-Thinking-2601). LongCat-Flash-Thinking-2601 Technical Report. https://arxiv.org/abs/2601.16725
- MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro. MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement. https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf
- MiniMax 2026, Forge V2.0. Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4. https://www.minimax.io/blog/forge-v2
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- OpenAI 2026, article of 26 August. The Hugging Face incident and the road ahead. https://openai.com/index/hugging-face-incident-and-the-road-ahead/
- OpenAI 2026, securing training environments. Securing our frontier model training environment. https://openai.com/index/securing-our-frontier-model-training-environment/
- Pan et al. 2024 (SWE-Gym). Training Software Engineering Agents and Verifiers with SWE-Gym. https://arxiv.org/abs/2412.21139
- Rajan 2026. Auditing Reward Hackability in Code RL Training Environments. https://arxiv.org/abs/2606.16062
- RL infrastructure at Microsoft AI. RL infrastructure at Microsoft AI. https://microsoft.ai/news/rl-infrastructure-at-microsoft-ai/
- Separating signal from noise in coding evaluations. Separating signal from noise in coding evaluations. https://openai.com/index/separating-signal-from-noise-coding-evaluations/
- SWE-bench issue 465. Repo State Loopholes During Agentic Evaluation (SWE-bench/SWE-bench #465). https://github.com/SWE-bench/SWE-bench/issues/465
- System Card: Claude Opus 5.6 and Sonnet 5.6. System Card: Claude Opus 5.6 and Sonnet 5.6. https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card
- Taming Reward Seeking in Inkling 2 Small and Mini. Taming Reward Seeking in Inkling 2 Small and Mini. https://thinkingmachines.ai/blog/taming-reward-seeking/
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- VDF AI 2026, sandboxing AI agents. Sandboxing AI Agents: Containers vs gVisor vs MicroVMs. https://vdf.ai/blog/sandboxing-ai-agents-code-execution-on-premises/
- Wang et al. 2025 (RAGEN). RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning. https://arxiv.org/abs/2504.20073
- Wei et al. 2025 (SWE-RL). SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution. https://arxiv.org/abs/2502.18449
- Why we no longer evaluate SWE-bench Verified. Why we no longer evaluate SWE-bench Verified. https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/
- Wu et al. 2026d. From Delegation to Coordination: Learning Efficient Multi-Agent Deep Research. https://arxiv.org/abs/2611.17041
- Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash). MiMo-V2-Flash Technical Report. https://arxiv.org/abs/2601.02780
- Yang et al. 2025 (SWE-smith). SWE-smith: Scaling Data for Software Engineering Agents. https://arxiv.org/abs/2504.21798
