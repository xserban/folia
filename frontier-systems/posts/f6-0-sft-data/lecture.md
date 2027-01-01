# Supervised fine-tuning: data and loss

Source: https://xserban.github.io/folia/frontier-systems/posts/f6-0-sft-data/ · Version 0.16 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Lambert et al. 2024a, Table 7], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a model that continues text is trained to answer. It follows one short conversation from its messages to its loss, shows how the choice of examples changes a model, and describes how a data set is built and what the training job requires. The lecture opens Part 6. It builds on 1.1 (operations and memory), 2.2 §7 (overlap with evaluations), and 2.5 §2 (packing).*

## Introduction

A *base model*, the result of pretraining and mid-training, continues text. If its input is a question, a likely continuation is a further question, because lists of questions occur in its training data. To obtain a model that answers, developers continue the training on examples of requests with good answers. This stage is called supervised fine-tuning, or SFT. It is usually the first stage of post-training, whose place in the pipeline Lecture 0.1 §1 describes.

The training method is that of pretraining: the model predicts the next token, and its weights are adjusted so that the correct token becomes more probable. Two things differ. The first is the *data*. An example is a conversation with several roles, written in a fixed format, and developers choose or produce each kind of example for the behaviour that it should teach. The second is the *loss*. Only some of the tokens of a conversation are to be imitated, and the others serve as context. Both are easy to get wrong without any error message, and both determine what the model does afterwards.

The lecture therefore asks four questions. What does one training example look like, token by token, and which tokens count? How does the choice of examples change a model? How is a data set of a million examples built? And what does the training job require when the model is large?

**Two running examples.** The small one is the question “What is 12 × 7?” with the answer “It is 84.” It has 16 tokens in our simplified count, and every step is calculated with it. The large one is the model with 70 billion parameters from Part 1, fine-tuned as the Allen Institute for AI fine-tuned Tülu 3 70B in 2024: on 939,344 prompts [Lambert et al. 2024a, Table 7] for two epochs, on 64 GPUs for 50 hours [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘Training Settings’].

**Outline.** The background explains messages, roles, and the loss of one token. §1 follows the small example through template, mask, loss, and packing. §2 describes what goes wrong with template and mask, and how it is found. §3 shows how examples change a model, and §4 how a data set is built. §5 compares the training of all weights with that of a small addition, and §6 describes the training job. A summary, open questions, and exercises follow (§7 to §9), and §10 discusses how far the results can be trusted.

**To remember.** Supervised fine-tuning uses the training method of pretraining with different data and a loss on selected tokens. The data and the selection determine what is learned.

## Background: messages and the loss of a token

**In short.** A conversation is a list of messages, each with a role such as user or assistant. The model reads it as one sequence of tokens. For each token there is a loss, which is small if the model considered this token probable and large if it did not.

Two ideas are needed for everything that follows. Readers who have fine-tuned a model can continue with §1.

**Messages and roles.** A conversation is stored as a list of *messages*, and each message has a *role*. The *user* asks, and the *assistant* is the model. A *system* message contains standing instructions from the operator of a service, and a *tool* message contains the output of a program that the model called. Everything before an answer is its *prompt*. A conversation with more than one question and answer has several *turns*.

**The loss of one token.** At each position the model assigns a probability to every possible next token. The loss of the token that actually follows is the negative natural logarithm of its probability $p$, the cross-entropy:

$$
\ell = -\ln p .
$$

A token that the model expected with probability 0.9 has a loss of 0.11. A token with probability 0.1 has a loss of 2.30. Training on a token changes the weights so that its probability in this context increases, and therefore its loss decreases.

**To remember.** The loss of a token measures how unexpected it was. Training on a token makes it more probable in similar contexts, whether or not it was a good token.

## 1. One conversation as a training example

**In short.** A template writes the conversation as one sequence with markers for the roles. A mask selects the tokens that count in the loss: the words of the assistant and the token that ends its answer. The loss of an example is the sum over these tokens, divided by their number. Several short conversations are packed into one sequence, and none of them may see the others.

Before any large data set, a single conversation has to be converted into something on which a model can be trained. This takes three steps, and in a fourth one several conversations share a sequence. All probabilities in this section are invented, so that the calculation can be followed by hand.

### From messages to tokens

The small example is stored as two messages:

``` text
user:       What is 12 × 7?
assistant:  It is 84.
```

A model does not read a list of messages. As the documentation of a widely used library states, “the chat is still just a sequence of tokens” [Transformers documentation, Chat templates, Chat templates]. The chat template is a short program that writes the messages as one text. It inserts markers which show where a message begins and whose it is:

``` text
<|user|>
What is 12 × 7?
<|assistant|>
It is 84.<end>
```

The `<end>` stands for the *end token*, an entry of the vocabulary that is reserved for this purpose. Such an entry is called a special token. The marker lines are called *headers*. If each word, number, sign, marker, and line end is counted as one token, the sequence has 16 tokens: two role markers, three line ends (after each marker and after the question), six tokens of the question, four of the answer, and the end token. A real tokeniser divides the text differently (see Lecture 2.4 §3), and in some templates a header consists of several ordinary tokens.

The headers have a second use. When the finished model is in service, the serving program writes the question in the same form and adds the header of the assistant. The model then continues from this point, and the program stops it as soon as it produces the end token. Training and service thus show the model the same situation.

**To remember.** A training example is one sequence of tokens. The markers added by the template are part of what the model learns from.

### Which tokens count

The model should learn to write answers, and not to write questions. The loss mask therefore assigns a 1 to each token that counts and a 0 to each other token.

Of the 16 tokens of the example, five count: “It”, “is”, “84”, the full stop, and the end token. The other eleven are *context*. The model reads them, and the prediction of the answer depends on them, but their own loss is not used.

Two decisions in this mask need a reason. The *header* of the assistant does not count, because in service it is written by the program and never by the model. The *end token* does count, because it is the only part of the example that shows where an answer ends. A model that is not trained on it is not taught where to stop.

**Which position is trained.** The output at each position is trained to predict the token at the *next* position. The mask value belongs to the token that is predicted, and not to the position that predicts it. In the example, “It” is token 12, and the output at position 11 predicts it:

| Position         |    11    | 12  | 13  | 14  | 15  |  16  |
|:-----------------|:--------:|:---:|:---:|:---:|:---:|:----:|
| Token read       | line end | It  | is  | 84  |  .  | end  |
| Token to predict |    It    | is  | 84  |  .  | end | none |
| Output trained   |   yes    | yes | yes | yes | yes |  no  |

The five tokens 12 to 16 count, and the outputs at positions 11 to 15 are trained. This can be checked by counting: in one conversation, as many outputs are trained as tokens count.

The mask follows the same rule in a longer conversation. System messages, all user messages, and the outputs of tools are context, whereas usually every answer of the assistant counts. Figure 1 shows the example with a second question.

**Figure 1.** The small example with a second question, as the model sees it. Of 30 tokens, 8 count in the loss: the words of the two answers and the end token after each. *Try:* choose one of the faulty masks and state what the model would learn from it, before you read the explanation below. *Simplified:* one word is one token. The layout is that of the Tülu template.

The share of tokens that count depends on the kind of data. In data with long written reasoning after a short question it should be high (our inference), whereas in conversations and in work with tools it can be below one half. In the fine-tuning data of Llama 3 an example has on average 846 tokens, of which 310 belong to the final answer [Grattafiori et al. 2024, Table 7], that is 37% if only this answer counts. In INTELLECT-4, a model of 2026 trained for work with tools, about 35.5 of 74 billion tokens [Intellect et al. 2026, Section 3.2 Training Data and Environments, ‘3.2.1 Supervised Fine-Tuning Data’] count, or 48%. The others still have to be processed, so a throughput in tokens per second does not state how many tokens the model is trained on.

> **Calculation.** Share of the tokens that count: Llama 3, if only the final answer counts: 310.4 ÷ 846.1 = 37%; INTELLECT-4: 35.5 ÷ (35.5 + 38.5) billion = 48%

**To remember.** The words of the assistant and its end token count. Everything that somebody else will write in service is context.

### The loss of the example

Suppose that before training the model assigns these probabilities to the five tokens, each given everything before it:

| Token       |   It |   is |   84 |    . | end token |
|:------------|-----:|-----:|-----:|-----:|----------:|
| Probability |  0.5 |  0.8 |  0.1 |  0.9 |       0.5 |
| Loss        | 0.69 | 0.22 | 2.30 | 0.11 |      0.69 |

The sum is 4.02. Divided by the five tokens that count, the loss of the example is 0.80. More than half of the sum is due to “84”, the token that the model does not yet know. The update therefore acts most strongly there.

> **Calculation.** Loss of the example, with invented probabilities: It: −ln 0.5 = 0.69; is: −ln 0.8 = 0.22; 84: −ln 0.1 = 2.30; full stop: −ln 0.9 = 0.11; end token: −ln 0.5 = 0.69; Sum 4.02, divided by 5 tokens: 0.80

The division by the number of tokens *that count* is essential. Division by all 16 tokens would give a smaller number for the same quality of answer, and it would change with the length of the question.

**With the mask lost.** Suppose that a fault in the program removes the mask, so that all tokens after the first count. The ten additional tokens are the question and the markers. If their loss is 2.0 on average, the total is 24.02, and the loss of the example is 1.60. Only 17% of it is due to the answer. The model is now trained mainly to predict what users ask. During training this loss decreases as well, because questions and markers can also be learned. A loss that decreases therefore shows that the model learns something, and not that it learns the intended thing.

> **Calculation.** The same example without a mask: Ten other tokens at an assumed 2.0 each: 20; All 15 predicted tokens: 20 + 4.02 = 24.02; 24.02 ÷ 15 = 1.60; Share of the answer: 4.02 ÷ 24.02 = 17%

**To remember.** Divide the summed loss by the number of tokens that count. The loss is computed with the mask, so it cannot show that the mask is wrong.

The loss as a formula, and the shift by one position

For a training step with tokens $i$, mask values $m_i \in \{0,1\}$, and token losses $\ell_i$, the loss is

$$
\mathcal{L} = \frac{\sum_i m_i\,\ell_i}{\sum_i m_i} .
$$

Both sums include all tokens of the step, over all examples and all accelerators (§6). The report on Llama 3 describes the usual choice: a cross-entropy loss on the target tokens, while the loss on prompt tokens is masked [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.3 Supervised Finetuning’].

**In a program.** The mask is usually not stored as a separate list. The program copies the token identifiers as *labels* and replaces each label that does not count by −100, a value that the loss function skips. The output at position $i$ predicts the token at position $i+1$, so the labels are also shifted by one. After the shift, the five labels of the example stand at positions 11 to 15, as in the table above, and position 16 has none. In the library with which Olmo 3 was fine-tuned, the masked positions are first filled with the value to be ignored [OLMo-core source, data/utils.py (read 2026-12-23), ¶60] and the labels then shifted to the left [OLMo-core source, data/utils.py (read 2026-12-23), ¶60]. A shift that is applied twice, or not at all, is a further fault that raises no error.

**To remember.** Labels are the input shifted by one position, with −100 wherever a token does not count.

### Two conversations in one sequence

Accelerators process sequences of a fixed length, whereas conversations have every length. Consider sequences of 32 tokens and a second conversation:

``` text
<|user|>
Capital of France?
<|assistant|>
Paris.<end>
```

It has 12 tokens, three of them line ends, and 3 count. If each conversation occupies its own sequence, the rest is filled with *padding*, and only 44% of the positions are used. If both are packed into one sequence, 88% are used. Lecture 2.5 §2 describes the methods of packing. For conversations, two conditions are added.

> **Calculation.** Two examples in sequences of 32 tokens: One example in each sequence: (16 + 12) ÷ 64 = 44% of the positions used; Both in one sequence: 28 ÷ 32 = 88%

**The conversations must not see each other.** Without a boundary, the model could use the first conversation when it answers the second. In service there is no unrelated conversation before a question, so the model would be trained in a situation that does not occur. An attention mask therefore restricts each token to its own conversation, and the positions are counted again from 0 at each beginning. This also saves work. If each token is compared with itself and the earlier ones, the number of comparisons falls from 406 to 214.

> **Calculation.** Comparisons with and without a mask between the examples: A sequence of n tokens: n × (n + 1) ÷ 2; Without: 28 × 29 ÷ 2 = 406; With: 16 × 17 ÷ 2 + 12 × 13 ÷ 2 = 214, or 53%

**No loss across the boundary.** At the end token of the first conversation, the next token is the header of the second, which must not count as a target. Here the ordinary mask prevents this, because the header of a user is context.

These two masks are often confused. The attention mask determines what a token can *see*, and the loss mask determines what the model is *trained on*.

**To remember.** Pack short conversations to avoid padding, and keep them apart: with an attention mask, with positions that restart, and with no loss across the boundary.

## 2. Template and mask in practice

**In short.** A wrong mask usually stops no job and raises no alarm. Each fault changes what the model is trained to do: it may learn to write questions as well, or it may not be taught where to stop. The remedy is to print the tokens that count and read them. The template has to be the same in training, evaluation, and serving, because the model has learned its markers together with the answers.

In §1 template and mask were written by hand. In a training program they are produced by code, for millions of examples, and then pass through further steps that cut, pack, and distribute them. A fault can enter at any of these steps.

### Wrong masks

Users of a public library have reported masks that were dropped when packing was switched on [TRL issue 3728, Description (GitMonkey0, 2025-07-12)] or discarded without a message when two options were combined [TRL issue 3781, Summary]. The code of a second library checks for masks that are placed on the wrong tokens [open-instruct source, dataset_transformation.py (read 2026-12-23), TODO: allow passing in sftmessage key, so we can train on "chosen" of pref dataset]. The table orders such faults by what they do to the small example. The third column is our own reasoning from the mask. Effects have been reported for only two rows. With the last, the program of one user continued with a loss of zero, and with the first, the model continuously wrote the marker of a new message [TRL issue 3728, Description (GitMonkey0, 2025-07-12)].

| Fault                     | Tokens that count               | What the model is trained to do                          |
|:--------------------------|:--------------------------------|:---------------------------------------------------------|
| The mask is lost          | question, markers, and answer   | write questions and markers as well                      |
| The end token is left out | “It is 84.”                     | answer, but not when to stop                             |
| The header is included    | header, answer, end token       | write a header that the serving program already supplies |
| The answer is cut off     | none, if the cut lies before it | nothing, although the example costs time                 |

In general, none of these faults can be recognised in the loss curve, for the reason given in §1. Only a step without any counted token is conspicuous, because its loss is zero or undefined. For a new data set, the correct value of the loss is not known.

**A check that finds them.** Take some examples from each source of the data, *after* all steps of preparation, exactly as the model receives them. Print only the tokens that count, as text. In a correct example one reads the answers of the assistant, each with its end token, and nothing else. The check takes minutes. For the running example, the training that it protects takes 3,200 GPU-hours.

**To remember.** Read the tokens that count, decoded as text, after the last step of preparation. The loss curve does not replace this check.

Four reports in more detail

The reports were read on 23 December 2026. They show that a fault existed and how it can be reproduced. None measures its effect on a large model.

- **Lost by packing (TRL, issue 3728).** The mask was no longer present after packing. A second participant accepted the report after a command to reproduce it was given, and the issue is closed as completed [TRL issue 3728, ¶1].
- **Lost by a faster way of computing the loss (TRL, issue 3781).** The loss was then computed over the entire sequence, contrary to the configuration of the user [TRL issue 3781, Summary].
- **Emptied by a length limit (TRL, issue 3927).** If all tokens of the assistant lie beyond the limit, only labels of −100 remain [TRL issue 3927, Reproduction]. The library stopped with an error, whereas the reporter’s own loader continued with updates of exactly zero loss [TRL issue 3927, Reproduction].
- **Derived incorrectly (open-instruct).** If a template does not mark the text of the assistant, a program has to infer it by counting tokens. The code of this library compares the result with the message and raises an error if the two do not match [open-instruct source, dataset_transformation.py (read 2026-12-23), TODO: allow passing in sftmessage key, so we can train on "chosen" of pref dataset]. The check skips turns whose content the template rewrites [open-instruct source, dataset_transformation.py (read 2026-12-23), TODO: allow passing in sftmessage key, so we can train on "chosen" of pref dataset].

A template can mark the text of the assistant itself, between the words `generation` and `endgeneration`. The mask is then read from the template and need not be inferred.

**To remember.** A mask can be lost in any step after its creation, so test the final batches and not the first step.

### The end of an answer

Every training job has a limit on the length of an example. Longer conversations are cut at the end, and the cut removes the end token. In the running example the limit was 4,096 tokens [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘Training Settings’]. Models that write out their reasoning have much longer answers. The data of Olmo 3 Think 32B have 45.2 billion tokens over both epochs [Olmo 3 report, edition on Ai2’s site, t48], which is about 10,000 for each example.

> **Calculation.** Average example of Olmo 3 Think 32B: 45.2 billion tokens ÷ 2 epochs ÷ 2,253,916 examples = about 10,000 tokens

A cut answer can be treated in three ways. If it is *kept*, each remaining token is still a correct target, but the model sees no example of how such a long answer ends. If an *end token is added* at the cut, the model learns to stop in the middle of a thought. If the example is *removed*, only shorter answers remain, and long ones appear rarer than they are. Each choice can thus influence how long the model will write. This is our own reasoning, since we found no measurement.

It is better to avoid the case. The developers of Olmo 3 found incomplete answers in a collection that they adopted. For the mathematical ones they generated the answers again with up to 32,000 tokens in place of 16,000 [Olmo Team 2025 (Olmo 3), Section 4.2 Supervised Finetuning with Dolci Think SFT, ‘Step 1: sourcing prompts and gen…] and discarded those that were still incomplete [Olmo Team 2025 (Olmo 3), Section 4.2 Supervised Finetuning with Dolci Think SFT, ‘Step 1: sourcing prompts and gen…].

**To remember.** Count how many answers reach the length limit. If there are many, generate them again or raise the limit before you decide how to treat the cut ones.

### One template for training, evaluation, and serving

The model has learned to answer after one particular sequence of markers. The documentation cited above shows two models that were fine-tuned from the same base model with different markers, and warns that with the wrong markers they would perform drastically worse [Transformers documentation, Chat templates, Chat templates]. It gives no measurement.

Smaller differences have been measured. The team of Tülu 3 compared templates that differed only in the line end or the end token around an answer. In its tests on an early mixture, an end token in place of the line end gave the best performance [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘Chat Template Variation’]. The team nevertheless chose another variant, so that later stages of its post-training would remain consistent [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘Chat Template Variation’]. In a study of tool use with three models of 4 to 8 billion parameters, the same history of a conversation was written once as separate messages in the model’s own format and once inside a single message. The own format gave 6 to 8% better results [Liu et al. 2026g, Section 3.2 Multi-turn Template Variance: Native vs. Context].

The end token is one such marker. In service, the program stops when the model produces it. If the program uses another version of the template and waits for a different end token, it does not stop there, and the model continues, for example with a new question. This looks like a wrong mask (our reasoning).

In a large project, the data, the evaluation, and the serving program are often maintained by different teams. Each needs the same version of the template. Conversations should be stored as messages and converted into tokens as late as possible, because messages remain usable when the format changes. The template should have a version, which is recorded with every set of tokens and with every model.

**To remember.** The template belongs to the model like its weights. Store conversations as messages, and use one recorded version of the template everywhere.

New markers, several formats, and text that looks like a marker

**New markers can disturb training.** Poolside added new special tokens in the mid-training of its Laguna models. With random initial values this succeeded in the smaller model [Abadji et al. 2026, Section 4.1 Special Tokens and Templates, ‘4.1.1 Special Tokens’]. In the larger one it caused spikes in the gradient, experts that no longer received tokens, and broader instabilities [Abadji et al. 2026, Section 4.1 Special Tokens and Templates, ‘4.1.1 Special Tokens’]. The remedy was to initialise each new token with the mean of the tokens that formerly spelled it [Abadji et al. 2026, Section 4.1 Special Tokens and Templates, ‘4.1.1 Special Tokens’], and to train only the input and output matrices in the first 100 steps [Abadji et al. 2026, Section 4.1 Special Tokens and Templates, ‘4.1.1 Special Tokens’].

**Several formats on purpose.** Alibaba trained Qwen3-Coder-Next on several formats of tool calls, and reports that its result on a coding benchmark improved with their variety, at the same amount of data [Cao et al. 2026 (Qwen3-Coder-Next), Section 4.2 Expert Models, ‘Data and Tool Calling’]. This is the vendor’s own evaluation. Its values stand in a figure that our copy of the report does not contain.

**Content that looks like a marker.** A message can contain the written form of a special token, for example in a text about chat templates. Many programs then convert it into the real token. The code of open-instruct names two cases: an end token inside an answer, and a start marker inside a user’s message, which opens a false turn [open-instruct source, dataset_transformation.py (read 2026-12-23), SFT tokenizers that take maxseqlength / overlengthstrategy]. Content should be encoded so that it can never become a marker. In service, the same weakness can be used for an attack.

**To remember.** Changes of the format have to be tested on the large model, because a small one may tolerate what a large one does not.

#### Loss on the prompt (research level)

The exclusion of the prompt is a convention, and there is evidence for exceptions. Shi et al. also compute a loss on the instructions and find this especially beneficial if long instructions are paired with short answers [Shi et al. 2024, Abstract]. They recommend it for cases with little data [Shi et al. 2024, Abstract] and not as a replacement for the usual procedure [Shi et al. 2024, Abstract].

For agents, Yu et al. train on the outputs of tools as well as on the actions of the model. The result depended on the average. When all tokens were pooled, the long outputs outweighed the short actions, and success on one benchmark was 14 percentage points lower [Yu et al. 2026d, Abstract] than with two separate averages. The mask states which tokens count, and the average states how much.

## 3. How examples change a model

**In short.** The model can imitate anything that is regular in the answers, including tone, length, and habits. Adding one kind of example can improve the related ability and weaken others. Published results on the necessary number of examples differ: in one study on mathematics a thousand selected examples did about as well as 59,000, within a wide margin of error, whereas in another on programming the results still improved with hundreds of thousands. A result obtained with one base model need not hold for another.

In the small example, training increases the probability of “84” after this question. That alone would be of little use. SFT is useful because the effect extends to other questions, and this extension is also the reason why its results are difficult to predict. The following experiments try to vary one choice at a time, which succeeds only in part. Each was made with particular models, amounts of data, and evaluations, which are stated because the results depend on them.

### The model imitates what is there

The loss compares the output with the given answers and with nothing else. It contains no statement about which property of an answer matters. The model can therefore learn any regularity: the content, but also the tone, the length, and the layout.

The team of Llama 3 observed this in the first rounds of its post-training. Its data, mostly generated by models, contained too many emojis and exclamation marks [Grattafiori et al. 2024, Section 4.2 Post-training Data, ‘4.2.3 Data Processing and Quality Control’]. For the overly apologetic tone, the team identified overused phrases such as “I’m sorry” and balanced the proportion of examples that contain them [Grattafiori et al. 2024, Section 4.2 Post-training Data, ‘4.2.3 Data Processing and Quality Control’].

The same mechanism can be used deliberately. If all examples with tools contain a tool call, a model may learn to call a tool for every question. Llama 3’s data therefore also contained easy questions that were answered without tools although tools were available [Grattafiori et al. 2024, Section 4.3 Capabilities, ‘4.3.5 Tool Use’]. In the same way the team treated questions beyond the model’s knowledge. Its principle was that post-training should teach the model to “know what it knows”, and not give it new knowledge [Grattafiori et al. 2024, Section 4.3 Capabilities, ‘4.3.6 Factuality’]. It asked the model questions about its own pretraining data, and where the answers were informative but consistently wrong, it generated a refusal as the example [Grattafiori et al. 2024, Section 4.3 Capabilities, ‘4.3.6 Factuality’]. These are descriptions of practice, without measurements of the single steps.

One thing a demonstration cannot express is that an answer is *bad*. The loss raises the probabilities of the given tokens and thereby lowers those of all others together, but it contains no information on which of the others would be a serious error. Lecture 6.2 treats methods that compare two answers.

**To remember.** Before you train, ask what all your examples have in common, apart from what you intend to teach. Include examples of when *not* to do something.

### Adding one kind of example

A data set for SFT is a mixture of kinds, such as conversations, mathematics, code, and refusals of harmful requests. The effect of one kind can be estimated by adding it to a fixed base set.

The team of Olmo 3 did this with a base of 100,000 examples of reasoning. It added up to 100,000 examples of one kind at a time and trained one model for each [Olmo Team 2025 (Olmo 3), Section 4.2 Supervised Finetuning with Dolci Think SFT, ‘Step 3: data mixing’]. The starting point was an internal checkpoint of OLMo 2 [Olmo Team 2025 (Olmo 3), Table 18], an earlier model than the one for which the mixture was intended. The table shows all seven experiments and five of the nine evaluations, among them both tests of code. In the last two rows nothing was added. The code examples of the base set were exchanged for others.

| Data                           | Average of nine | Following instructions | Mathematics | Code, first test | Code, second test | Knowledge |
|:-------------------------------|----------------:|-----------------------:|------------:|-----------------:|------------------:|----------:|
| Base                           |            39.2 |                   35.7 |        74.6 |             35.4 |              34.7 |      52.4 |
| \+ many languages              |            41.9 |                   39.6 |        74.0 |             30.5 |              36.0 |      54.4 |
| \+ conversations               |            44.2 |                   48.8 |        74.0 |             28.7 |              38.4 |      58.3 |
| \+ precise instructions        |            45.9 |                   70.4 |        74.5 |             25.0 |              33.9 |      64.1 |
| \+ refusals and safety         |            40.9 |                   40.9 |        74.2 |             31.7 |              33.1 |      53.8 |
| \+ verified reasoning problems |            47.3 |                   53.4 |        82.0 |             39.6 |              39.7 |      66.5 |
| code examples exchanged, set 1 |            34.5 |                   26.6 |        74.4 |             22.6 |              26.2 |      48.6 |
| code examples exchanged, set 2 |            36.9 |                   29.4 |        72.1 |             30.5 |              37.8 |      48.0 |

*Scores in per cent, from Table 18 of the report, one model for each row. Following instructions: IFEval, mathematics: MATH, code: the column “CHE” (probably HumanEval+, our reading) and MBPP, knowledge: MMLU.*

Three observations can be made. First, the largest gain is where one expects it: examples with precise instructions double the score for following them [Olmo Team 2025 (Olmo 3), Table 18]. All five additions raise this score, however, so the gain is not specific to one kind. Second, side effects occur. Four of the five additions lower the first test of code, by four to ten points, although the average rises each time. On the second test of code the same four change the score by less than four points, in both directions. A loss on one test is therefore not yet a loss of the ability. Third, an exchange can do harm: both other sets of code examples lowered the average [Olmo Team 2025 (Olmo 3), Table 18].

These experiments do not isolate the kind of example. An addition can double the number of examples, so kind and amount change together, and part of each gain may be due to the amount. A cleaner comparison would add equal numbers of each kind, and as a control the same number of further base examples. In addition, every row is one model, and no scatter between repeated runs is given. The team of Tülu 3 reports that its results varied noticeably with the random seed alone [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘Random Seeds and Model Soups’]. A difference of one or two points should therefore not be interpreted.

Another project arrived at a different picture for one kind. When the Tülu 3 team removed the safety examples from its final mixture, most abilities stayed roughly the same, except safety itself [Lambert et al. 2024a, Section 4.2 Key Data Experiments, ‘Safety is Orthogonal’]. It also found contrasting examples helpful when a model is trained to refuse: similar requests that are harmless and should be answered, so that it does not refuse too much [Lambert et al. 2024a, Section 4.2 Key Data Experiments, ‘Safety is Orthogonal’].

**To remember.** After each change of the mixture, evaluate several abilities and not only the intended one or the average. Repeat close results with another seed.

### How many examples

Published numbers range from a thousand to tens of millions, and the results appear to contradict each other.

At one end stands s1. Its authors selected 1,000 reasoning problems for difficulty, variety, and quality. Training on the whole pool of 59,000 gave no substantial gain over this selection [Muennighoff et al. 2025, Section 1 Introduction]. The scores on one set of competition problems were as follows.

| Training data           | Score | 95% interval of the difference from the selection |
|:------------------------|------:|--------------------------------------------------:|
| Selection of 1,000      |  50.0 |                                                   |
| Whole pool of 59,000    |  53.3 |                                 −13 to +20 points |
| 1,000 at random         |  36.7 |                                         −27 to −3 |
| 1,000 for variety alone |  26.7 |                                        −40 to −10 |
| 1,000 longest           |  33.3 |                                          −37 to 0 |

The intervals determine what may be concluded. The set has only 30 problems, so one problem is 3.3 points. The whole pool could be better by 20 points or worse by 13 [Muennighoff et al. 2025, Table 2]. The experiment thus detects no difference between 1,000 and 59,000 examples, which does not show that they are *equal*. The advantage over a random selection is better supported on this set, but on the two other evaluations the interval reaches or includes zero [Muennighoff et al. 2025, Table 2]. The model was Qwen2.5-32B-Instruct, which had already been fine-tuned [Muennighoff et al. 2025, Abstract].

At the other end, the team of Llama-Nemotron increased its examples for programming from 25,000 to 736,000 and saw continuous improvement [Bercovich et al. 2025, Section 3.1 Reasoning on, ‘Data Scaling Insights’]. The added examples also differed in kind, and the largest gains came from harder problems [Bercovich et al. 2025, Section 3.1 Reasoning on, ‘Data Scaling Insights’]. The team explicitly contrasts this with the results on small sets, especially in mathematics [Bercovich et al. 2025, Section 3.1 Reasoning on, ‘Data Scaling Insights’]. For the whole mixture of Tülu 3, the average also continued to rise with the amount of data, while the score on one test of truthfulness fell [Lambert et al. 2024a, Section 4.2 Key Data Experiments, ‘Amount of SFT Data’].

The following reading is ours, and none of these studies tests it. If the model already has an ability from its earlier training, a few examples may show it when and in which form to use it. If the ability itself has to be extended, or many abilities at once, more examples may be needed. The studies are compatible with this reading but do not prove it, because they differ in model, task, kind of example, and evaluation at the same time. More *passes* over the same data are not equivalent to more data: in a test of the Tülu 3 team with Llama 3.0 and its older Tülu 2 mixture, training for longer than two epochs brought no further improvement [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘4.3.2 Batch Aggregation’].

**To remember.** Test nested subsets of different sizes on your own model. That a thousand selected examples were enough for one ability of one model does not show that they suffice for a general assistant.

### The same data on another model

Two teams can train on the same examples and obtain different results, because SFT modifies a model that already exists. When the Tülu 3 team trained several base models on one mixture, the results in mathematics rose with the size of the model and with mathematical data in its pretraining [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘Choice of Base Model’].

A better base model need not be a better starting point. Springer et al. fine-tuned checkpoints of one model with 1 billion parameters. After pretraining on 3 trillion tokens, the fine-tuned version was more than 2% worse on several benchmarks than that of the checkpoint at 2.3 trillion [Springer et al. 2025, Abstract]. With models of 7 billion parameters, the same study did not observe the effect up to 3 trillion tokens [Springer et al. 2025, Section 3.1 Catastrophic overtraining in the real-world], so a larger model may need more tokens for the effect, or may not show it (our inference). The result is a reason to test, and not a rule.

The next stage also matters. If reinforcement learning follows, the model with the best score after SFT is not always the best one afterwards. Zhang et al. found, in controlled experiments on reasoning tasks, that models from stronger SFT checkpoints can perform significantly worse after identical reinforcement learning than models from weaker ones [Zhang et al. 2026d, Abstract]. The examples should then be judged by the result of the later stage (see Lecture 6.3).

**To remember.** Treat a published result about SFT data as a hypothesis for your model. Test it on your base model, with your evaluation, and after the stage that follows.

## 4. Building the data set

**In short.** A data set is produced in five steps: collect requests, obtain answers, remove bad examples, choose the proportions, and remove what overlaps with evaluations. A strong model writes most of the answers today, and the best teacher is the one whose student becomes best. Filters should be compared with a random selection. The steps are repeated for each new model, so their results are stored.

Large numbers of examples are produced in a few steps of ordinary data processing, which are carried out again and again: with each version of the model, each new evaluation, and each change of the format.

### Five steps, and when they are repeated

1.  **Requests** are collected from public sets, from real conversations, or written by a model. A model that is asked for many problems tends to repeat itself. Tülu 3 therefore asked it to write each problem from the viewpoint of one of about 250,000 described persons [Lambert et al. 2024a, Section 3.1 Prompt Curation, ‘3.1.2 Synthesizing for Target Skills’].
2.  **Answers** are written by people, by a stronger model, or by the model under development.
3.  **Filtering** removes examples that are broken, wrong, or unwanted.
4.  **Mixing** determines how much of each kind is used.
5.  **Decontamination** removes requests that also occur in an evaluation.

After these steps the examples exist as messages. They are then converted into tokens with their mask, packed, and used for training, and the trained model is evaluated. Figure 2 shows all nine steps. Because the steps use the results of earlier ones, a change at one point usually requires later steps again.

**Figure 2.** Nine steps from requests to an evaluated model, and those that run again when a new evaluation is adopted. The requests, the answers, the filters, and the proportions remain. The training data have to be compared with the new evaluation. If examples are removed, everything after this comparison is repeated. *Try:* choose a better teacher and compare how much remains. *Simplified:* a better teacher does not change the requests, so their comparison with the evaluations remains valid. Real projects also change the order, and repeat a step for the affected examples only. Which steps a change affects is our own reading.

A generated answer should therefore be stored with its source, the model that wrote it, its settings, and the results of all checks, even if it was rejected. If a filter turns out to be wrong, it can be applied again without generating anything.

**To remember.** Store the result of each step with its origin. A change then costs only the steps that depend on it.

### Who writes the answers

In 2022, the first examples for InstructGPT were written with the help of about 40 contractors [Ouyang et al. 2022, Section 3.4 Human data collection] and comprised about 13,000 requests [Ouyang et al. 2022, Section 3.2 Dataset]. In the large sets of recent years, models write most of the answers. A model that writes answers for another is called a *teacher*. Lecture 2.3 §4 treats text written by models as data for pretraining.

It is natural to choose the best available model as the teacher. One direct comparison did not support this choice. OpenThoughts-Agent fine-tuned a model with 8 billion parameters on the same tasks with answers from five teachers. The model with the best scores of its own was a worse teacher than one with lower scores, by roughly 5% [Raoof et al. 2026, Section 3.5 Teacher Model] on a test of work in a command line. The passage gives no cause. The answers of a teacher may, for example, omit steps that a smaller student needs (our conjecture). The result holds for one student, and the teacher should therefore be chosen by the quality of the trained student.

Learning from the answers of a teacher can also reach a limit. Olmo 3’s developers found that additional training on the answers of one other model reduced the performance of their fine-tuned model, which they interpret as approaching saturation of learning by imitation [Olmo Team 2025 (Olmo 3), Section 4.3 Preference Tuning with Delta Learning].

The writing of the answers can be a large expense of its own. For all stages of Olmo 3’s post-training, synthetic data took about 4.9 million GPU-hours [Morrison et al. 2026, Section 3.2 Models and training pipeline, ‘Data generation’] on AMD’s MI250X, of which each chip counts as two GPUs. The hours cannot be compared directly [Morrison et al. 2026, Section 4.1 Building our models, ‘Data generation’] with the H100-hours of the training. Of those, all post-training runs of the project took about 1.8 million, and the SFT runs among them about 0.3 million [Morrison et al. 2026, Table 5].

> **Calculation.** All post-training runs of Olmo 3, in H100-hours: SFT 299,635, preference optimisation 67,269, reinforcement learning 503,049 + 909,581; Together 1,779,534, or about 1.8 million

**To remember.** Choose a teacher by the student that it produces, on a small run. Plan the generation of answers as a job of its own.

Answers written by the model that is being trained

A model under development can become its own teacher. Llama 3’s team generated between 10 and 30 answers to each request with the latest model, and a reward model selected the best [Grattafiori et al. 2024, Section 4.2 Post-training Data, ‘4.2.2 SFT Data’]. A reward model estimates how good an answer is (see Lecture 6.2). This is called *rejection sampling*. The data for one round can then be generated only when the previous round is finished.

DeepSeek-R1’s examples of reasoning were generated in the same way from a checkpoint of its first stage of reinforcement learning [DeepSeek-AI 2025 (DeepSeek-R1), B.3 Data Recipe, ‘Reasoning Data’]. For Qwen3, which can answer with or without visible reasoning, the model itself wrote the examples with reasoning [Yang et al. 2025a, Section 4.3 Thinking Mode Fusion, ‘Construction of SFT data’], so that further SFT would not degrade this ability.

**To remember.** If the model is its own teacher, each new version changes the answers, and almost all steps are repeated.

Images added at this stage

Some language models receive their first images during SFT. A new part, the *projector*, then translates the output of an image encoder into the inputs of the language model (see Lecture 3.5). It starts from random values.

NVIDIA’s Nemotron 3 Nano Omni was trained in steps. First the projector was trained alone on about 15.5 billion tokens [NVIDIA 2026 (Nano Omni), Section 3.1 SFT, ‘3.1.1 Stage 0: Vision projector warmup’], while the other parts were kept fixed. Then the language model and the encoder were trained together with it [NVIDIA 2026 (Nano Omni), Section 3.1 SFT, ‘3.1.2 Stage 1: Vision SFT 16k’] on 214.8 billion tokens [NVIDIA 2026 (Nano Omni), Section 3.1 SFT, ‘3.1.2 Stage 1: Vision SFT 16k’]. The larger Nemotron 3.5 Super also began with the projector. Its joint fine-tuning was then divided into two steps with different mixtures, because learning vision and text at the same time is difficult [NVIDIA et al. 2026c, Section 3.1 Supervised Fine Tuning]. The reports compare no other order.

**To remember.** Training the new part alone first is the practice of one vendor. It has not been compared with other orders in these reports.

### Removing bad examples

Filters differ mainly in their price. *Rules* examine the text, for example for repetitions, a missing end, or the name of another company’s model. *Checks* determine whether an answer is correct, by comparison with a known result or by running a program. *Scores* are opinions of a model, which has to read every candidate.

Rules are inexpensive and remove faults that would otherwise be imitated. Olmo 3 removed examples with, among others, non-commercial or unclear licences, incomplete reasoning, mentions of other developers, and excessive repetition [Olmo Team 2025 (Olmo 3), Section 4.2 Supervised Finetuning with Dolci Think SFT, ‘Step 2: filtering’]. Each rule affected between 0 and 1% of most sets [Olmo Team 2025 (Olmo 3), A.7 Post-Training Additional Data Details, ‘A.7.1 Filtering for Dolci Think -SFT’]. In a set of two million examples even 0.1% is 2,000 conversations. Whether so few teach a habit has not been measured in these reports.

Whether the removal of *wrong* answers helps is less clear. OpenThoughts compared several filters by training Qwen2.5-7B-Instruct, a model that had already been fine-tuned. From 63,200 examples, each filter supplied 31,600. Training on all examples without any filter was about as good as every filter [Guha et al. 2025, Section 4.5 Answer Filtering], and the authors omitted this step. On the average of all evaluations, the best filter exceeded a *random* half by 2.5 points for data on programming and by 1 point for data on science. For data on mathematics none did. A correct result is thus not the only useful property of an example, since a long attempt with a wrong end can still show useful steps (our interpretation).

One rule follows from the cost alone, whatever a single comparison shows. A filter that halves the data also halves the training time, but so does a random choice. A filter is worth its cost only if its selection trains a better model than a random selection of the same size.

**To remember.** Remove by rules what must not be imitated. Compare every more expensive filter with a random selection of equal size.

The comparison of filters in numbers

Average scores of the 7B model in the experiments of OpenThoughts, by kind of data (Guha et al. 2025):

| Data        |                        All 63,200 |                       Random half | Best filter                                           |               Verification by GPT |
|:------------|----------------------------------:|----------------------------------:|:------------------------------------------------------|----------------------------------:|
| Mathematics | 41.9 [Guha et al. 2025, Table 45] | 41.6 [Guha et al. 2025, Table 45] | 41.1, shortest answers [Guha et al. 2025, Table 45]   | 40.0 [Guha et al. 2025, Table 45] |
| Code        | 42.2 [Guha et al. 2025, Table 44] | 39.8 [Guha et al. 2025, Table 44] | 42.3, a small classifier [Guha et al. 2025, Table 44] | 40.7 [Guha et al. 2025, Table 44] |
| Science     | 38.3 [Guha et al. 2025, Table 46] | 36.5 [Guha et al. 2025, Table 46] | 37.5, longest answers [Guha et al. 2025, Table 46]    | 35.6 [Guha et al. 2025, Table 46] |

Each score is an average over evaluations of code, mathematics, and science. On the science evaluations alone, the best filter for science data scored 48.8 [Guha et al. 2025, Table 46], the same as the random half [Guha et al. 2025, Table 46], and all data 51.9 [Guha et al. 2025, Table 46].

The standard errors of the averages are 0.3 to 0.5. By our reading they describe repeated evaluations and not repeated training. The best of several filters also looks better than it is, because it was selected after the results were known (the winner’s curse).

Llama 3 used scores in another way. Two judges, a reward model and a language model, disagreed often. Examples accepted by either of them were kept, since the combination had the highest recall [Grattafiori et al. 2024, Section 4.2 Post-training Data, ‘4.2.3 Data Processing and Quality Control’] on an internal test. Recall is the share of the good examples that are found. The passage does not say how many bad ones were accepted as well.

**To remember.** In this experiment no filter was better than all data by more than the error of the evaluation.

### Overlap with evaluations

If a question of an evaluation is in the training data, the score measures memory. Lecture 2.2 §7 describes the methods of matching and what they miss. Three points are specific to SFT.

- **Compare the requests, not the answers.** The answers were often generated again, so they differ from the published solution. Tülu 3 therefore compared the requests alone [Lambert et al. 2024a, Section 3.2 Prompt Decontamination].
- **Expect overlap.** Some sets were built from the same sources as the evaluations. From one collection for mathematics, Tülu 3 removed 11.3% [Lambert et al. 2024a, Table 8], the largest of five shares. A later study searched by meaning in the post-training data of Olmo 3 and in 1% of its pretraining data. Although the team had filtered the post-training data by shared word sequences, the study found counterparts for 76% of one programming test and for all of another [Spiesberger et al. 2026, Abstract]. Many of these are different problems with the same solution (see Lecture 2.2 §7).
- **Repeat the comparison for every new evaluation.** Sets that were clean before may overlap with it.

**To remember.** Compare the requests with every evaluation in use, by meaning as well as by wording. Repeat this when an evaluation is added.

### Published data sets

| Model                  |                                                       Examples or requests |             Tokens | Answers written by                                 |
|:-----------------------|---------------------------------------------------------------------------:|-------------------:|:---------------------------------------------------|
| InstructGPT, 2022      |                           13,000 [Ouyang et al. 2022, Section 3.2 Dataset] |         not stated | people                                             |
| Tülu 3, 2024           |                               0.94 million [Lambert et al. 2024a, Table 7] |         not stated | people, GPT-4o, and others                         |
| DeepSeek-V3, 2024      | 1.5 million [DeepSeek-AI et al. 2024b, Section 5.1 Supervised Fine-Tuning] |         not stated | models of the developer, people check part of them |
| DeepSeek-R1, 2025      |                     0.80 million [DeepSeek-AI 2025 (DeepSeek-R1), Table 5] |        4.3 billion | its own checkpoint, and others                     |
| Olmo 3 Think 32B, 2025 |                           2.25 million [Olmo Team 2025 (Olmo 3), Table 17] | about 22.6 billion | mostly QwQ-32B, and other open models              |
| Llama-Nemotron, 2025   |                                33 million [Bercovich et al. 2025, Table 2] |         not stated | several open models                                |
| INTELLECT-4, 2026      |                5.2 million [Intellect et al. 2026, Section 1 Introduction] |         74 billion | open models                                        |

The numbers of examples are not comparable. One example can be a single line or a session of an agent with many turns. An example has about 850 tokens on average in Llama 3’s data and about 14,000 in INTELLECT-4. The tokens, multiplied by the epochs, determine the compute.

> **Calculation.** Tokens in three data sets: DeepSeek-R1: 804,745 × 5,355 = 4.3 billion; INTELLECT-4: 74 billion ÷ 5.2 million = about 14,000 in each example; Llama 3: 846 in each example

Nor does supply determine the mixture. Of the 23.3 million requests available to Tülu 3, 94% belong to a single collection for mathematics. Only 50,000 of its 22 million [Lambert et al. 2024a, Table 7] were used, 5% of the final set.

> **Calculation.** The largest source of Tülu 3: 21,972,791 ÷ 23,327,961 = 94% of the available prompts; 50,000 ÷ 939,344 = 5% of the prompts used

**To remember.** Compare data sets by tokens and by the abilities they cover, and not by the number of examples.

#### The price of selecting with a model (research level)

Scoring every candidate has a price that can be estimated. A forward pass requires 2N operations for each token and training 6N (see Lecture 1.1 §1). A method that needs two forward passes with the full model therefore costs two thirds of an epoch over the whole pool. It saves operations against training on everything only if the discarded share, times the number of epochs, exceeds two thirds. Against a random selection it never saves any.

> **Calculation.** Price of scoring: Two forward passes: 2 × 2N = 4N operations for each token; Training: 6N for each token and epoch; 4 ÷ 6 = two thirds of an epoch

Methods with gradients cost more. LESS selects examples whose gradients resemble those of a target task, and 5% of the data often sufficed for it to exceed the full set [Xia et al. 2024, Abstract], for models of 7 and 13 billion parameters and one target at a time. Its features took 48 hours on one A100 [Xia et al. 2024, Table 4] for about 270,000 examples [Xia et al. 2024, Section 5.1 Experimental Setup, ‘Training datasets’]. At this rate, the pool of Tülu 3 would need about 4,100 A100-hours for examples of similar length, and more with a larger model. The authors report that a smaller model can select for a larger one [Xia et al. 2024, Abstract], which reduces this cost.

> **Calculation.** Scoring a large pool with gradients: 48 h × 23,327,961 ÷ 270,000 = about 4,100 A100-hours

#### Variety for later reinforcement learning (research level)

If reinforcement learning follows, a varied set can be better than one with the highest accuracy. Zhang et al. selected examples that solve a problem by different routes. Compared with similar routes, and with the same number of examples, the model solved more problems after reinforcement learning [Zhang et al. 2026g, Abstract], although its mean accuracy before that stage was slightly lower [Zhang et al. 2026g, Abstract]. The authors suggest that reinforcement learning needs requests at which the model sometimes succeeds and sometimes fails. The experiments used small models.

## 5. All weights, or an adapter

**In short.** An adapter is a small set of additional weights that is trained while the model itself is frozen. At rank 16 on a 70B model it reduces the memory for weights and optimiser by about seven eighths, but the computation by a third at most. On small and medium data sets it can reach the quality of full training if its rank is high enough and it is applied to all layers.

Training all weights requires the same memory for each parameter as pretraining does, 16 bytes, or 1.12 TB for the 70B model (see Lecture 1.1 §3). This holds for a thousand examples as well as for a million. The alternative trains only a small addition to the weights.

### What an adapter saves

The common method is LoRA. It leaves a weight matrix $\mathbf W$ unchanged and adds the product of two thin matrices, $\mathbf B\mathbf A$. The number of columns of $\mathbf B$, which is also the number of rows of $\mathbf A$, is called the *rank*. For a matrix of 8,192 by 8,192, or 67 million numbers, an addition of rank 16 has only 262,144. All these pairs together are the *adapter*. After training, the product can be added to the weights, so that the model is as fast as before [Hu et al. 2021, Section 4.1 Low-Rank-Parametrized Update Matrices]. Lecture 7.6 §4 explains how one replica serves many adapters of the same model.

**Memory.** An adapter of rank 16 on all matrices of the 70B model has 207 million numbers. Its training state requires 3.3 GB. The frozen weights need no gradient and no optimiser state, only their 140 GB. Together this is 143 GB in place of 1,120 GB, or 13%. Activations are added in both cases.

> **Calculation.** An adapter of rank 16 on all matrices of the 70B model: Sum of the dimensions of the matrices in one layer: 161,792; 16 × 80 layers × 161,792 = 207 million numbers; At 16 bytes each: 3.3 GB; With the frozen weights: 140 + 3.3 = 143 GB; 143 ÷ 1,120 = 13%

**Computation.** The saving is much smaller. Every token still passes through all frozen weights. In the backward pass, the error has to be propagated through them too, because the adapters of earlier layers need it. Only the gradient of the large matrices is omitted, one of three matrix products. About 67% of the operations remain. If activations are recomputed, or if attention over long sequences is a large part of the work, more remains.

> **Calculation.** Operations with an adapter, for each token: All weights trained: 6 × 70 billion = 420 billion; Weights frozen: 4 × 70 billion = 280 billion, and about 1.2 billion for the adapter; (280 + 1.2) ÷ 420 = 67%

A model whose training state fills fourteen GPUs of 80 GB thus fits on two, with little room for activations. The run on these two nevertheless takes long for a large data set, because each GPU has to process much more. One measurement by the authors of LoRA agrees in magnitude: on GPT-3, the rate per GPU increased from 32.5 to 43.1 tokens per second [Hu et al. 2021, Section 4.2 Applying LoRA to Transformer], by a third.

**To remember.** An adapter saves most of the memory and at most a third of the operations. It makes a run possible on few accelerators, and not necessarily short.

### When an adapter is enough

The answer depends on the amount of data in relation to the size of the adapter. Two studies show both sides.

Biderman et al. trained Llama 2 7B on code and mathematics. For a set of 73 million tokens of programming tasks, a high rank of 256 matched the training of all weights [Biderman et al. 2024a, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning], with 0.498 against 0.497 on one test, whereas rank 16 reached 0.358. A more sensitive evaluation with several attempts for each problem still favoured full training below 64 attempts [Biderman et al. 2024a, Section 4.1 Target-domain performance: LoRA at low ranks underperforms full finetuning]. When the authors continued *pretraining* on up to 20 billion tokens, no rank closed the gap (Biderman et al. 2024a). In return, the adapters preserved the abilities outside the trained domain better [Biderman et al. 2024a, Abstract].

Thinking Machines later tested Llama 3 and Qwen3 models with ranks from 1 to 512. For small and medium sets of instructions and reasoning, the adapters performed as well as full training [Schulman and Thinking Machines Lab 2025, LoRA Without Regret, What matters for LoRA]. One condition was that all layers are adapted, especially the feed-forward parts [Schulman and Thinking Machines Lab 2025, LoRA Without Regret, Discussion]. Adapters on attention alone were worse even at an equal number of parameters.

For the largest sets of §4, with billions of tokens, we found no published comparison. The reports on the models in that table do not mention an adapter for their final SFT, as far as a search of their texts can show. These teams had large clusters, so memory was probably not their limit (our inference).

**To remember.** Use an adapter if memory is scarce and the data set is small or medium. Adapt all layers, choose a rank that suits the amount of data, and compare two ranks before you attribute a weak result to the data.

The size of an adapter, and a base in 4 bits

With $e$ bytes for each number, rank $r$, and $L$ layers, an adapter occupies

$$
M = e\, r\, L \sum (d_{\mathrm{in}} + d_{\mathrm{out}}),
$$

where the sum includes the two dimensions of every adapted matrix of a layer. The size thus grows with the *sum* of the dimensions, whereas the matrix grows with their product. In the 70B model, rank 16 gives 131 MB for the attention matrices alone and 414 MB for all.

> **Calculation.** Sizes at rank 16, with 16-bit numbers: One layer: attention 51,200, feed-forward part 110,592; Attention only: 2 bytes × 16 × 80 × 51,200 = 131 MB; All matrices: 2 bytes × 16 × 80 × 161,792 = 414 MB

Since the frozen weights are almost the entire memory, they can be stored with fewer bits. QLoRA trains adapters on a frozen base of 4 bits [Dettmers et al. 2023, Abstract]. Its authors report that a 65B model then needs less than 48 GB in place of more than 780 GB [Dettmers et al. 2023, Section 1 Introduction]. By our count the weights of the 70B model with the adapter take 39 GB, so that one accelerator with 80 GB suffices for examples of 4,096 tokens, but not for 32,768.

> **Calculation.** The 70B model on one accelerator of 80 GB: Weights at 4.127 bits: 36.1 GB; With the state of the adapter: 39.4 GB; One example of 4,096 tokens, activations recomputed: 6.5 GB more; One of 32,768 tokens: 52 GB more

**To remember.** The rank and the choice of matrices determine the size of the adapter. The frozen weights determine the memory of the run.

#### Capacity, batch size, and variants (research level)

**Capacity.** Thinking Machines cites earlier work on synthetic data, according to which a network can store 2 bits for each parameter [Schulman and Thinking Machines Lab 2025, LoRA Without Regret, How much capacity is needed by supervised and reinforcement learning?]. It estimates that a data set contains about 1 bit for each token [Schulman and Thinking Machines Lab 2025, LoRA Without Regret, How much capacity is needed by supervised and reinforcement learning?]. An adapter of rank 16 on the 70B model would then hold about 414 million tokens. One epoch of Olmo 3 Think 32B is 55 times as much. The authors note that the estimate is higher than what is needed to generalise [Schulman and Thinking Machines Lab 2025, LoRA Without Regret, How much capacity is needed by supervised and reinforcement learning?], so it can only show an order of magnitude.

> **Calculation.** A rough capacity: 2 bits for each number, 1 bit for each token: 2 × 207 million = 414 million tokens; Olmo 3 Think 32B, one epoch: 22.6 billion ÷ 0.414 billion = 55 times as many

**Batch size.** In the same study, adapters tolerated large batches less well in some settings, at every rank [Schulman and Thinking Machines Lab 2025, LoRA Without Regret, Batch size effects], which was tested on 10,000 examples. This limits the number of accelerators among which such a run can be divided (Schulman and Thinking Machines Lab 2025, LoRA Without Regret).

**Variants.** Many modified forms of LoRA have been proposed. Lee et al. compared nine with the original and found that after tuning of the learning rate all reached similar results, within 1 to 2% [Lee et al. 2026a, Abstract], for models from 0.6 to 13 billion parameters [Lee et al. 2026a, Section 1 Introduction]. The learning rate therefore deserves attention before the variant. For LoRA, Thinking Machines found a rate ten times that of full training [Schulman and Thinking Machines Lab 2025, LoRA Without Regret, Optimal learning rates for LoRA vs. FullFT] to be best in its experiments.

## 6. The training job

**In short.** Fine-tuning a large model is a distributed job even with few examples, because the model is large. Conversations differ in length, which causes two problems. The loss must be divided by the number of counted tokens in the whole step, and not separately on each accelerator. In addition, sequences of equal length can require unequal work, so accelerators wait. In one documented project, 93% of the compute was spent on development and only 7% on final runs.

The methods for distributing a model are those of Part 4. What differs from pretraining is the input. In pretraining every sequence is full and nearly every token counts. In SFT the examples differ in length, in the number of tokens that count, and in the work they require.

### Size and layout

The SFT run of Tülu 3 70B occupied 64 GPUs for 50 hours, or 3,200 GPU-hours. With 128 examples in a step [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘Training Settings’], two epochs are about 14,700 steps. The report does not state the number of tokens, but the length limit gives an upper bound of 7.7 billion. At six operations for each parameter and token, these would use at most 28% of the peak rate of the GPUs. Most conversations are shorter than the limit, so the real value is lower.

> **Calculation.** The fine-tuning run of Tülu 3 70B: 64 GPUs × 50 h = 3,200 GPU-hours; 2 epochs × 939,344 ÷ 128 = about 14,700 steps; Tokens, at most: 2 × 939,344 × 4,096 = 7.7 billion; Operations, at most: 6 × 70 billion × 7.7 billion = 3.2 × 10²¹; Peak of the GPUs: 989 × 10¹² × 3,200 h × 3,600 s = 11.4 × 10²¹; Used, at most: 28%

The size of the job is due to the model. Its training state of 1.12 TB, divided equally among 64 accelerators, is 17.5 GB on each. The activations of one example of 4,096 tokens add about 6.5 GB if they are recomputed. The report does not describe the layout that was used.

> **Calculation.** Memory of one accelerator among 64: Training state: 1,120 ÷ 64 = 17.5 GB; Activations of one example of 4,096 tokens, recomputed: inputs of 80 layers 5.4 GB, one layer in full 1.1 GB; Together about 24 GB, before buffers

An SFT job starts from a checkpoint that a larger job wrote in another layout. Lecture 5.2 §6 explains how it is loaded. The size of the batch then limits how many accelerators are useful. Each step of the example contains 128 conversations. With more than 128 accelerators, several of them would have to share one conversation, and a larger batch would give fewer updates from the same data.

**To remember.** A small data set does not make a small job. The model determines the number of accelerators at least needed, and the batch how many can be used.

Compute of two other projects, for comparison

Reported sizes differ widely. One of the runs of Olmo 3 Think 32B took about 9,000 GPU-hours [Morrison et al. 2026, Table 4], on 256 GPUs. The post-training of DeepSeek-V3 took 5,000 of 2.8 million GPU-hours in the final runs [DeepSeek-AI et al. 2024b, Table 1].

**To remember.** Before you compare such numbers, establish which runs and stages they include.

### One average for the whole step

§1 divided the loss of an example by the number of its counted tokens. A step contains many examples, distributed over accelerators and over micro-batches that are processed in turn. No single accelerator knows how many tokens count in total.

Let the two conversations of §1 lie on two accelerators. The first has 5 tokens that count, with a loss of 4.02 in total, and the second has 3, with 1.31 (for assumed probabilities of 0.6, 0.9, and 0.5). The average over all eight tokens is 0.67. If each accelerator divides by its own number and the two results are averaged, one obtains 0.62. The difference in the value is small, but the weights have changed. In the first form each token has the weight 1/8. In the second, a token of the first conversation has 1/10 and one of the second 1/6.

> **Calculation.** Two ways to average: Over the tokens: (4.02 + 1.31) ÷ 8 = 0.67, weight of each token 1/8; Over the examples: (0.80 + 0.44) ÷ 2 = 0.62; Weight of a token in the first: ½ × 1/5 = 1/10, in the second: ½ × 1/3 = 1/6

With real lengths the effect is larger. An answer of 5 tokens beside one of 500 gives each of its tokens a hundred times the weight. The weights also depend on how the examples were distributed. If the memory allows fewer examples in a micro-batch, or the batch is divided among more accelerators, the same data and settings optimise a different objective.

The team of Tülu 3 found this fault when two of its training programs gave different results. It notes that a change of the accumulation can then have large effects on performance [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘4.3.2 Batch Aggregation’]. The remedy is simple: the total loss of all batches in a step is divided by the total number of tokens in them [Hugging Face blog 2024, Fixing Gradient Accumulation, ¶11], where for SFT only the tokens that count are included. The accelerators have to exchange one number before the update.

It can be reasonable to give each *example* the same weight. This should be a decision, and not a consequence of the memory of an accelerator.

**To remember.** Divide by the number of counted tokens of the whole step. Test it: the same batch, cut into different micro-batches, must give the same gradient, apart from rounding.

Factors for the gradient, and the sum in place of an average

Let a step consist of $J$ micro-batches on all accelerators together, and let $n$ be the number of counted tokens in the step. If the program *averages* the gradients of the micro-batches, each has to multiply its summed loss by $J/n$. If it *adds* them, the factor is $1/n$. The factor has to be applied before the gradient is clipped.

Tülu 3 avoided the denominator and used the plain sum, which gives all tokens the same weight and requires another learning rate [Lambert et al. 2024a, Section 4.3 SFT Recipe and Analyses, ‘4.3.2 Batch Aggregation’]. The gradient then grows with the number of tokens, and Yao et al. observed very large values at long sequences [Yao et al. 2025, Section 4.3 Dynamic Training Pipeline]. A learning rate therefore belongs to one form of the loss. A user who combined the published learning rate of Tülu 3 8B with a later version of the program obtained 59.9 in place of 75.6 [open-instruct issue 1728, Performance gap] on a test of mathematics. The discussion does not establish how much of this is due to the loss [open-instruct issue 1728, Comment (abhishekraok, 2026-10-05)].

**To remember.** Take the learning rate and the form of the loss from the same recipe.

### Equal tokens, unequal work

Packing gives each accelerator the same number of tokens. It does not give each the same work. The work in the weight matrices is proportional to the number of tokens, whereas the work of attention grows with the square of the length of each *conversation*, because tokens see only their own one. Two conversations of 2,000 tokens require twice the attention work of four with 1,000.

How much this matters depends on the length. In training, attention adds for each token 6 operations for each layer, each number of the width, and each token of its example (see Lecture 1.1 §1). For the 70B model, it equals the work in the matrices when a single example has about 106,800 tokens. The work of a sequence filled with one example, relative to its work in the matrices, is then as follows.

| Length of the sequence | One long example | Conversations of 1,024 tokens |
|-----------------------:|-----------------:|------------------------------:|
|                  4,096 |             1.04 |                          1.01 |
|                 32,768 |             1.31 |                          1.01 |
|                131,072 |             2.23 |                          1.01 |

At the 4,096 tokens of the running example the difference is negligible. At 131,072 tokens, an accelerator with one long document has 2.2 times the operations of one with short conversations, and requires 2.2 times as long at the same rate. This count includes only earlier tokens, as in Lecture 1.1. A program that computes all pairs and discards half of them doubles the part of attention, and models with cheaper attention (see Lecture 3.2) reduce it.

> **Calculation.** Work of a sequence, relative to its work in the weight matrices: Attention equals the matrices at 70 billion ÷ (80 × 8,192) = about 106,800 tokens in one example; 4,096 tokens: 1 + 4,096 ÷ 106,800 = 1.04; 32,768 tokens: 1.31; 131,072 tokens: 2.23; Conversations of 1,024 tokens each: 1.01; 2.23 ÷ 1.01 = 2.2

All accelerators wait for the slowest in each step. With more of them, it is more likely that one holds a long document. Figure 3 shows this for a mixture like that of Llama 3, in which 0.11% of the examples are long.

**Figure 3.** Equal numbers of tokens, and different times. Each row is an accelerator with one sequence of 131,072 tokens in each step (green: work, pink: waiting). In the order of arrival, 32 accelerators wait 30% of the time. With 8 it is 13%, and with 128 it is 46%. *Try:* place sequences of similar work into the same step. The waiting falls below 1%. *Simplified:* the lengths are synthetic, with the averages of Llama 3’s data and an assumed scatter. Operations are read as time, and communication is omitted.

The remedy is to sort. If sequences with similar work are placed in the same step, no accelerator waits long. This requires many steps to choose from: with six steps in place of 100, 7 to 14% of the time is still lost in our simulation. It has another price, because some steps then consist only of long documents. Yao et al. tested two measures of this kind with a 70B model and a mixture of short and long data. Separate sequence lengths for short and long examples reduced the time by 25%, and balanced work in addition reduced it by a further 7% (Yao et al. 2025).

> **Calculation.** Two measures in turn, 70B model: Two lengths: 44.4 → 33.3 GPU-days, 25% less; Balance in addition: 33.3 → 31.1, 7% less

**To remember.** For a model like that of the example, balance the work and not only the tokens if single conversations exceed about 32,000 tokens (our count, in which such a conversation adds 31% to the work). If a program computes all pairs, the limit is about half of this. For short conversations, equal numbers of tokens are sufficient.

Packing and balance, measured

**Padding against packing.** Yao et al. trained Llama 3.1 8B on data of Tülu 3. At a length of 4,096, random batches took 8.0 GPU-days, and packed ones 3.1 [Yao et al. 2025, Table 3]. In the random batches 42% of the positions were padding. Sorting the examples by length was almost as good, with 3.3.

**Balance.** For Llama 3.1 70B on a mixture of short and long data, the same authors added two measures in turn (Yao et al. 2025):

| Measures                                     |                        GPU-days |
|:---------------------------------------------|--------------------------------:|
| One length for all sequences                 | 44.4 [Yao et al. 2025, Table 6] |
| Separate lengths for short and long examples | 33.3 [Yao et al. 2025, Table 6] |
| Balanced work in addition                    | 31.1 [Yao et al. 2025, Table 6] |

The average score was 72.2 with and without both measures. The authors measured their own method.

**Fewer steps.** If packing puts more examples into a step, the number of updates decreases. In a test of Kundu et al. with 7B models, packing as tightly as possible raised the throughput, but the loss was worse after one epoch, because far fewer steps were taken [Kundu et al. 2024, Section 4.1 Main Results]. The number of examples in a step should therefore remain the same when packing is introduced.

**Boundaries in other layers.** Restarted positions inform the attention layers only. In a model with recurrent layers, users found that their state continued across the boundary [Transformers issue 44717, Comment (sdharani91, 2026-03-18)]. A test finds this: two examples must give the same outputs packed and separately, up to rounding.

**To remember.** Compare packed with separate examples before a large run, and keep the number of examples in a step when packing is introduced.

Examples longer than one accelerator can hold, and training in the number format of service

**Very long examples.** An example of 131,072 tokens is divided over several accelerators (see Lecture 4.2 §3). If one layout applies to the whole job, short examples are divided as well and pay for communication that they do not need. Wang et al. measured this for a 7B model: with 8,000-token sequences, communication took 7.8% of the time in groups of 8, which lie within one server, and 42.4% in groups of 32, which extend over several [Wang et al. 2024e, Table 1]. Systems therefore use two layouts, or groups of different sizes within one step.

**Number format.** If a model will be served with 4 or 8 bits, the rounding can already be simulated in training, which is called quantisation-aware training. Kimi K3 does this from SFT onward, with weights of 4 and activations of 8 bits [Team et al. 2026b, Section 4.1 Method, ‘4.1.1 Supervised Fine-Tuning’], and GLM-5 also uses 4-bit weights in SFT [GLM-5 Team 2026, Section 2.4 Training Infrastructure, ‘2.4.3 INT4 Quantization-aware training’]. Beam was instead converted after training, without further training [Team et al. 2026c, Section 4.5 Quantization]. None of these passages compares the two ways.

**To remember.** Separate layouts for short and long examples avoid unnecessary communication. Whether SFT should simulate the number format of service is not decided by these reports.

### Unequal numbers of sequences

Packing causes one more problem at the end of the data. In a run of Qwen3 32B on 16 GPUs, the examples had been divided equally. After packing, one accelerator had 30,835 sequences and another 30,888, a difference of 0.17% [Kim et al. 2026f, Section 5.3 Root cause: per-rank packed-block imbalance]. When the first had finished its data, it began to save the checkpoint, whereas others still waited for its gradient. All 16 GPUs stood still for three hours [Kim et al. 2026f, Section 5.1 Observed symptom], without an error message. Lecture 1.5 §6 explains how such a hang is found.

A short trial run cannot reveal this fault, because it never reaches the end of the data. It is prevented if all accelerators agree on the smallest number and stop there.

**To remember.** Before the start, compare the number of sequences on all accelerators, and run one small data set to its end.

### The cost of trying

The final run is a small part of the compute. In the Olmo 3 project, all SFT runs together took about 300,000 GPU-hours, of which 21,000 were final runs [Morrison et al. 2026, Table 5]. The other 93% were development, which in this study comprises searches for settings, experiments with the mixture, ablations, and failed runs. For pretraining, the share of development was 68% [Morrison et al. 2026, Table 5]. One reason is probably the size of a run. Pretraining on the full scale can hardly be repeated, whereas an SFT run can, so decisions can be made by comparing several runs.

For planning, this has a consequence. A saving of 10% on the final runs alone would be 0.7% of the total, whereas the same saving on every run is worth about 30,000 GPU-hours. And a wrong mask that is found only after a series of runs has cost all of them. The shares are those of one project.

> **Calculation.** Two savings of 10%: On the final runs only: 0.1 × 21,293 = 2,129 GPU-hours, or 0.7% of all; On every run: 0.1 × 299,635 = 29,964

**To remember.** Plan compute for many runs and not for one. Check template, mask, and average before the first experiment, because each fault is multiplied by the number of runs.

#### Reasoning that later turns do not see (research level)

Many reasoning models remove the reasoning of earlier turns from the context. A training example with several turns then needs a different context for each answer. One pass for each turn multiplies the work. Goru et al. place each answer in the sequence twice, once with its reasoning as a target and once without it as context, and prove that the loss is identical [Goru et al. 2025, Abstract]. Laguna avoids the problem by keeping all earlier reasoning visible [Abadji et al. 2026, Section 4.1 Special Tokens and Templates, ‘4.1.2 Formatting and Structured Outputs’].

## 7. Summary

**In short.** An example is a conversation written as one sequence, of which only the answers and their end tokens count. The choice of examples determines the behaviour, and it has to be tested on the model in question. The data are produced by a pipeline that runs many times, and the job needs one average for the whole step. In the one project that is documented in this detail, most of the compute was spent on development.

**What the small example has shown.** Of its 16 tokens, 5 count, and each is predicted by the output one position before it. The loss is the sum over these five, divided by five. If the mask is lost, only 17% of the loss is due to the answer, with the losses that we assumed, although the curve would still fall. Two packed conversations must neither see each other nor share a target.

**Decisions and their usual answers.** The table lists what the evidence in this lecture supports.

| Decision                  | Usual choice                                                                                                            | Reason                                                                            |
|:--------------------------|:------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|
| Which tokens count        | answers and their end tokens                                                                                            | the rest is written by others in service (§1)                                     |
| How to verify the mask    | read the counted tokens of some final examples from each source                                                         | the loss curve does not show a wrong mask (§2)                                    |
| What to store             | messages with origin and results of checks                                                                              | formats and filters change (§2, §4)                                               |
| What to add to a mixture  | one kind at a time, evaluated on several abilities                                                                      | gains can have side effects, and kind and amount should be varied separately (§3) |
| Which teacher             | the one whose student is best in a small run                                                                            | in one comparison the best model was not the best teacher (§4)                    |
| Which filter              | rules first, others only if they beat a random selection                                                                | in one comparison no filter was better than all data (§4)                         |
| All weights or an adapter | all weights for final runs on billions of tokens, otherwise an adapter of sufficient rank on all layers is worth a test | memory falls by seven eighths at rank 16, computation by a third at most (§5)     |
| How to average            | over the counted tokens of the whole step                                                                               | otherwise the weights depend on the micro-batches (§6)                            |
| How to pack               | equal tokens for short conversations, equal work for long ones                                                          | attention grows with the square of the length (§6)                                |

**To remember.** Two questions prevent most errors. What does the model learn from the tokens that count? And how much does each of them weigh?

## 8. Open questions

- **Does a data decision made on a small model hold for a large one?** Teachers, filters, and proportions are chosen, in the reports read here, mostly on models of about 7 billion parameters or on 100,000 examples. We found no published test of how often the order changes on the full model.
- **What does a wrong mask cost?** The reports show that masks are lost, and not how much worse a large model becomes. A few runs with planted faults would show how much checking is justified.
- **How can SFT data be judged before the later stages?** A set with a lower score after SFT can be better after reinforcement learning (§3). An early measurement that predicts the final result is not known for large models.
- **When is a partial repetition enough?** A new evaluation affects only some examples. The sources do not say when a short additional training suffices, and when the run has to start again.

## 9. Check yourself

**Explain**

1.  The header of the assistant does not count in the loss, but the end token does. Both are inserted by the template. Why are they treated differently?
2.  Two accelerators each hold a sequence of 65,536 tokens for the 70B model. One contains a single document, the other conversations of about 2,000 tokens. Why does the second one wait, and roughly for how long?

**Estimate**

3.  An example has 4 counted tokens with losses of 1.2, 0.3, 0.1, and 0.4. Twelve further tokens would have a loss of 1.5 on average. What is the loss of the example with the correct mask, and what is it if the mask is lost? What share of the second value is due to the answer?
4.  An adapter of rank 32 is applied to all matrices of the 70B model. How much memory do the frozen weights and the training state of the adapter need? A colleague expects the run to become ten times as fast. What do you answer?

**Diagnose**

5.  To save memory, a team halves its micro-batches and doubles their number. Nothing else changes, but the model now performs differently on long answers. In one step, two micro-batches had 20 and 980 counted tokens. What is the probable cause, and how large is the effect in this step?
6.  After fine-tuning, a model answers correctly and then writes a new question in the name of the user. The loss curve looked normal. Name two possible faults, and the check that distinguishes them.

**Decide**

7.  The data are packed and ready when your team adopts a new evaluation. Which steps have to be repeated, and which not? What changes if the team obtains a better teacher instead?
8.  A paper reports that 1,000 selected examples did about as well as 59,000. The model was already fine-tuned, and the evaluation was competition mathematics. You are to fine-tune a base model as a general assistant, and a colleague proposes to use 1,000 examples. What do you recommend?

Answers

1.  In service the program writes the header, so the model never has to produce it. The end of the answer has to come from the model, because only it can decide when the answer is complete (§1).
2.  The work in the matrices is equal, but attention grows with the square of the length of each conversation. The document costs 1 + 65,536 ÷ 106,800 = 1.61 units and the conversations 1 + 2,000 ÷ 106,800 = 1.02. The second accelerator waits for more than a third of the step, since (1.61 − 1.02) ÷ 1.61 = 37% (§6).
3.  With the mask: 2.0 ÷ 4 = 0.50. Without it: (2.0 + 12 × 1.5) ÷ 16 = 1.25. The answer accounts for 2.0 of 20, or 10% (§1).
4.  Rank 32 has twice the numbers of rank 16, or 414 million. Their state takes 6.6 GB, and with 140 GB of weights the sum is about 147 GB, before activations. The operations fall by a third at most, so the run becomes at most about 1.5 times as fast on the same accelerators (§5).
5.  The loss is averaged in each micro-batch and then over the micro-batches. A token in the first has the weight 1/40 and one in the second 1/1,960, a ratio of 49. Smaller micro-batches differ more in their numbers of tokens. The sum has to be divided by the 1,000 counted tokens of both (§6).
6.  The end token may have been left out of the mask, so that the model was not taught where to stop. Or the model does produce the end token, but the serving program uses another version of the template and does not stop there. Print the counted tokens of some final examples: in the first case the end token is missing, in the second it is present, and has to be compared with the token at which the serving program stops. If the questions of the user appear as well, the mask was lost, and the model was also trained to write them. This alone would not prevent it from stopping (§2).
7.  The comparison with the new evaluation and the evaluation itself are repeated in any case. If the comparison finds an overlap, examples are removed, and the steps from the conversion to the training are repeated as well. The requests, answers, filters, and proportions remain, unless many examples are removed. A better teacher changes the answers, so almost everything after the collection of requests is repeated. Only the comparison of the requests with the evaluations remains valid (§4).
8.  Do not transfer the result. The model of the paper had already been fine-tuned and probably had the ability, and the evaluation covered one subject. With 30 problems, the interval of the difference extends from −13 to +20 points, so the two sets were not shown to be equal. A base model has to learn the form of a conversation and many kinds of requests. Test nested subsets of a varied mixture, for example 1,000, 10,000, and 100,000 examples, on your model and with several evaluations (§3).

## 10. Limits of the evidence

**In short.** What large projects did is well documented. Why it was right is documented less well, because experiments that vary a single choice are mostly made on models of about 7 billion parameters. Many effects come from the vendors’ own evaluations.

- **Practice is not proof.** The descriptions of whole pipelines come from the developers. That several teams follow the same steps can mean that the steps are good, or that the teams read each other’s reports.
- **Controlled experiments are small.** The comparisons of filters and teachers used students of 7 or 8 billion parameters. The table of mixtures in §3 used up to 200,000 examples and an earlier model than the final one, with one run for each row, and kind and amount changed together.
- **The evidence on filters is divided.** OpenThoughts found no better scores than with the whole set of twice the size, s1 found careful selection much better than random on one of three evaluations, and most large projects filter without a published comparison. The studies differ in model, amount, and goal.
- **Faults were reported by users.** The reports on masks and averages show that a fault existed. Their effect on a large model was not measured.
- **Our numbers are simplified.** The probabilities of the small example are invented. The work of a sequence is a count of operations, and the figure in §6 assumes the scatter of the lengths. With less scatter among the long documents, 128 accelerators would wait 17% of the time, and with more 49%, in place of 46%.

**To remember.** Trust the mechanisms of §1 and §6 more than any single score in §3 and §4, and repeat such experiments on your own model.

Table of evidence

| Result                                                              | Source and setting                                                       | Kind of source                                                         |
|:--------------------------------------------------------------------|:-------------------------------------------------------------------------|:-----------------------------------------------------------------------|
| Steps, sizes, and settings of data sets                             | Tülu 3, Olmo 3, Llama 3, DeepSeek-V3 and R1, Llama-Nemotron, INTELLECT-4 | technical reports, 2024 to 2026                                        |
| Effect of one kind of example, mixed with the amount                | Olmo 3 on an internal OLMo 2 checkpoint; Tülu 3                          | experiments in reports, one run for each row or values not in our copy |
| Template with an end token best                                     | Tülu 3, Llama 3.0, early mixture                                         | experiment in a report, 2024                                           |
| Own format better by 6 to 8%                                        | Liu et al., three models                                                 | preprint, 2026, tool use only                                          |
| No detectable difference between 1,000 selected and 59,000 examples | s1, 32B model already fine-tuned, wide interval                          | paper, 2025, reasoning only                                            |
| Continuous gain up to 736,000                                       | Llama-Nemotron, programming                                              | report by the vendor, 2025                                             |
| Longer pretraining, worse fine-tuning                               | Springer et al., 1B model, not observed at 7B                            | paper, 2025                                                            |
| Better after SFT, worse after RL                                    | Zhang et al., reasoning tasks                                            | preprint, 2026                                                         |
| Best model not the best teacher                                     | OpenThoughts-Agent, 8B student, five teachers                            | preprint, 2026                                                         |
| Filters no better than all data                                     | OpenThoughts, 7B student                                                 | paper, 2025                                                            |
| Memory and rate of adapters                                         | Hu et al., Dettmers et al.                                               | papers, 2021 and 2023                                                  |
| When adapters match full training                                   | Biderman et al. (7B); Thinking Machines (Llama 3, Qwen3)                 | paper, 2024; company post, 2025                                        |
| Gains from packing and balance                                      | Yao et al., 8B to 70B                                                    | paper, own method                                                      |
| Standstill at the end of the data                                   | Kim et al., 32B on 16 GPUs                                               | field report, 2026, one case                                           |
| Compute of all SFT runs                                             | Morrison et al., Olmo 3                                                  | preprint, 2026, one project                                            |

## Further reading

- Lambert et al., *Tülu 3* (2024), §3 and §4: the most complete account of how a mixture was built and tested, with the fault in the average (Lambert et al. 2024a).
- Olmo Team, *Olmo 3* (2025), §4.2: sources, filters, and mixing experiments for a reasoning model (Olmo Team 2025 (Olmo 3)).
- Guha et al., *OpenThoughts* (2025): each step of the pipeline varied separately (Guha et al. 2025).
- Schulman and Thinking Machines Lab, *LoRA Without Regret* (2025): when an adapter equals full training (Schulman and Thinking Machines Lab 2025, LoRA Without Regret).
- Yao et al., *Hierarchical Balance Packing* (2025): unequal work and its remedy, with measurements (Yao et al. 2025).

## References

- Abadji et al. 2026. Laguna M.1/XS.2 Technical Report. https://arxiv.org/abs/2605.27605
- Bercovich et al. 2025. Llama-Nemotron: Efficient Reasoning Models. https://arxiv.org/abs/2505.00949
- Biderman et al. 2024a. LoRA Learns Less and Forgets Less. https://arxiv.org/abs/2405.09673
- Cao et al. 2026 (Qwen3-Coder-Next). Qwen3-Coder-Next Technical Report. https://arxiv.org/abs/2603.00729
- DeepSeek-AI 2025 (DeepSeek-R1). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. https://arxiv.org/abs/2305.14314
- GLM-5 Team 2026. GLM-5: from Vibe Coding to Agentic Engineering. https://arxiv.org/abs/2602.15763
- Goru et al. 2025. One-Pass to Reason: Token Duplication and Block-Sparse Mask for Efficient Fine-Tuning on Multi-Turn Reasoning. https://arxiv.org/abs/2504.18246
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Guha et al. 2025. OpenThoughts: Data Recipes for Reasoning Models. https://arxiv.org/abs/2506.04178
- Hu et al. 2021. LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
- Hugging Face blog 2024, Fixing Gradient Accumulation. Fixing Gradient Accumulation. https://huggingface.co/blog/gradient_accumulation/raw/main/README.md
- Intellect et al. 2026. INTELLECT-4: Technical Report. https://arxiv.org/abs/2612.35428
- Kim et al. 2026f. Operating Multi-Node Full Fine-Tuning on NVIDIA B300: A Field Report on Telemetry-Based Triage, Negative Results, and Operational Hardening. https://arxiv.org/abs/2608.05944
- Kundu et al. 2024. Enhancing Training Efficiency Using Packing with Flash Attention. https://arxiv.org/abs/2407.09105
- Lambert et al. 2024a. Tulu 3: Pushing Frontiers in Open Language Model Post-Training. https://arxiv.org/abs/2411.15124
- Lee et al. 2026a. Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning. https://arxiv.org/abs/2602.04998
- Liu et al. 2026g. On Effectiveness and Efficiency of Agentic Tool-calling and RL Training. https://arxiv.org/abs/2606.00135
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- Muennighoff et al. 2025. s1: Simple test-time scaling. https://arxiv.org/abs/2501.19393
- NVIDIA 2026 (Nano Omni). Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence. https://arxiv.org/abs/2604.24954
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OLMo-core source, data/utils.py (read 2026-12-23). allenai/OLMo-core: src/olmo_core/data/utils.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/utils.py
- open-instruct issue 1728. `reduce_loss=sum` removed in #1024 without deprecation warning: LR miscalibration and mean-of-microbatch-means under gradient accumulation (allenai/open-instruct #1728). https://github.com/allenai/open-instruct/issues/1728
- open-instruct source, dataset_transformation.py (read 2026-12-23). allenai/open-instruct: open_instruct/dataset_transformation.py. https://github.com/allenai/open-instruct/blob/main/open_instruct/dataset_transformation.py
- Ouyang et al. 2022. Training language models to follow instructions with human feedback. https://arxiv.org/abs/2203.02155
- Raoof et al. 2026. OpenThoughts-Agent: Data Recipes for Agentic Models. https://arxiv.org/abs/2606.24855
- Schulman and Thinking Machines Lab 2025, LoRA Without Regret. LoRA Without Regret. https://thinkingmachines.ai/blog/lora/
- Shi et al. 2024. Instruction Tuning With Loss Over Instructions. https://arxiv.org/abs/2405.14394
- Spiesberger et al. 2026. Soft Contamination Means Benchmarks Test Shallow Generalization. https://arxiv.org/abs/2602.12413
- Springer et al. 2025. Overtrained Language Models Are Harder to Fine-Tune. https://arxiv.org/abs/2503.19206
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Transformers documentation, Chat templates. Chat templates. https://huggingface.co/docs/transformers/chat_templating
- Transformers issue 44717. Support packed sequences for linear attention models (i.e. Qwen3.5) (huggingface/transformers #44717). https://github.com/huggingface/transformers/issues/44717
- TRL issue 3728. The assistant_only_loss field becomes ineffective when packing=True is enabled. (huggingface/trl #3728). https://github.com/huggingface/trl/issues/3728
- TRL issue 3781. Potential oversight or incompatibility in `SFTTrainer`: `assistant_only_loss=True` silently ignored when `use_liger_kernel=True` (huggingface/trl #3781). https://github.com/huggingface/trl/issues/3781
- TRL issue 3927. Using assistant_only_loss=True with sequence length > max_length fails silently (huggingface/trl #3927). https://github.com/huggingface/trl/issues/3927
- Wang et al. 2024e. FlexSP: Accelerating Large Language Model Training via Flexible Sequence Parallelism. https://arxiv.org/abs/2412.01523
- Xia et al. 2024. LESS: Selecting Influential Data for Targeted Instruction Tuning. https://arxiv.org/abs/2402.04333
- Yang et al. 2025a. Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
- Yao et al. 2025. Hierarchical Balance Packing: Towards Efficient Supervised Fine-tuning for Long-Context LLM. https://arxiv.org/abs/2503.07680
- Yu et al. 2026d. When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents. https://arxiv.org/abs/2612.28456
- Zhang et al. 2026d. Good SFT Optimizes for SFT, Better SFT Prepares for Reinforcement Learning. https://arxiv.org/abs/2602.01058
- Zhang et al. 2026g. Selecting Diverse SFT Traces Improves Post-RL Generalization. https://arxiv.org/abs/2609.33780
