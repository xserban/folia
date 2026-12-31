# Deduplication and decontamination

Source: https://xserban.github.io/folia/frontier-systems/posts/f2-2-matching-text/ · Version 0.23 (2026-12-26) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Li et al. 2024a, Deduplication methods], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how duplicates are identified and removed in billions of documents, how the same methods detect benchmark questions in training data, and how a model can be asked whether it has seen a text. This lecture continues Lecture 2.1, and Lecture 2.3 takes over the decision on how often each document is read.*

## Introduction

**In short.** A web crawl contains the same content many times: pages crawled again in later snapshots, articles mirrored on other sites, and boilerplate repeated on millions of pages. This lecture explains how such duplicates are identified in billions of documents and how many of them should be removed. The same matching methods also detect benchmark questions in the training data. A related question is put to the model instead of the corpus: whether a given text was part of its training data.

Lecture 2.1 followed web pages from the crawl to documents that have passed extraction, language identification, and rules on their form. These documents still contain many duplicates. Common Crawl revisits the same sites in every snapshot, news agencies distribute one article to hundreds of sites, and templates generate thousands of pages that differ only in a product name. In Olmo 3, the open model family that serves as the running example of Part 2, three quarters of the documents that passed the rules were removed as duplicates.

Duplicates matter for two reasons. A model memorises text that it sees many times, and a repeated document occupies tokens of a fixed budget that could have been allocated to new data. Both effects grow with the size of the corpus and of the model. At the same time, a document that appears on many sites is often one of high quality, so removing every copy can degrade the corpus. How much to remove is therefore a decision, and not a technical detail.

Three tasks share one principle, a score and a threshold. *Deduplication* identifies documents of a corpus that repeat one another, so that one copy is retained. *Decontamination* identifies training documents that contain items of an evaluation benchmark, so that a score measures ability and not recall. *Membership inference* asks a trained model, without access to its corpus, whether a given text was among its training data. In the first two tasks the score is a similarity between short representations of the texts, and in the third it is computed from the model’s token probabilities. Each method makes two kinds of error: it misses a true match, or it flags a false one.

**Running example.** Olmo 3, published by the Allen Institute for AI in 2025, is the example of Lectures 0.1 and 2.1 and of this one. Its report describes three stages of deduplication with their counts, names the settings of each stage, and describes a tool for decontamination (Olmo Team 2025 (Olmo 3)). Because its training data are public, other groups have since searched them for benchmark questions, so that a deduplicated corpus, its decontamination, and an independent audit can be compared on one example.

**Outline.** The background section defines the similarity of two documents and the measures by which a matching method is evaluated. §1 describes the kinds of duplicate and how much Olmo 3 removed. §2 treats exact matching, §3 the detection of near-duplicates, and §4 the cost of both at the scale of a whole crawl. §5 turns to documents that are alike in meaning. §6 asks how much should be removed. §7 and §8 treat benchmark questions in the training data and their effect on scores, and §9 membership inference.

**To remember.** Every method in this lecture is a score and a threshold. For each threshold, ask what it misses and what it removes in error, because both errors change the training data.

## Background: similarity and its errors

**In short.** A document is compared as the set of its n-grams, runs of a few consecutive words. The Jaccard similarity of two documents is the share of n-grams that they have in common. A matching method is evaluated by its precision, the share of its flags that are correct, and by its recall, the share of true duplicates that it flags.

Before the methods can be compared, two quantities have to be defined: a number for the similarity of two documents, and the measures by which a method that thresholds such numbers is evaluated. Readers who know both can continue with §1.

### Similarity of two documents

Two copies of an article that differ in a header, a footer, or one edited sentence are not equal as strings, yet most of their content is the same. To express this as a number, each document is cut into n-grams, runs of $n$ consecutive words or tokens, and treated as the set of its distinct n-grams. The sentence “the council voted on Tuesday” contains the three word 3-grams *the council voted*, *council voted on*, and *voted on Tuesday*. The Jaccard similarity of two sets $A$ and $B$ is the number of n-grams that they share, divided by the number of distinct n-grams that occur in either:

$$
J(A,B) = \frac{|A \cap B|}{|A \cup B|} .
$$

$J$ is 1 for identical sets and 0 for sets without a common element. The example of Figure 1 consists of a news paragraph and a copy with a different header and one changed phrase. The two have 57 and 56 word 3-grams, of which 47 are shared, so $J = 0.71$.

> **Calculation.** Jaccard similarity of the example: All distinct 3-grams: 57 + 56 − 47 = 66; 47 ÷ 66 = 0.71

The length $n$ determines what the number means. Single words make unrelated texts on one topic look similar, because they share common words. Long n-grams make a single edit costly, because one changed word breaks every n-gram that contains it, up to $n$ of them. Web pipelines therefore use about five words or tokens.

**To remember.** Report the n-gram length together with a similarity, because the same pair of documents has a lower Jaccard similarity with longer n-grams.

### Precision and recall

A matching method computes a score for a pair and flags the pair if the score reaches a threshold. Its quality is described by two shares. Precision is the share of flagged pairs that are true duplicates. Recall is the share of true duplicates that the method flags. A lower threshold raises recall and lowers precision. In deduplication, a false flag removes a unique document, whereas a missed duplicate leaves a repeat in the corpus.

Both shares require a reference: a set of pairs whose true status is known. In practice this reference is built by the authors themselves, often by having a model or annotators judge the candidates that some method proposed. Recall is then measured only within those candidates, and duplicates that no method proposed are missing from the count.

**To remember.** When a method reports precision and recall, ask on which set of candidates they were measured, because recall within proposed candidates overstates recall over the whole corpus.

## 1. Duplicates in web data

**In short.** The web repeats itself in several forms: exact copies, near-duplicates with a different header or one edited sentence, passages of boilerplate inside otherwise unique pages, and documents that are alike in meaning but not in wording. Each form requires its own method. In Olmo 3, exact matching removed two thirds of the documents, near-duplicate detection a further quarter of the rest, and 9.7 of 38.7 billion documents remained. The share of duplicates grows with the size of the crawl.

The web repeats content in forms that differ in what is copied and in how much is changed. Olmo 3 illustrates how the stages of a pipeline address these forms one after another.

### Kinds of duplicate

The DCLM project, a large controlled study of choices in data preparation, sorts the targets of a deduplication pipeline into three kinds: whole documents that are identical, documents that agree for the most part and differ only in a header or footer [Li et al. 2024a, Deduplication methods], and documents with unique content but much repeated boilerplate. A fourth kind is alike in meaning rather than in wording, such as paraphrases, translations, and pages generated from one template.

| Kind                 | Example                                                        | Unit compared                 | Usual method                            | Section |
|:---------------------|:---------------------------------------------------------------|:------------------------------|:----------------------------------------|:--------|
| Exact copy           | a page in two snapshots, a mirrored page                       | document                      | hash of the normalised text             | §2      |
| Near-duplicate       | an article with another header, footer, or one edited sentence | document                      | MinHash with locality-sensitive hashing | §3      |
| Repeated passage     | a cookie notice, a byline, a licence                           | line, paragraph, or substring | hash of lines, suffix array             | §2      |
| Duplicate in meaning | a paraphrase, a translation, a template                        | document                      | embeddings and clustering               | §5      |
| Benchmark item       | a test question copied into a forum post                       | part of a document            | n-gram overlap, embeddings, a judge     | §7      |

A hash identifies only identical strings, so it misses every near-duplicate. A method for near-duplicates compares whole documents, so it misses a short passage inside a long page. Neither method detects a paraphrase.

**To remember.** Identify which kind of duplicate dominates before choosing a method, because each method detects one kind and is blind to the others.

### Deduplication in Olmo 3

Olmo 3 applied three stages to the 38.7 billion web documents that had passed its rules, in this order (Olmo Team 2025 (Olmo 3)). The first stage removed exact copies by a hash of the text, in two passes. A pass within each of the 104 snapshots discarded 24% of the documents that had reached it [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘Exact Deduplication’], and a second pass across all snapshots a further 43% of “the surviving pool” [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘Exact Deduplication’]. Together they left 12.7 billion documents, which agrees with the second share only if it refers to the original 38.7 billion. Read in this way, about 9 billion copies lay within one snapshot and about 17 billion in different snapshots. The second stage removed near-duplicates with MinHash (§3), which left 9.8 billion documents. The third stage removed repeated passages of 500 bytes or more inside the remaining documents; it shortened the text by 14%, measured in bytes, and left 9.7 billion documents [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Deduplication’].

> **Calculation.** Where the exact duplicates of Olmo 3 lie: After the pass within each snapshot: 38.7 × (1 − 0.24) = 29.4 billion; Removed between snapshots: 29.4 − 12.7 = 16.7 billion, or 43% of the 38.7; Both together: (38.7 − 12.7) ÷ 38.7 = 67%

The order follows the cost of each stage. Exact matching needs one hash per document and a lookup, near-duplicate detection needs hundreds of hash values per document, and the search for repeated passages needs a sorted index of every position in the text. The team notes that exact matching before MinHash is redundant in principle, because a global MinHash would find the same copies, but is much cheaper to compute [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘A.2.2 Deduplication’], so that the expensive stage processes a third of the documents.

**To remember.** Run exact matching across all snapshots first, because it is cheap, removes the largest share, and reduces the input of the expensive stages.

### Reasons for deduplication

The case for deduplication rests on two observations. The first concerns memorisation. A survey summarises earlier studies: the more often an item is duplicated, the more of it a model memorises, and this effect is stronger in larger models [Albalak et al. 2024, Section 3.5 Data Deduplication]. A memorised passage can be reproduced verbatim, which wastes capacity and can expose private or copyrighted text. The second concerns the budget. A run that reads a fixed number of tokens spends each repeated copy on content that it has already seen, and the value of a repeated token is lower than that of a new one (see Lecture 2.3 §2).

The problem grows with the crawl. Fang et al. examined DCLM-baseline, a corpus already deduplicated in shards (§4), in two sizes, built from a small pool and from twenty times as many crawl files. They found that near-duplicates made up 33% of the first and 83% of the second [Fang et al. 2025, Section 4 Repeating Documents To Create Better Datasets]. A plausible reason is that a larger crawl revisits the same sites, so that it adds copies of pages already collected faster than it adds new pages.

**To remember.** Expect the share of duplicates to rise as the crawl grows, so that a larger corpus requires more deduplication and contains fewer new documents than its size suggests.

## 2. Exact matching

**In short.** Exact copies are found by reducing each document, line, or paragraph to a short hash after normalising spacing and case, and by keeping one item per hash. The unit that is hashed determines what is removed: whole documents, repeated lines, or boilerplate passages. A Bloom filter stores the set of hashes already seen in a few bits per item, at the price of rare false matches. Repeated passages inside unique documents are found with a suffix array, and removing only the passage retains the rest of the document.

Exact matching is the cheapest stage and removes the largest share, as §1 showed for Olmo 3. Its result depends on the unit of comparison, because the same hash function applied to documents, lines, or substrings removes very different things.

### Hashing documents and lines

A hash function maps a string of any length to a number of fixed length, the same string always to the same number and two different strings almost always to different numbers. Equal hashes therefore stand for equal texts. Before hashing, the text is normalised, so that copies that differ only in spacing, case, or punctuation receive the same hash. Methods of this kind, which compare hashes, never miss an exact copy, but a collision can lead them to report a match where there is none [Albalak et al. 2024, Section 3.5 Data Deduplication, ‘Exact match utility functions’]: two different documents can receive the same hash. With hashes of 64 or 128 bits, collisions are so rare that they can be neglected.

The memory needed is small. Olmo 3 attaches a hash of 128 bits [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘Exact Deduplication’], or 16 bytes, to each document, so the hashes of all 38.7 billion documents occupy about 620 GB. This fits on the disks of a single large server.

> **Calculation.** Memory for the hashes of all documents: 38.7 billion × 16 bytes = 619 GB

The unit that is hashed decides what is removed. Llama 3’s pipeline first keeps only the most recent version of the page at each address [Grattafiori et al. 2024, Section 3.1 Pre-Training Data, ‘3.1.1 Web Data Curation’], so that a page crawled in several snapshots survives once. It then removes repeated lines: within each group of 30 million documents, a line is deleted if it occurs more than six times [Grattafiori et al. 2024, Section 3.1 Pre-Training Data, ‘3.1.1 Web Data Curation’]. The authors report that this step deletes boilerplate that extraction left behind, such as menus and cookie notices, but also good text that is frequent [Grattafiori et al. 2024, Section 3.1 Pre-Training Data, ‘3.1.1 Web Data Curation’], and that their evaluations nonetheless improved.

**To remember.** Normalise the text before hashing, and choose the unit by the duplicate to be removed: the address for re-crawled pages, the document for copies, and the line for boilerplate.

Bloom filters: a set of hashes in a few bits per item

A Bloom filter answers the question “has this item been seen before?” without storing the items. It is an array of $m$ bits, all of them 0 at the start [Khan et al. 2024, 2.4. Bloom Filter], together with $k$ hash functions. To insert an item, the filter sets the $k$ bits to which its hashes point. To query an item, it reports “seen” if all $k$ bits are set. An inserted item is therefore always found, but a new item may find all its bits set by other items, so that the only possible errors are false positives [Khan et al. 2024, 2.4. Bloom Filter]. In deduplication, a false positive removes a unique document.

With the best number of hash functions, the memory needed per item for a false-positive rate $\varepsilon$ is $-\ln\varepsilon/(\ln 2)^2$ bits. A rate of 1% needs about 10 bits per item, and a rate of 0.01% about 19. A hundredfold lower error rate thus costs about ten more bits per item, which is why Bloom filters remain small even at very low error rates. The Dolma corpus removes repeated addresses, documents, and paragraphs, each of them with the Bloom filter [Soldaini et al. 2024, Section 5.4 Deduplication] of its toolkit, and reuses it for decontamination: the test examples are inserted first, and any later match is flagged [Soldaini et al. 2024, Section 4.1 The Dolma Toolkit, ‘mixing’].

> **Calculation.** Bits per item: ε = 0.01: −ln 0.01 ÷ (ln 2)² = 9.6 bits; ε = 0.0001: 19.2 bits; 38.7 billion items at ε = 0.01: 38.7 × 9.6 ÷ 8 = 46 GB

### Repeated passages

Hashing whole documents leaves boilerplate inside unique pages untouched, and hashing lines misses a repeated passage that is broken differently into lines. The method of Lee et al., as summarised in a survey, treats two examples as duplicates if they have 50 consecutive tokens in common [Albalak et al. 2024, Section 3.5 Data Deduplication, ‘Exact match utility functions’] and finds them with a suffix array. A suffix array is built by joining the texts of the corpus into one string and sorting all its suffixes [Li et al. 2024a, Deduplication methods, ‘Suffix arrays’], that is, every tail of the text from some position to the end. After sorting, any substring that occurs twice appears as the common beginning of two neighbouring suffixes, so repeats are found by comparing neighbours only. In its comparison of pipelines, DCLM keeps this setting and removes every repeated passage of 50 tokens or more [Li et al. 2024a, Deduplication methods, ‘Suffix arrays’].

Olmo 3 applies a variant to substrings of 500 bytes or more. According to the main text of its report, the method always leaves at least one copy of a repeated passage [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Deduplication’]. The appendix, in contrast, describes the removal of “all individual occurrences of repeated 500-byte sequences” [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘Suffix Array deduplication’]. The two statements contradict each other, so it remains open whether one copy of a frequent passage survives. The search also ran separately in 57 shards (56 according to the appendix), so a passage that occurs once in each of several shards is not detected.

Removing only the repeated span leaves the rest of the document, which may then read incoherently. The survey reports that RefinedWeb nevertheless found this more effective than discarding whole documents [Albalak et al. 2024, Section 3.5 Data Deduplication, ‘Challenges for data deduplication’]. The same survey also states, however, that in this experiment the resulting models performed about equally with every method [Albalak et al. 2024, Section 3.5 Data Deduplication, ‘Exact match utility functions’], so the advantage is uncertain.

**To remember.** Remove a repeated passage and keep its document, because this retains the unique content around the boilerplate, and the published comparison found it no worse than removing the document.

## 3. Near-duplicates

**In short.** Two copies of an article with different headers share most of their n-grams but not all, so their hashes differ. MinHash reduces each document to a signature of a few hundred numbers, each of which agrees between two documents with a probability equal to their Jaccard similarity. Locality-sensitive hashing groups the numbers into bands and compares only documents that agree on a whole band, which avoids comparing all pairs. The result is a soft threshold: with Olmo 3’s setting, a pair at a similarity of 0.8 is flagged with a probability of 90%, a pair at 0.5 almost never. Flagged pairs are then joined into clusters, verified, and reduced to one retained copy.

Exact hashing cannot detect a near-duplicate, because one changed character produces a different hash. The Jaccard similarity of the Background section measures near-duplication directly, but computing it requires the n-gram sets of both documents, and the number of pairs in a crawl is far too large to compare them all. Near-duplicate detection therefore needs two devices: a short summary of each document from which the similarity can be estimated, and a way of finding the pairs worth comparing without enumerating them.

### MinHash signatures

The summary rests on one observation. Choose a hash function at random and, for each document, record the smallest hash value among all its n-grams. Each n-gram of the union $A \cup B$ is equally likely to have the smallest value, and the minima of the two documents are equal exactly when this n-gram belongs to both. Hence

$$
\Pr\left[\min_{x\in A} \pi(x) = \min_{x\in B} \pi(x)\right] = \frac{|A\cap B|}{|A\cup B|} = J(A,B) ,
$$

where $\pi$ is the random hash function. A MinHash *signature* repeats this with many independent hash functions. FineWeb, a large open web corpus, uses 112: all 5-grams of a document pass through each function, and the smallest value that a function yields becomes one entry of the signature [Penedo et al. 2024, E.1 Deduplication parameters]. The share of positions at which two signatures agree estimates $J$, and the signature has the same length however long the document is.

The estimate becomes more precise with more hash functions. Each position agrees with probability $J$, like a biased coin that shows heads with that probability, so the standard deviation of the estimate is $\sqrt{J(1-J)/n_{\mathrm{h}}}$ for $n_{\mathrm{h}}$ hash functions. At $J = 0.75$ it is 0.04 with 112 functions and 0.03 with the 286 that Olmo 3 uses. Figure 1 shows the estimate for the invented example of the Background section.

> **Calculation.** Precision of a signature: At J = 0.75 with 112 hash functions: √(0.75 × 0.25 ÷ 112) = 0.041; With 286 hash functions: √(0.75 × 0.25 ÷ 286) = 0.026

**Figure 1.** A MinHash signature estimates the Jaccard similarity. The two texts are invented: a news paragraph and a copy with a site header, a sharing line, one changed phrase (“fund” for “pay for”), and the final sentence dropped. With word 3-grams, the texts have 57 and 56 n-grams, 47 shared, so $J = 0.712$ (dashed line). After all 112 hash functions, 79 positions agree, an estimate of 0.705. The band marks one standard deviation around the true value. The marks under the axis are teal where the two minima are the same n-gram and magenta where they differ. *Try:* step back to 8 hash functions, where 5 of 8 agree (0.625), or switch to the unrelated recipe, which shares no 3-gram and never agrees. *Simplified:* the hash functions are seeded variants of one function and stand in for random ones.

**To remember.** Read a MinHash estimate with its spread: more hash functions give a more precise estimate, but the cost of computing and storing them grows in proportion.

### Locality-sensitive hashing

Signatures make one comparison cheap, but comparing all pairs remains infeasible, because their number grows with the square of the number of documents. Locality-sensitive hashing (LSH) avoids the enumeration. The $n_{\mathrm{h}}$ values of a signature are divided into $n_{\mathrm{b}}$ *bands* of $n_{\mathrm{r}}$ values each, so that $n_{\mathrm{h}} = n_{\mathrm{b}} n_{\mathrm{r}}$. Each band is hashed into a bucket, and two documents become a candidate pair if they fall into the same bucket for at least one band. Documents that share no bucket are never compared.

A band matches only if all $n_{\mathrm{r}}$ of its values agree, which happens with probability $J^{n_{\mathrm{r}}}$. The pair is flagged if any of the $n_{\mathrm{b}}$ bands matches:

$$
\Pr[\text{flagged} \mid J] = 1 - \left(1 - J^{n_{\mathrm{r}}}\right)^{n_{\mathrm{b}}} .
$$

The curve has the shape of an S: near zero for small $J$, near one for large $J$, and steep in between. More rows per band move the steep part to the right, and more bands move it to the left.

Olmo 3 uses 26 bands of 11 values each, a setting intended for a similarity threshold of 0.80 [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘MinHash Fuzzy deduplication’]. Its curve (Figure 2) flags a pair at $J = 0.8$ with a probability of 90%, a pair at 0.7 with 41%, and a pair at 0.5 with about 1%. The stated target of 0.8 is thus not the point at which half of all pairs are flagged. That point lies at about 0.72. The curve does not describe the final decision, however. A flagged pair is only a candidate, and Olmo 3 verifies the candidates in a second step (see “From pairs to clusters” below).

> **Calculation.** Olmo 3’s setting at three similarities: J = 0.8: 0.8¹¹ = 0.086, and 1 − (1 − 0.086)²⁶ = 90%; J = 0.7: 0.7¹¹ = 0.0198, and 1 − (1 − 0.0198)²⁶ = 41%; J = 0.5: 0.5¹¹ = 0.00049, and 1 − (1 − 0.00049)²⁶ = 1.3%

**Figure 2.** Probability that MinHash with locality-sensitive hashing flags a pair, against the Jaccard similarity of the pair. The solid curve is Olmo 3’s setting in the first state, 26 bands of 11 rows. It rises from almost zero at a similarity of 0.5 to 90% at 0.8. The dashed curve is FineWeb’s setting, 14 bands of 8 rows, which is less steep and already flags 56.5% of the pairs at 0.7. The vertical line marks a common approximation of the threshold, for Olmo 3 the 11th root of 1/26, or 0.744. *Try:* keep the bands fixed and change the rows, then the reverse, or choose the setting of DCLM (93 × 15) or RefinedWeb (450 × 20). *Simplified:* the hash functions are taken as independent, and collisions between band hashes are ignored.

The comparison shows why a stated target says little. Both curves of Figure 2 reach one half between 0.68 and 0.72, although one setting targets 0.75 and the other 0.8. The larger setting is steeper, so fewer pairs near the threshold are decided by chance. FineWeb chose the cheaper curve deliberately, because its authors judge that the savings in computation and storage outweigh the less certain decisions near the threshold [Penedo et al. 2024, E.1 Deduplication parameters].

**To remember.** Read an LSH setting as a curve and compute where it flags half of all pairs, because the stated target can lie well above that point.

Settings of five published pipelines

The table lists the settings of five pipelines and our computation of the similarity at which half of all pairs are flagged. Each setting requires $n_{\mathrm{b}} n_{\mathrm{r}}$ hash values per document. Word 5-grams (FineWeb) and token 5-grams (Olmo 3, DCLM) are different sets, so the same $J$ corresponds to different amounts of edited text.

| Pipeline                         | n-grams       | Bands × rows | Hash values | Stated target | Half flagged at (ours) |
|:---------------------------------|:--------------|:-------------|:------------|:--------------|:-----------------------|
| FineWeb                          | word 5-grams  | 14 × 8       | 112         | at least 0.75 | 0.685                  |
| Olmo 3                           | token 5-grams | 26 × 11      | 286         | 0.8           | 0.718                  |
| DCLM experiments                 | token 5-grams | 93 × 15      | 1,395       | 0.8           | 0.721                  |
| RefinedWeb (as reported by DCLM) | token 5-grams | 450 × 20     | 9,000       | 0.8           | 0.723                  |
| The Stack v3 (code)              | 5-grams       | not stated   | 256         | 0.7           | not computable         |

DCLM, which calls the hash functions permutations, reports 1,395 of them for its own experiments, in 93 bands of 15 [Li et al. 2024a, Deduplication methods, ‘MinHash’], and 9,000, in 450 bands of 20, for those of both Lee et al. and Penedo et al. [Li et al. 2024a, Deduplication methods, ‘MinHash’]. The Stack v3 states its settings in its dataset card (HuggingFaceCode/stack-v3-train). The three settings with 11 or more rows flag half of all pairs at almost the same similarity, about 0.72. They differ in steepness, which increases with the number of rows, and in cost, which increases with the number of hash values.

### From pairs to clusters

Banding yields pairs, but a document may have many copies. Pipelines therefore join the pairs into clusters. FineWeb’s clustering is *transitive*: if C is a duplicate of both A and B, all three enter one cluster, although A and B themselves may not agree on any band [Penedo et al. 2024, Section 3.4 Deduplication]. Transitive clustering can join documents that are not alike: if A resembles B and B resembles C, A need not resemble C, and a long series of such links can merge unrelated pages into one large cluster.

Olmo 3 verifies its clusters. It treats every flagged pair as an edge of a graph, takes the connected components of this graph as clusters, and then treats them according to their size. Clusters of at least 500 documents pass through a stricter MinHash setting with 200 bands of 31 values, and in smaller ones the Jaccard similarity of every pair is checked [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘MinHash Fuzzy deduplication’]. False flags are thus removed, and two similar documents whose pair the banding missed are still recognised if a third document links them.

**To remember.** Verify large clusters with exact similarities or a stricter setting, because transitive clustering propagates every false flag to further documents.

### Choice of the retained copy

After clustering, one document per cluster is retained. FineWeb keeps one (randomly chosen) document [Penedo et al. 2024, Section 3.4 Deduplication]. Olmo 3 retains the document that was crawled last [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Deduplication’]. The choice matters more when a corpus combines many sources, because the retained copy then decides which source keeps the content. For MAI-Base-1, Microsoft ranks its datasets and retains a repeated document in one place only, the highest-ranked of the datasets that contain it [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.4.3 Deduplication].

**To remember.** State the rule by which the retained copy is chosen, because with several sources it shifts content between them and so changes the mixture that an experiment measures.

## 4. Deduplication at corpus scale

**In short.** At the scale of a crawl, comparing all pairs is impossible, and the cost of deduplication lies in the index that records which band values have been seen. For Olmo 3’s 12.7 billion documents and 26 bands, a plain index occupies about 5 TB. Two remedies are used. Bloom filters replace the index at a few bits per entry, at the price of rare false matches. Sharding divides the corpus into parts that are deduplicated independently, which bounds the memory but leaves up to one copy of each document per shard. Some large runs deduplicate across the whole corpus instead.

The methods of §2 and §3 decide whether two documents match. At the scale of a crawl, the question is whether the matching can be carried out at all: how many comparisons it needs, how much memory the index of band values occupies, and what is lost when the job is divided to fit the machines.

### Comparisons and index size

After exact matching, Olmo 3 had 12.7 billion documents. Comparing every pair would require about $8 \times 10^{19}$ comparisons, which at a billion comparisons a second would occupy one processor core for some 2,600 years. Locality-sensitive hashing replaces these comparisons by an index: for each band, a table that maps the hash of the band to the documents that produced it. Each document contributes one entry per band. If an entry holds 8 bytes for the band hash and 8 bytes for the number of the document, the index of 12.7 billion documents and 26 bands occupies about 5.3 TB.

> **Calculation.** Comparing every pair: 12.7 billion × 12.7 billion ÷ 2 = 8.1 × 10¹⁹ pairs; At 1 billion comparisons a second: 8.1 × 10¹⁰ seconds = about 2,600 years of one core

> **Calculation.** Index of Olmo 3’s band hashes: One entry: 8 bytes for the hash of the band and 8 bytes for the number of the document; 12.7 billion documents × 26 bands × 16 bytes = 5.3 TB; In one of 32 shards: 5.3 TB ÷ 32 = about 170 GB

The size of the index, and not the computation of the signatures, is the obstacle. Computing a signature needs only the document itself, so the work can be divided among any number of machines. Finding matches, however, requires that all entries with the same band hash meet in one place, either in the memory of one machine or after a reorganisation of the data across the cluster, in which every machine sends each entry to the machine responsible for its hash value.

The estimate is a lower bound. Real indices store additional fields and use data structures with overhead.

**To remember.** Estimate the index of a deduplication job as documents × bands × bytes per entry, and compare the result with the memory of one machine before choosing between a global job and shards.

Bloom filters in place of the index, and how to read a reported speed-up

LSHBloom keeps the banding and replaces each band’s index by a Bloom filter (§2) that records which band hashes have been seen: there is one filter for each of the $n_{\mathrm{b}}$ bands, and a match in any of them marks the document as a duplicate [Khan et al. 2024, 4.1. Insertion]. Each filter has a false-positive rate $\varepsilon$, so the probability that at least one of the $n_{\mathrm{b}}$ filters reports a band that it never saw is $1-(1-\varepsilon)^{n_{\mathrm{b}}} \approx n_{\mathrm{b}}\varepsilon$. A false positive removes a unique document.

The paper’s example uses 128 hash functions, which MinHashLSH divides into nine bands [Khan et al. 2024, 4.5. Advantages], and states that for 10 billion documents at a combined error rate of $10^{-10}$ the filters need 590 GB, whereas the index of MinHashLSH needs 46 TB [Khan et al. 2024, 4.5. Advantages]. The 590 GB can be reproduced from the formula of §2. Against a plain table of 16 bytes per entry, however, the filters are only about 2.4 times smaller, not 80 times; the 46 TB is the size of one particular implementation.

> **Calculation.** Nine Bloom filters for 10 billion documents: Rate for each filter: 10⁻¹⁰ ÷ 9 = 1.1 × 10⁻¹¹, which needs 52.5 bits per document; 9 × 52.5 bits × 10 billion ÷ 8 = 590 GB; Plain table of 16 bytes per entry: 9 × 16 × 10 billion = 1.4 TB, or 2.4 times as much

The measured speed-up needs the same care. On a corpus of 39 million scientific papers, on one machine, LSHBloom finished in three hours and MinHashLSH in more than 37 [Khan et al. 2024, 5.4. Deduplication Resource Usage at Scale, ‘5.4.1. Scaling of Resource Usage’], with F1 scores that differ by at most 1% [Khan et al. 2024, 6. Conclusions] on a benchmark of duplicates that the authors constructed. The F1 score is the harmonic mean of precision and recall. Yet one optimised hashing routine alone made the whole job 11 times faster [Khan et al. 2024, 4.4. Optimizations, ‘4.4.1. Hashing’] than with LSHBloom’s own first version, which would have been hardly faster than MinHashLSH. The authors attribute the speed-up to the Bloom filters, but their comparison does not separate the method from its implementation: MinHashLSH ran in a widely used package, datasketch [Khan et al. 2024, 5.1. Experimental Methodology, ‘5.1.2. Baselines’], for which no similar optimisation is reported. How much of the twelvefold speed-up is due to the Bloom filters therefore remains open.

### Sharding

The other remedy divides the corpus into *shards*, parts that are deduplicated independently. Memory then scales with the shard, and the shards run in parallel. The cost is that a document with copies in several shards survives once in each of them. DCLM describes the trade-off: with more shards, each document is compared with fewer others, and many documents with only a few copies survive, so that more tokens remain [Li et al. 2024a, Deduplication experiments, ‘L.2.2 Deduplication ablations: pipeline at 7B-1x / 7B-2x sc…’].

The number of survivors follows from simple counting. If the $c$ copies of a document are placed at random in $s$ shards, the expected number of shards that hold at least one copy is $s\,(1-(1-1/s)^{c})$, and each such shard retains one copy.

Olmo 3 divided its 12.7 billion documents into 32 shards and applied MinHash to each of them separately [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Deduplication’]. The report states that the shards were of about equal size, but not how the documents were assigned to them. If the assignment was random, and if every copy inside a shard was recognised, a document with 10 near-copies kept on average about 9 of them, a document with 100 about 31, and a document with 10,000 kept 32 (Figure 3). The report gives no reason for the number of shards. A possible reason, which is our own inference, is memory: by the estimate above, the index of one shard occupies about 170 GB and fits into the memory of one large server.

> **Calculation.** Copies that survive in 32 shards: Expected number of shards that hold at least one of c copies: 32 × (1 − (31/32)ᶜ); c = 10: 8.7; c = 100: 30.7; c = 10,000: 32.0

**Figure 3.** Copies of one document that survive sharded deduplication, against the number of copies in the corpus, when the copies fall at random into the shards. In the first state (32 shards, as in Olmo 3’s MinHash stage), a document with 10 copies keeps about 8.7, one with 100 copies about 30.7, and one with 10,000 copies 32. The upper dashed line is the corpus without deduplication, and the lower one is global deduplication, which keeps one copy. *Try:* change the number of shards. With one shard, sharded and global deduplication coincide. *Simplified:* copies are assumed to fall into shards independently, and every copy inside a shard is assumed to be recognised. If copies from one snapshot or one site are placed together, fewer survive. If the matching misses some near-duplicates (§3), more survive.

The published pipelines take different positions on this trade-off. FineWeb deduplicates each of its 96 snapshots separately. Llama 3 applies MinHash to all its data at once [Grattafiori et al. 2024, Section 3.1 Pre-Training Data, ‘3.1.1 Web Data Curation’], and Beam removes exact copies and near-duplicates in one common process, both within each source and between the sources of the mixture [Team et al. 2026c, Section 2.2 Data, ‘2.2.4 Deduplication and Decontamination’]. §6 examines which of the two positions yields the better corpus.

**To remember.** Shards leave small clusters almost intact and reduce large ones to one copy per shard. Choose the number of shards with this residue in view, not only by the memory of a machine.

### Verifying the result

A deduplication job is distributed over many machines, and a fault in this distribution can leave duplicates without any error message. The code corpus The Stack v3 had to be reissued: version 3.1 removed exact copies that a fault in the partitioning had let through, which reduced the corpus from 4.9 to 3.6 trillion tokens [HuggingFaceCode/stack-v3-train, t4], or by about a quarter.

> **Calculation.** Files that a fault had left in: (4.9 − 3.6) ÷ 4.9 = 27% of the tokens

Such faults are detected by checks that are independent of the job. An exact pass over the finished corpus costs little (§2) and reveals any exact copies that remain.

**To remember.** Repeat the exact pass on the finished corpus, because it is cheap and reveals faults in the division of the data that the job itself cannot report.

## 5. Semantic deduplication

**In short.** Some duplicates share their meaning but few of their n-grams: pages generated from one template, paraphrases, and translations. Semantic deduplication represents each document by an embedding, a vector computed by a neural network, and treats documents whose vectors point in nearly the same direction as duplicates. To keep the cost manageable, documents are first clustered and compared only within a cluster. Published experiments report savings of training compute, but the result may depend on the embedding model, and one ablation with small models found a slight loss instead of a gain.

The methods of §2 to §4 compare strings, so they cannot detect a document that repeats another in different words. Templates and paraphrases matter because they can be numerous: a product page generated for thousands of articles contributes the same content thousands of times, although no two pages are near-duplicates as strings.

### Comparing embeddings

An embedding is a vector that a neural network computes from a text, trained so that texts of similar meaning receive vectors pointing in similar directions. Two embeddings are compared by their cosine similarity, the cosine of the angle between them, which is 1 for vectors of the same direction. SemDeDup, the method most often cited, targets pairs of items that resemble each other in meaning without being exact copies [Abbas et al. 2023, Abstract]. For text, its authors use a published OPT model with 125 million parameters and take as the embedding its last-layer vector at the final token of the document [Abbas et al. 2023, Section 5.1 Methods].

Comparing all pairs of embeddings is as infeasible as comparing all pairs of signatures. SemDeDup therefore first groups the embeddings into clusters with k-means, a method that assigns each vector to the nearest of a fixed number of centres. Inside a cluster, the cosine similarity of every pair is calculated, and pairs above a chosen threshold count as semantic duplicates [Abbas et al. 2023, Section 3 SemDeDup, ‘Defining and identifying semantic duplicates’]. Duplicates that fall into different clusters are never compared, so recall is traded for cost, as in sharding (Abbas et al. 2023).

**To remember.** Expect semantic deduplication to depend on the embedding model and on the cosine threshold, two settings that string methods do not have.

### Evidence for and against

The positive results come from models of moderate size. On the text corpus C4 with language models of 125 million parameters, a near-duplicate baseline retains 96.1% of the data, and SemDeDup performs equally well with 80% [Abbas et al. 2023, Figure 7]. D4, a method that applies SemDeDup and then selects diverse documents, reports for models of 6.7 billion parameters, on data already deduplicated with MinHash, that selection can make training 20% more efficient [Tirumala et al. 2023, Abstract]. The 20% refers to the number of updates needed to reach the baseline’s final perplexity. After the GPU-hours spent on computing the embeddings are subtracted, the gain is about 16%.

> **Calculation.** Net gain of D4: 3,412 ÷ 4,300 GPU-hours = 0.79; 20% × 0.79 = 16%

The negative result comes from DCLM, which applied SemDeDup with a different embedding model to its pool and discarded a quarter of the documents: the trained model only became worse, and the authors suspect that the outcome depends strongly on the embedding model [Li et al. 2024a, Other quality filtering baselines, ‘Semantic deduplication’]. The loss was small, however. The models had about 1.4 billion parameters, and Core fell only from 27.5 to 27.1 [Li et al. 2024a, Table 4], less than two runs of one recipe can differ by chance (see Lecture 2.1, Background). For text, the hypothesis about the embedding model remains untested. For images, the authors of SemDeDup exchanged the embedding model for one trained on other data and found no impact on the performance [Abbas et al. 2023, Table 2].

The method is nonetheless used in large runs, although the example given here comes without a published ablation. For MAI-Base-1, Microsoft uses an embedding model to find documents similar in meaning, and retains only a limited number from each cluster [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.4.3 Deduplication].

**To remember.** Evaluate semantic deduplication on your own data and models before relying on it, because the published results range from a saving of compute to a slight loss, all with models of at most 7 billion parameters.

Duplicate images: perceptual hashes and their failure on documents

Corpora of images and text need the same three kinds of matching. A hash of the file finds exact copies, but an image saved again at another size has different bytes. A *perceptual hash* plays the part of MinHash: the image is reduced to a small grid and then to a short string of bits, so that similar images receive equal or nearly equal strings. An embedding finds images that show the same content.

The open model Apertus 1.5 shows both the use and the limit of perceptual hashes. Most of its sources use hashes of 64 bits, calculated on images reduced to $32\times 32$ pixels, and treat images with equal hashes as copies [Apertus et al. 2026, Section 2.2 Multimodal Training Data, ‘Deduplication’]. For documents and screenshots the method failed, because two different pages with the same layout can receive equal hashes [Apertus et al. 2026, Section 2.2 Multimodal Training Data, ‘Deduplication’], and the team reports that it deleted valid examples for text recognition (OCR), so that it was switched off for later datasets on OCR and the understanding of documents [Apertus et al. 2026, Section 2.2 Multimodal Training Data, ‘Deduplication’]. The failure is the image counterpart of the failure of n-gram sets on templates: a summary that ignores what distinguishes two items declares them equal. Kwai Keye-VL-2.0 combines a hash with embeddings: the hash detects exact and near-duplicates, and the similarity of CLIP embeddings detects duplicates in meaning across images and text [Kwai Keye Team 2026, Section 3.5 Data Cleaning and Production Pipeline], and DeepSeek-V4.1-Flash deduplicates images based on image semantics [DeepSeek-AI et al. 2026b, Section 4.1 Data Construction, ‘Multimodal Data Curation’]. None of the three reports gives the effect on a model.

## 6. Extent of deduplication

**In short.** Removing every duplicate can degrade a corpus. When FineWeb deduplicated across all 96 snapshots, the oldest snapshots lost up to 90% of their data, and in the one examined, what remained was worse than what had been removed. Documents with some copies tend to be better than documents without any, so the number of copies is a signal of quality. Some recent pipelines nonetheless deduplicate as widely as possible and then repeat documents of high quality deliberately, selected by a quality classifier or by the recorded size of each cluster. No published study has compared this practice directly with deduplication per snapshot.

Whether all the duplicates found should be removed is a separate question, and the evidence on it is mixed.

### Global and per-snapshot deduplication

The most informative experiment is FineWeb’s, with models of 1.71 billion parameters. Its team first deduplicated globally, each snapshot against all others, beginning with the most recent. The oldest snapshots lost up to 90% of their filtered data in this way [Penedo et al. 2024, Section 3.4 Deduplication], and the whole corpus shrank to 4 trillion tokens of data [Penedo et al. 2024, Section 3.4 Deduplication]. Yet models trained on a sample of it were hardly better than a model trained without deduplication, and far behind RefinedWeb on the average of the benchmarks [Penedo et al. 2024, Section 3.4 Deduplication].

To understand the failure, the team trained two models on one old snapshot from 2013: one on the 31 billion tokens that global deduplication had kept, and one on the data it had removed, after these had been deduplicated within the snapshot. The data kept, given as 10% of the snapshot, were worse than the 90% that had been removed [Penedo et al. 2024, Section 3.4 Deduplication]. Inspection by eye agreed: the data kept contained more advertisements, disconnected keywords, and badly formatted text [Penedo et al. 2024, Section 3.4 Deduplication]. We explain this by selection, which the authors did not test: a page that survives in an old snapshot is one that no later snapshot contains again, and pages that disappear from the web, or never attract a copy, include a disproportionate share of spam. Deduplicating each snapshot separately instead left 20 trillion tokens, and a model trained on a random sample from all snapshots performed as well as one trained on RefinedWeb [Penedo et al. 2024, Section 3.4 Deduplication]. Lighter global methods on top of it, such as keeping one page per address, were consistently worse [Penedo et al. 2024, E.3 Alternative global deduplication].

The authors’ hypothesis is that deduplication helps mainly because it removes very large clusters, with hundreds of thousands of copies [Penedo et al. 2024, Section 3.4 Deduplication], whereas removing clusters with fewer than about 100 members can harm performance. Per-snapshot deduplication has exactly this effect, since a page present in all 96 snapshots keeps up to 96 copies, while a template repeated a million times within one snapshot is reduced to one copy there.

**To remember.** Evaluate what deduplication leaves, not only how much it removes, because the documents without copies are not a random sample of the corpus.

### Duplicate count as a quality signal

Fang et al. examined the same question on a corpus that had already passed a strict quality filter, DCLM-baseline, with models of 7 billion parameters that each read 138 billion tokens [Fang et al. 2025, Table 2]. They compared several ways of drawing a training set of that size. The score *Core* averages 22 benchmarks on a scale on which guessing gives zero (see Lecture 2.1, Background), and MMLU is a benchmark of multiple-choice questions on 57 subjects.

| Way of drawing the training set                             | Core | MMLU |
|:------------------------------------------------------------|:-----|:-----|
| Only documents with at least seven copies, one copy of each | 45.8 | 40.0 |
| Random sample of documents                                  | 44.4 | 42.2 |
| Global deduplication, then random sample                    | 41.7 | 28.5 |
| Whole groups of copies kept or removed together             | 34.1 | 25.1 |

A random sample prefers documents with many copies, simply because they occur more often, whereas global deduplication first gives every document the same chance. The authors conclude from the second and third rows that many copies of a document in DCLM-baseline probably indicate higher quality [Fang et al. 2025, Section 4 Repeating Documents To Create Better Datasets]. The first row supports this, although it retains less than 4% of the documents. The last row, which preserves the duplicates of the original corpus, shows the opposite limit: it gives the lowest scores, which suggests that a large number of remaining duplicates harms the model [Fang et al. 2025, Section 4 Repeating Documents To Create Better Datasets]. The number of copies is therefore useful for choosing which documents to keep, but not as a reason to keep all copies.

**To remember.** Record the size of each cluster before deleting its copies, because the count is a signal of quality that cannot be recovered afterwards.

### Deduplication followed by deliberate repetition

Some recent pipelines resolve the conflict by separating two decisions. They first remove duplicates as widely as their machines allow, and then decide separately how often each document is read in training.

Olmo 3 states this design explicitly. Its aggressive deduplication inevitably gives up the number of copies as a signal of quality, but it yields a clean base in which good documents can later be repeated selectively [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Deduplication’]. The repetition depends on the quality tier that a classifier assigns to a document (see Lecture 2.1), not on its number of copies, and documents of the highest tiers are read up to seven times [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Quality-aware upsampling’] (see Lecture 2.3 §2).

FineWeb2, the multilingual successor of FineWeb, combines both signals. It deduplicates globally within each language but stores with each retained document how large its cluster had been [Penedo et al. 2025, Section 4.5 Rehydration], so that selected documents can be repeated later, a step that the authors call rehydration. The relation between copies and quality is not monotonic: judged by how often the filters rejected them, documents without copies and documents with the most copies were both generally of lower quality [Penedo et al. 2025, Section 4.5 Rehydration]. Clusters of medium size are therefore repeated most, and the authors report that rehydration usually improves performance considerably and has few disadvantages [Penedo et al. 2025, Section 4.5 Rehydration].

There is also a report in favour of thorough deduplication itself. For MAI-Base-1, a much larger model than those of FineWeb’s experiment, Microsoft states that in many experiments rigorous deduplication improved both the pretraining metrics and later reasoning benchmarks [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.4.3 Deduplication], but it gives no figures and no comparison with deduplication per snapshot.

**To remember.** Separate the removal of duplicates from the decision on repetition: deduplicate widely, keep the cluster sizes, and allocate repeats by quality in the token budget.

Why small experiments do not see the harm of duplicates

The effects of deduplication are difficult to measure with the small experiments that choose most filters. FineWeb’s authors note that a smaller sample does not always show the effect, for example the 28 billion tokens of their own filtering experiments [Penedo et al. 2024, E.2 Measuring the effect of deduplication]. The reason is a matter of counting. A random sample of $n_{\mathrm{s}}$ tokens from a corpus of $n_{\mathrm{c}}$ tokens contains each copy of a document with probability $n_{\mathrm{s}}/n_{\mathrm{c}}$. A sample of 28 billion tokens from a corpus of 20 trillion therefore contains on average 0.14 copies of a document that has 100 copies in the corpus, so the document rarely appears more than once and seems unique. A document with 100,000 copies appears about 140 times. Small experiments thus see the repetition that large clusters cause, but hardly any repetition from small clusters. They do see another effect of removing small clusters, because it does not depend on the size of the sample: once a single copy of each document is kept, a document that had 100 copies is no more frequent than one that never had any. A small experiment therefore measures only part of what deduplication changes in a long run.

> **Calculation.** Copies of one document in a sample: 28 billion ÷ 20 trillion tokens = 0.0014; 100 copies × 0.0014 = 0.14 copies expected in the sample; 100,000 copies × 0.0014 = 140 copies expected

## 7. Decontamination

**In short.** If benchmark questions are in the training data, a model can answer them from memory, and its score no longer measures how it handles new questions. Decontamination removes training documents that contain benchmark items, with the matching methods of §2 and §3. Most published rules search for shared runs of 10 to 20 tokens. Such rules miss questions that have been rephrased, translated, or rewritten as a different exercise with the same solution, and an audit of Olmo 3’s data found that they removed no more than 6.5% of such duplicates each. Embedding search finds them but flags many distinct problems as well. In one audit, the only policy with both high precision and high recall let embedding search propose candidates and a language model decide.

Deduplication compares the corpus with itself. Decontamination compares it with a second, much smaller collection, the items of the benchmarks on which the model will be evaluated. The methods are the same, but the errors weigh differently: a missed benchmark item inflates a published score, whereas a false flag removes training data that resemble a benchmark and are therefore often valuable.

### n-gram overlap and containment

A benchmark item is short, and a page that contains it is usually long. The Jaccard similarity of §3 is therefore the wrong measure, since the item’s n-grams form a small part of the union. Decontamination uses *containment* instead: the share of the item’s distinct n-grams that occur in the training document. An item of 50 n-grams inside a page of 2,000 has a Jaccard similarity of 0.025 but a containment of 1. Beam’s team chose overlapping 13-grams of tokens and a threshold of 30%: a training document is removed if it contains at least this share of the distinct 13-grams in any one of the indexed evaluation or validation items [Team et al. 2026c, Section 2.2 Data, ‘2.2.4 Deduplication and Decontamination’], after ablations that are not published.

> **Calculation.** A short question in a long page: Jaccard similarity: 50 ÷ 2,000 = 0.025; Containment: 50 ÷ 50 = 1; 30% of 50 n-grams = 15

Other rules differ in the unit, the length, and the threshold. MAI-Base-1 combines the removal of all data from huggingface.co and its mirror domains, where many benchmarks are hosted, with a fuzzy matching of 20-grams at a similarity threshold of 80%, applied to all training sources [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.3.1 Public Evaluation Decontamination]. A survey of recent model releases finds that all named methods compare wording, and that the length of their n-grams varies between 10 and 20 without an agreed value [Spiesberger et al. 2026, Table 15].

Olmo 3 concentrated its decontamination on midtraining, the late stage of training on selected data, because studies suggest that models memorise most strongly towards the end of training [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘3.5.3 Decontamination’]. Its tool takes n-grams at fixed intervals [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Method and tooling’] from each training document, expands every hit to both sides, and removes the document if the matched region is long enough.

**To remember.** Measure the share of the benchmark item that is found in a document, not the similarity of the whole document, because a short item inside a long page has a negligible Jaccard similarity.

### Rephrased and semantic duplicates

An n-gram rule detects only items that were copied with their wording. Yang et al. tested what it misses. They had GPT-4 rephrase benchmark items and used n-gram overlap to ensure that the rephrased items could not be detected [Yang et al. 2023, Section 3.1 Rephrasing Techniques], then trained models of 7 and 13 billion parameters on the rephrased items. Because an item was accepted only once n-gram overlap no longer flagged it, a check with 10-grams found none of them by construction. The experiment shows that such items can be made, not how often they occur. The models trained on them nevertheless reached far higher scores (§8) (Yang et al. 2023).

Accidental contamination takes the same forms. Spiesberger et al. call training items “equivalent in content to a test item, but distant in string space” [Spiesberger et al. 2026, Abstract] *semantic duplicates*. They used embeddings to search all post-training data of Olmo 3 and a random 1% of its pretraining mix, Dolma 3 and Dolmino [Spiesberger et al. 2026, Section 3.1 Finding semantic duplicates in the wild], let a language model judge the closest matches of each benchmark item, and found semantic duplicates of 76% of the test items of CodeForces and of all those of MBPP [Spiesberger et al. 2026, Abstract]. Both are benchmarks of programming problems. The most frequent form of duplicate for CodeForces, at 63%, was an identical algorithm, different problem statement [Spiesberger et al. 2026, Table 16]: a problem that teaches the same solution under a different story shares almost no 13-gram with the test item.

The standard rules, applied to the pairs found, removed few of them: each method by itself removes at most 6.5% [Spiesberger et al. 2026, Section 4.1 Decontamination methods fail], including the rule of Olmo 3 itself, and all rules combined removed 11% of the CodeForces pairs and under 1% of the MBPP pairs. Because the authors’ own search covered only 1% of the pretraining data, and their judge misses some duplicates, these prevalences are lower bounds.

**To remember.** Treat a clean result of an n-gram check as evidence against verbatim copies only, because rephrased items and problems with the same solution pass such checks almost entirely.

### Embedding search with a judge

Embeddings find rephrased items, but their similarity alone is a poor decision rule. Mathematical problems built from one template with other numbers have similar embeddings although they are different problems. Xin audited decontamination on sixteen corpora of mathematical problems for reinforcement learning [Xin 2026a, Abstract] and compared several *policies*, that is, complete rules for which training items to remove. Two reviewers had independently judged a sample of pairs, each of a training item and a benchmark item, and these judgements served as the reference. When every item with a cosine similarity of at least 0.80 was removed, 88% of the sampled removals were distinct problems [Xin 2026a, Abstract]. A higher threshold improved the precision only at the cost of recall.

The policy that performed best divides the work. Embeddings and shared n-grams propose candidate pairs, and a language model judges whether the two items are the same problem. On corpora that had not been used to choose any setting, this policy reached a precision and a recall of 0.98 [Xin 2026a, Section 5.3 The existing adjudicated policy generalizes to held-out corpora]. Recall was measured among the proposed candidates only, so items that no method proposed are not counted, as the Background section warned. Whether the result carries over to long pretraining documents has not been tested.

How the audit compared the policies, and how far the values can be trusted

To choose a threshold and to measure its quality on the same data would give too favourable a result. The audit therefore divided its 594 judged pairs into two parts. The *calibration part*, 448 pairs, was intended for the choice of a threshold. The *held-out part*, 146 pairs from three other corpora and other benchmark questions, was used only for the final measurement. The table gives the values of the held-out part.

| Policy: an item is removed if …                                                                                 | Precision | Recall among candidates |
|:----------------------------------------------------------------------------------------------------------------|:----------|:------------------------|
| it equals a benchmark item after normalisation                                                                  | 1.00      | 0.07                    |
| the lexical rule applies, or the cosine similarity is at least 0.80                                             | 0.16      | 0.99                    |
| the lexical rule applies, or the cosine similarity is at least 0.95                                             | 0.82      | 0.63                    |
| it equals a benchmark item, or a language model judges that the two are the same or that one contains the other | 0.98      | 0.98                    |

The *lexical rule* applies if two items share at least half of their 13-grams or have an estimated Jaccard similarity of at least 0.7. Every policy with a similarity threshold includes it. In the last policy, a fixed rule decides on pairs that the language model did not judge.

No threshold reached both high precision and high recall: between 0.80 and 0.95, recall fell from 0.99 to 0.63 while precision rose from 0.16 to 0.82 [Xin 2026a, Section 5.2 Aggressive semantic cleaning is less reliable, not more]. A still higher threshold of 0.98 lowered both, to a recall of 0.30 and a precision of 0.70 [Xin 2026a, Table 1], the values of the lexical rule alone. Exact matching made no errors among the judged pairs, but found only 7 to 9% of the confirmed cases [Xin 2026a, Section 5.3 The existing adjudicated policy generalizes to held-out corpora] in the two parts.

The values also depend strongly on the data. On the calibration part, the policy with a threshold of 0.95 had a precision of only 0.21 [Xin 2026a, Table 1]. About four fifths of its false flags there were due to the lexical rule, so this value does not describe the similarity threshold alone. The policy with a language model was more stable, with a precision of 0.95 on the calibration part, or 0.81 if every uncertain judgement is counted as an error (Xin 2026a).

**To remember.** Let embedding similarity propose candidates and a judge decide, because in the audit described here no threshold on similarity alone reached both high precision and high recall.

## 8. Effect of contamination on scores

**In short.** That benchmark text occurs in the training data does not by itself show that a score is inflated. In Llama 3, three benchmarks with more than half of their items flagged showed estimated gains from about 1 to about 40 points. Retraining without the matched text is a more direct test: in DCLM neither of two scores fell, and in Olmo 3 some scores fell and others did not. Rephrased contamination raises scores on the benchmark’s own unseen items but mostly not on related benchmarks, a pattern called shallow generalisation. A control benchmark of the same domain can reveal it.

Decontamination is costly and imperfect, so it matters how much contamination actually changes a score. The overlap found by a matching rule measures presence, not effect: an n-gram may come from a common phrase or from the question without its answer, and a model may answer a question equally well without having seen it.

### Overlap and inflation

Llama 3’s report illustrates the distance between the two. An item counts as contaminated if the share of its tokens that belong to an 8-gram also found in the pretraining corpus reaches a ratio $\mathcal{T}_{D}$ [Grattafiori et al. 2024, Section 5.1 Pre-trained Language Model, ‘5.1.4 Contamination Analysis’], and the estimated gain is the difference between the score on all items and on the clean ones. The ratio was chosen for each benchmark so that the estimated gain became as large as possible, so the gains are high estimates. For HellaSwag, a benchmark of sentence completion, 85% of items are flagged and the estimated gain is 14.3 to 14.8 points [Grattafiori et al. 2024, Table 14]. For Natural Questions, a benchmark of questions from search queries, an estimated 52% are contaminated, but this appears to have almost no effect on the score [Grattafiori et al. 2024, Section 5.1 Pre-trained Language Model, ‘5.1.4 Contamination Analysis’]. For BIG-Bench Hard, 95% are flagged, with estimated gains of 26 to 41 points [Grattafiori et al. 2024, Table 14] across the three model sizes. The comparison of clean and flagged items is itself confounded, because items that overlap with web text may differ in difficulty from items that do not.

Retraining without the matched text avoids this confound. DCLM flagged pages that contained a benchmark question together with one of its answer options, and deleted the matching questions and options from these pages [Li et al. 2024a, Decontamination]. After retraining, the scores went from 51.8 to 52.7 on MMLU and from 77.9 to 78.4 on HellaSwag [Li et al. 2024a, Table 7], so the authors consider it unlikely that the corpus owes its gains on these two benchmarks to contamination.

Olmo 3 compared its final midtraining data with a version that had not been decontaminated and concluded that contamination raises a score in some cases but not in all [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Extent and impact of decontamination are variable’]. For DROP, a benchmark of questions about a passage, the difference was substantial [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Extent and impact of decontamination are variable’]. Yet the removal of all splits of DROP cost more than 60,000 training examples, some of them from Flan [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Extent and impact of decontamination are variable’], so a lower score may reflect lost memorisation or lost training data of the same kind. For GSM8K, a benchmark of school mathematics, the tool found that the benchmark had leaked completely, but training on the contaminated data brought no gain [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Extent and impact of decontamination are variable’]. The score was in fact higher with the decontaminated data.

**To remember.** Estimate the effect of contamination by retraining without the matched data, because the rate of overlap does not predict the inflation of a score.

### Shallow generalisation

Rephrased contamination can raise a score strongly. In Yang et al.’s experiment of §7, Llama 2 with 13 billion parameters, trained with 16 epochs [Yang et al. 2023, Section 5.1 Rephrased Samples Contaminate Benchmarks, ‘5.1.1 MMLU Knowledge Benchmark’] on rephrased MMLU items, rose from 54.8 to 85.9 [Yang et al. 2023, Table 2]. The setting is extreme: sixteen passes over the rephrased test set itself, and the original model was evaluated with five examples in the prompt, the retrained one with none [Yang et al. 2023, Section 5.1 Rephrased Samples Contaminate Benchmarks, ‘5.1.1 MMLU Knowledge Benchmark’]. The experiment therefore gives no estimate for accidental contamination.

Spiesberger et al. measured a more realistic dose. From their search of §7 they estimated that about 4 of every 10,000 training examples duplicate a given MBPP test item in meaning [Spiesberger et al. 2026, Section 4.5 Ecologically Valid Finetuning]. They carried this rate over to MuSR, a reasoning benchmark that has no natural duplicates in the corpus, and replaced 500 of 10,000 fine-tuning examples by semantic duplicates of half of its items, four for each. After ten epochs, Olmo-3-7B exceeded the clean model by 16.9 points on the seen items [Spiesberger et al. 2026, Section 4.5 Ecologically Valid Finetuning] and by 11.4 points on the unseen half of MuSR. The gains extend to unseen items of the same benchmark but for the most part not to conceptually related benchmarks [Spiesberger et al. 2026, Abstract], a pattern that the authors call shallow generalisation. They state three reservations. The model answered the control benchmark for MuSR hardly better than by guessing, so an unchanged score there is weak evidence. Part of the gain on unseen items arose because the score of the clean model declined during fine-tuning. In a separate experiment, semantic duplicates of MBPP also raised the related benchmark HumanEval, from 55.3% to 67.0% [Spiesberger et al. 2026, Section 4.4 Finetuning on Semantic Duplicates]. Their recommendation is to publish, beside every target benchmark, the score on a second benchmark of the same field as a control [Spiesberger et al. 2026, Section 5.1 Recommendations].

**To remember.** For each target, evaluate a control benchmark of the same domain as well, because a gain that appears on one benchmark and not on a related one is a reason to suspect contamination. Choose a control on which the model scores well above chance.

## 9. Membership inference

**In short.** When the training data are not published, the model itself can be asked whether it has seen a text. A model assigns each token of a text a probability, and texts from its training data tend to contain fewer very improbable tokens. The score Min-K% Prob averages the log-probabilities of the least likely tokens, and on a standard benchmark it ranks a seen text above an unseen one in about 72% of pairs. Common words make unseen texts look familiar, and weighting tokens by their rarity corrects part of this. Because seen texts are rare among all texts that might be tested, most texts that such a score flags were not in the training data, so the scores can select texts for closer examination but cannot prove that a particular text was used.

Sections 2 to 8 assumed that the corpus is available. For most frontier models it is not, and the question of whether a text was part of the training data, raised in disputes over copyright, in audits of privacy, and in checks of benchmark contamination, must then be answered from the model. Membership inference addresses this question. In the formulation of Shi et al., the task is to decide whether a model was trained on a given text, when its pretraining data are unknown and it can only be queried as a black box [Shi et al. 2023, Abstract]. Black-box access here means that the weights are not available, whereas the probability that the model assigns to each token of the text can be queried. Lecture 9.7 §5 describes disputes over copyright that have reached the courts.

### Scores from token probabilities

A language model assigns each token of a text a probability given the tokens before it. A text that the model has seen in training tends to receive higher probabilities, because training raised them. The simplest score is the average log-probability of all tokens, which is the negative of the training loss on the text. Its weakness is that a text of common words receives high probabilities whether or not it was seen.

Min-K% Prob, proposed by Shi et al., rests on the hypothesis that a text the model has not seen is more likely to contain a few words to which the model gives a very low probability [Shi et al. 2023, Section 3 Min-k% Prob : A Simple Reference-free Pretraining Data Detection Method]. It averages the log-probabilities of only a fixed share of the tokens, those with the lowest probability, which are the rare and surprising tokens on which seen and unseen texts differ most. The authors found that $k=20$ works best [Shi et al. 2023, Section 4.3 Implementation and Results, ‘Implementation details’], that is, a share of 20%, among the few values that they tested.

Common words still distort the score. Zhang et al. observe that models tend to give frequent tokens higher probabilities [Zhang et al. 2024a, Section 1 Introduction] and propose DC-PDD, which weights each token by its rarity in a public reference corpus, so that a high probability for a rare word counts more than one for a common word. Figure 4 shows a case in which the two scores disagree.

**Figure 4.** Min-K% Prob and the frequency-calibrated score DC-PDD on two invented texts of ten tokens. One text was not seen in training and consists of common words (“The boys had a great time at the park today”). The other was seen and consists of rarer words (“The erudite scholar pondered the conundrum of the ancient codex”). In the first state (20% of the tokens, that is, the two least likely tokens of each text, in magenta), Min-K% Prob is −2.36 for the unseen text and −2.74 for the seen one, so it ranks the unseen text as more likely seen. *Try:* switch to the frequency-calibrated score, which weights each token by its rarity and averages over the first occurrence of each distinct token. It gives 1.19 and 1.66, the correct order. Raising the share of tokens to 100% turns Min-K% into the average log-probability, and the order flips (−1.65 against −1.62). *Simplified:* the probabilities and frequencies are invented. The figure shows how the scores are computed, not how well they detect.

**To remember.** Expect the signal of membership in the rare tokens of a text, and correct for the frequency of words, because common words make any text look familiar to a model.

### Reliability of the scores

Membership scores are evaluated on benchmarks with known members and non-members, by the AUC: the probability that a randomly chosen member scores above a randomly chosen non-member, 0.5 for chance and 1 for a perfect score. The standard benchmark, WikiMIA, separates members and non-members by date, with Wikipedia articles created before 2017 as members and articles on events after 1 January 2023 as non-members [Shi et al. 2023, Section 2.2 WikiMIA : A Dynamic Evaluation Benchmark, ‘Data construction’]. On it, Min-K% Prob reaches a mean AUC of 0.72 [Shi et al. 2023, Section 4.3 Implementation and Results, ‘Main results’] over five models of 2.8 to 66 billion parameters. The date split confounds membership with topic, since events after 2023 concern other subjects than older ones.

An AUC of 0.72 does not mean that a single verdict is right with that probability. A detector is used at a threshold, and the result depends on how rare members are among the texts tested. Suppose a threshold at which a detector flags 20% of members and 5% of non-members, and suppose that one text in a thousand was in the training data. Of all flagged texts, only 0.4% are then members. The numbers are assumed for the example, but the effect holds for any detector of moderate quality applied where members are rare.

> **Calculation.** Share of true members among flagged texts: Members flagged: 0.001 × 0.20 = 0.0002; Non-members flagged: 0.999 × 0.05 = 0.04995; 0.0002 ÷ (0.0002 + 0.04995) = 0.4%

**To remember.** Include the share of members among the texts tested when interpreting a membership score, because where members are rare most flagged texts were not in the training data.

#### The scores and their formulas (research level)

All scores below start from the token log-probabilities $\log p(x_i \mid x_{<i})$ of a text $x = x_1 \dots x_{n}$ of $n$ tokens, and higher scores mean “more likely seen”. LOSS and Min-K% Prob need nothing else. DC-PDD also needs the frequencies of the tokens in a reference corpus, and Min-K%++ the probabilities of all tokens of the vocabulary at every position, which closed models such as GPT-3 do not provide [Zhang et al. 2024a, Section 6 Related Work]. The LOSS score, after Yeom et al., takes the loss of the model on the text as the criterion for membership [Shi et al. 2023, Section 4.2 Baseline Detection Methods]: $s_{\mathrm{loss}}(x) = \frac{1}{n}\sum_{i} \log p(x_i \mid x_{<i})$. Min-K% Prob averages the same terms over the set $\mathcal{S}_\eta(x)$ of the share $\eta$ of tokens with the lowest probability:

$$
s_{\mathrm{MinK}}(x) = \frac{1}{|\mathcal{S}_\eta(x)|}\sum_{x_i \in \mathcal{S}_\eta(x)} \log p(x_i \mid x_{<i}) .
$$

DC-PDD computes for each token $\alpha_{i}=-p(x_{i};\mathcal{M})\cdot\log p(x_{i};\mathcal{D}^{\prime})$ [Zhang et al. 2024a, Section 3.4 Score Calculation through Comparison], the model’s probability of the token times its rarity in a reference corpus, caps the value, and averages it over the first occurrence of each distinct token. Min-K%++, as the DC-PDD paper describes it, normalises the probability of each token by the statistics of the distribution over all possible tokens [Zhang et al. 2024a, A.1 Baseline details], and so asks whether the actual token is likely relative to its alternatives. No score is best on every benchmark: on BookMIA, DC-PDD is better than Min-K% Prob by 8.6 and 13.3 percentage points [Zhang et al. 2024a, Section 1 Introduction] in AUC and TPR at 5% FPR, whereas on WikiMIA with Llama-13B Min-K%++ reaches 0.838 against 0.697 for DC-PDD [Zhang et al. 2024a, Table 2]. On the other three models tested on WikiMIA, the two scores differ by at most 0.015. The authors conclude that “token probabilities are impacted by various factors and are unreliable for detection” [Zhang et al. 2024a, Section 5.1 Main Results].

The scores can also be evaded deliberately. Dekoninck et al. fine-tuned models on rephrased benchmark items and found that no method exceeds 1.6% TPR@1%FPR on such rephrased data, even if they are repeated five times [Evading Data Contamination Detection for Language Models is, ¶66], where TPR@1%FPR is the share of members found at a threshold that flags 1% of non-members, while the benchmark accuracy rose by 10 percentage points on contaminated samples that occurred once and 15 on those that occurred five times [Evading Data Contamination Detection for Language Models is, ¶62].

When the corpus is available, membership becomes a lookup. Indexes over whole corpora, such as Data Portraits, which uses a strided Bloom filter to test membership [Albalak et al. 2024, Section 10.1 Test set decontamination, ‘Detecting test set contamination with n-grams’], turn the methods of §2 into tools for auditing open corpora.

## 10. Summary

**In short.** Deduplication, decontamination, and membership inference compute a score and apply a threshold. Exact matching comes first and removes most, MinHash with banding finds near-duplicates at the price of a soft threshold, and the index, not the computation, limits the scale. How much to remove is a decision that depends on the use of the cluster sizes afterwards. n-gram rules for benchmark items miss rephrased duplicates, and membership scores can select texts for examination but cannot prove use.

- **Kinds of duplicate.** Exact copies, near-duplicates, repeated passages, and duplicates in meaning require different methods. In Olmo 3, three stages removed three quarters of the documents, most of them exact copies between snapshots (§1).
- **Exact matching.** Normalise and hash documents, lines, or passages, and choose the unit by the duplicate to be removed. A Bloom filter stores a set in about ten bits per item at an error rate of 1% (§2).
- **Near-duplicates.** A MinHash signature estimates the Jaccard similarity, and banding turns it into a soft threshold. Compute where a setting flags half of all pairs, verify large clusters, and state which copy is retained (§3).
- **Scale.** The index grows as documents × bands × bytes per entry, about 5 TB for Olmo 3. Shards bound the memory but keep up to one copy per shard. Repeat the exact pass on the finished corpus (§4).
- **Semantic deduplication.** Embeddings find templates and paraphrases. The results range from a saving of compute to a slight loss of quality and may depend on the embedding model (§5).
- **Extent.** Removing every duplicate can leave the worse part of a snapshot. Record cluster sizes, deduplicate widely, and decide repetition separately by quality (§6).
- **Decontamination.** Measure the share of a benchmark item found in a document. n-gram rules miss rephrased items almost entirely, and embedding thresholds remove many distinct problems. Let embedding search propose and a judge decide (§7).
- **Effect on scores.** Overlap does not predict inflation. Retrain without the matched data, and compare the score with that on a control benchmark of the same domain (§8).
- **Membership inference.** Scores from token probabilities separate seen from unseen texts better than chance, but where seen texts are rare most flagged texts are unseen (§9).

All nine points rest on one trade-off: every threshold exchanges false matches against missed ones, and the right exchange depends on what the data will be used for.

## 11. Open questions

- **How much to deduplicate at frontier scale?** FineWeb’s evidence against global deduplication comes from models of 1.7 billion parameters, and Fang et al.’s from 7 billion. No study compares global deduplication followed by deliberate repetition with per-snapshot deduplication.
- **Which embedding model for semantic deduplication?** For text, results with one embedding model were positive and with another slightly negative, and no study cited here varies the embedding model alone.
- **A cheap judge of semantic duplicates.** The most accurate policy in the audit of §7 relies on a large language model. Spiesberger et al. call for a small open model that rates whether two items are duplicates in meaning [Spiesberger et al. 2026, Section 5.1 Recommendations]. Its precision on long pretraining documents is unknown.
- **Generated data.** When training data are generated by models that were themselves trained on benchmarks, contamination can enter without any benchmark text in the crawl. A search of the crawl alone cannot find it.

## 12. Check yourself

**Explain**

1.  Why does a hash of whole documents remove neither a near-duplicate article nor a cookie notice repeated on millions of pages? Which stages remove them?
2.  Why did global deduplication leave FineWeb’s oldest snapshots with worse data than it removed?

**Estimate**

3.  Two documents have word 5-gram sets of 600 and 500 elements, 450 of them shared. What is their Jaccard similarity, and with what probability does Olmo 3’s setting of 26 bands of 11 rows flag them?
4.  A corpus has 30 billion documents after exact matching, and near-duplicates are detected with 20 bands. Estimate the index at 16 bytes per entry. How many shards are needed if one machine can hold 0.5 TB?
5.  A document has 40 copies, distributed at random over 20 shards. How many copies survive sharded deduplication, and how many survive global deduplication?

**Diagnose**

6.  A model scores far above its predecessors on one benchmark but not on a second benchmark of the same domain. Which explanation do you examine first, and how?
7.  After a new deduplication job, the share of exact copies in a sample of the finished corpus is 3%, although the job reported no errors. Which part of the job do you examine?

**Decide**

8.  Your corpus will be read for several epochs, and you have a quality classifier. Do you deduplicate globally or per snapshot, and what do you record?

Answers

1.  The copies differ in their headers or footers, and the notice is embedded in otherwise different pages, so all hashes differ. MinHash with banding removes the article (§3), and the hashing of lines or a suffix array removes the notice (§2).
2.  The authors did not test the cause. The likely one is selection. A page that survives in an old snapshot is one that no later snapshot contains again. Pages that are copied and crawled again are often of high quality, whereas pages that occur once include much spam, so the survivors were worse than the removed copies (§6).
3.  The union has $600 + 500 - 450 = 650$ elements, so $J = 450/650 = 0.692$. Then $0.692^{11} = 0.0174$ and $1-(1-0.0174)^{26} \approx 0.37$, so about 37% (§3).
4.  $30 \times 10^9 \times 20 \times 16$ bytes $= 9.6$ TB, so at least 20 shards (§4).
5.  $20 \times (1 - (19/20)^{40}) \approx 17$ copies with shards, and one copy globally (§4).
6.  Contamination of the first benchmark. Search the training data for its items with embedding search and a judge, and compare the scores of the seen and unseen items with the control benchmark (§7, §8).
7.  The division of the data into shards: copies that fall into different parts are never compared. Repeat the exact pass across the whole corpus (§4).
8.  Deduplicating globally is a defensible choice here, because the classifier allows deliberate repetition of the good documents. Record the size of each cluster on the retained copy, so that repetition can use it together with the classifier. No study has compared this with deduplication per snapshot, which FineWeb found better than global deduplication without repetition, so state the choice as a judgement (§6).

## 13. Limits of the evidence

**In short.** The effects of deduplication were measured with models of at most 7 billion parameters, often in a single run per choice and by the team that built the corpus. The large reports of 2026 describe their deduplication but give no figures for its effect. The prevalence of semantic duplicates has been estimated in one open corpus, and membership scores on benchmarks built from date splits.

The conclusions of this lecture rest on few experiments, and four limits apply to them.

- **Small models.** The comparisons of global and per-snapshot deduplication used models of 1.7 and 7 billion parameters.
- **Single studies.** Most results, including the evidence for and against semantic deduplication, come from one paper each, by the team that built the method.
- **One open corpus.** The estimates of how many benchmark items have semantic duplicates come from one study of Olmo 3’s data, which searched 1% of its pretraining data and all its post-training data.
- **Date splits.** Membership scores are evaluated on benchmarks that separate members by date, which confounds membership with topic.

The descriptions of hashing, suffix arrays, Bloom filters, and the counting of survivors after sharding, where no source is marked, are standard knowledge of computer science. The size of Olmo 3’s index and the reason for its 32 shards are our estimates.

**To remember.** Treat a measured effect of deduplication as specific to its model size and corpus, and look for a second experiment before transferring it to a frontier run.

Table of evidence

The main measured results of the lecture, with their setting and source.

| Result                                                                                       | Setting                                                                                    | Source                                       |
|:---------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------|:---------------------------------------------|
| Three stages remove 75% of documents                                                         | Olmo 3 web data, 38.7 billion documents                                                    | Olmo 3 (Olmo Team 2025 (Olmo 3))             |
| Global deduplication: little gain; per snapshot: equal to RefinedWeb                         | 1.71B models, 96 snapshots                                                                 | FineWeb (Penedo et al. 2024)                 |
| Random sample better than global deduplication (Core 44.4 against 41.7)                      | 7B, 138B tokens, filtered corpus                                                           | Fang et al. (Fang et al. 2025)               |
| Semantic deduplication: 80% of the data match the baseline                                   | 125M models, C4                                                                            | SemDeDup (Abbas et al. 2023)                 |
| Semantic deduplication slightly below the baseline (Core 27.1 against 27.5)                  | 1.4B models, DCLM pool                                                                     | DCLM (Li et al. 2024a)                       |
| Standard rules remove at most 6.5% of semantic duplicates                                    | 1% of Olmo 3’s pretraining data and all its post-training data, two programming benchmarks | Spiesberger et al. (Spiesberger et al. 2026) |
| Judge with embedding search: precision and recall about 0.98                                 | mathematical problems, 146 held-out pairs from three corpora                               | Xin (Xin 2026a)                              |
| Estimated gains from contamination from −3 points (WorldSense) to 41 points (BIG-Bench Hard) | Llama 3, 8-gram overlap                                                                    | Llama 3 (Grattafiori et al. 2024)            |
| Min-K% Prob: AUC 0.72                                                                        | WikiMIA, five models up to 66B                                                             | Shi et al. (Shi et al. 2023)                 |

## Further reading

- Penedo et al., *The FineWeb Datasets* (2024), §3.4 and Appendix E: the comparison of global and per-snapshot deduplication, and the derivation of the banding curve (Penedo et al. 2024).
- Olmo Team, *Olmo 3* (2025), §3.4.1, §3.5.3, and Appendix A.2.2: a complete open deduplication pipeline with counts, and a tool for decontamination (Olmo Team 2025 (Olmo 3)).
- Fang et al., *Datasets, Documents, and Repetitions* (2025): the duplicate count as a signal of quality (Fang et al. 2025).
- Spiesberger et al. (2026): semantic duplicates of benchmarks in an open corpus and their effect (Spiesberger et al. 2026).
- Shi et al., *Detecting Pretraining Data from Large Language Models* (2023): membership inference with Min-K% Prob (Shi et al. 2023).

## References

- Abbas et al. 2023. SemDeDup: Data-efficient learning at web-scale through semantic deduplication. https://arxiv.org/abs/2303.09540
- Albalak et al. 2024. A Survey on Data Selection for Language Models. https://arxiv.org/abs/2402.16827
- Apertus et al. 2026. Apertus 1.5: From Open Text Models to Open Multimodal Reasoners. https://arxiv.org/abs/2610.15542
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Fang et al. 2025. Datasets, Documents, and Repetitions: The Practicalities of Unequal Data Quality. https://arxiv.org/abs/2503.07879
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- HuggingFaceCode/stack-v3-train. HuggingFaceCode/stack-v3-train. https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train
- Khan et al. 2024. LSHBloom: Memory-efficient, Extreme-scale Document Deduplication. https://arxiv.org/abs/2411.04257
- Kwai Keye Team 2026. Kwai Keye-VL-2.0 Technical Report. https://arxiv.org/abs/2606.10651
- Li et al. 2024a. DataComp-LM: In search of the next generation of training sets for language models. https://arxiv.org/abs/2406.11794
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Penedo et al. 2024. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. https://arxiv.org/abs/2406.17557
- Penedo et al. 2025. FineWeb2: One Pipeline to Scale Them All -- Adapting Pre-Training Data Processing to Every Language. https://arxiv.org/abs/2506.20920
- Shi et al. 2023. Detecting Pretraining Data from Large Language Models. https://arxiv.org/abs/2310.16789
- Soldaini et al. 2024. Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research. https://arxiv.org/abs/2402.00159
- Spiesberger et al. 2026. Soft Contamination Means Benchmarks Test Shallow Generalization. https://arxiv.org/abs/2602.12413
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Tirumala et al. 2023. D4: Improving LLM Pretraining via Document De-Duplication and Diversification. https://arxiv.org/abs/2308.12284
- Xin 2026a. What Should We Remove? Evaluating the Reliability and Costs of RLVR Data Decontamination. https://arxiv.org/abs/2610.21229
- Yang et al. 2023. Rethinking Benchmark and Contamination for Language Models with Rephrased Samples. https://arxiv.org/abs/2311.04850
- Zhang et al. 2024a. Pretraining Data Detection for Large Language Models: A Divergence-based Calibration Method. https://arxiv.org/abs/2409.14781
