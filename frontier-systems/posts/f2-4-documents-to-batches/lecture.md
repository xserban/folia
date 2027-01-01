# Tokenisation

Source: https://xserban.github.io/folia/frontier-systems/posts/f2-4-documents-to-batches/ · Version 0.28 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [RFC 3629 (Yergeau 2003), ¶4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a text becomes a sequence of numbers for a language model, and what the choices made in this step cost and prevent later. A small tokeniser is learned and applied by hand before the cost, the faults, and the comparison of real tokenisers are discussed. This lecture builds on the count of training operations in 1.1 and on the measurement of runs in 1.4. Lecture 2.5 continues with the path from tokens to batches.*

## Introduction

**In short.** A language model computes with numbers, whereas documents consist of characters. A *tokeniser* converts a text into a sequence of numbers and back. This lecture explains how a tokeniser is learned and applied, which faults of a model it can cause, and how two tokenisers can be compared. It is chosen before the main run, because a later change requires the embeddings, and usually the whole model, to be trained again.

Lectures 2.1 to 2.3 describe how documents are collected, filtered, and mixed, and they count the resulting corpus in tokens. The documents themselves contain no tokens. They are stored as bytes that stand for characters, and a program called the *tokeniser* divides each text into pieces from a fixed list and replaces every piece by its number in that list. The model is trained on these numbers and produces such numbers as its output, which the same program converts back into text.

The step is short, but three properties of the finished model depend on it. The first is cost. The tokeniser determines how many tokens a document contains, and training and serving are paid for by the token. The second is what the model can observe. If a long number or a rare word is divided in an unfavourable way, the model has to learn from these pieces, and some of its errors can be traced to them. The third is comparability, since the loss of a model is an average over tokens and therefore depends on how the text was divided.

The choice is made early and is hard to revise. Each entry of the list has its own row of trained numbers in the model. If the list is exchanged, these rows lose their meaning, so the embeddings, and usually the whole model, have to be trained again.

**Running example.** Six words with their frequencies form a very small training text, constructed for this lecture: “␣read” five times, “␣reads” three times, “␣reader” twice, “␣load” four times, “␣loader” three times, and “␣tread” once. Each word includes the space before it, for a reason that §2 gives, and this space is drawn as ␣. The text is so small that a tokeniser can be learned from it by hand. The result, called the *small tokeniser* here, is used in §1 to §4. For the cost in a real model, §5 uses Olmo 3 32B, the model of Lectures 0.1 and 2.1.

**Outline.** The background section explains how characters are stored and what a vocabulary is. §1 compares the units into which a text can be divided. §2 learns a vocabulary by hand, and §3 uses it to encode and decode new text. §4 describes faults of models that originate in the tokeniser. §5 calculates what a vocabulary costs, and §6 shows how two tokenisers can be compared fairly. §7 describes models that learn their own grouping of bytes. How the tokens are stored, ordered, and delivered to the accelerators is the subject of Lecture 2.5.

**To remember.** Decide on the tokeniser before the main run and test it as carefully as any other part of the design, because a later change requires the embeddings, and usually the whole model, to be trained again.

## Background: characters and bytes

**In short.** Text is stored as bytes. In UTF-8, the usual encoding, a character takes one to four bytes, one for an unaccented Latin letter and three for most Chinese characters. A tokeniser joins these bytes into tokens. Each token is an entry of a fixed vocabulary, and the model receives only the number of the entry.

The sections that follow count characters, bytes, and tokens, which are three different units for the same text. Readers who know UTF-8 and embeddings can continue with §1.

### What is stored

The Unicode standard assigns a number, the *code point*, to every character of nearly all writing systems. A file does not contain these numbers directly. It contains bytes, and an encoding determines which bytes stand for which code point. The usual encoding is UTF-8, in which each character takes one to four bytes [RFC 3629 (Yergeau 2003), ¶4]. Unaccented Latin letters, digits, spaces, and common punctuation marks take one byte, “é” takes two, the Chinese character zhōng, “中”, takes three, and the emoji “😀” takes four. A byte is a number from 0 to 255. The three bytes of “中” are 228, 184, and 173, and none of them is a character by itself.

A sentence that returns in §2 shows the difference: `The reader didn't reload 12345 files from 中国.` It has 45 characters and 49 bytes. In an English text the two counts are almost equal. In a Chinese or Hindi text there are nearly three times as many bytes as characters.

> **Calculation.** Characters and bytes of the sentence: 43 characters of 1 byte = 43 bytes; 2 Chinese characters of 3 bytes = 6 bytes; Together: 45 characters and 49 bytes

**To remember.** Count bytes and not characters when texts, tokenisers, or languages are compared. One character takes one to four bytes, depending on the script.

### Tokens and their numbers

A token is one entry of the sequence that a model reads. In this lecture it always comes from a *vocabulary*, a fixed list of $V$ entries. Each of them is a string of bytes, apart from a few special tokens (§3). The sequence can also contain entries that stand for a part of an image or of a sound, and Lecture 3.5 explains how these are made.

For text, *encoding* converts a document into the numbers of its tokens, the *token identifiers*, and *decoding* converts identifiers back into text. At the input of the model, the embedding matrix holds one row for each entry of the vocabulary, and the identifier selects the row. The size of an identifier has no meaning: entries 259 and 260 are as unrelated as any other two. At the output, a second matrix gives a score to every entry, from which the probability of each possible next token is calculated.

The average number of bytes in a token, measured on a given text, is written $c$ and called *bytes per token*. A higher $c$ means that the same text needs fewer tokens.

**To remember.** Treat the tokeniser as a part of the model. The rows of its input and output matrices have a meaning only together with the list of entries for which they were trained.

## 1. Units of text

**In short.** Single characters or bytes give a small vocabulary and very long sequences. Whole words give short sequences, but no vocabulary contains every word. Most language models use subwords, pieces between a byte and a word: frequent words are one piece, and rare words are composed of several. With bytes as the smallest pieces, every text can be represented.

The entries of a vocabulary could be characters, bytes, or whole words. Each of these choices is simple, and each has a disadvantage that explains why present models use none of them alone.

**Words.** A vocabulary of words gives the shortest sequences. The number of words, however, has no limit. New names, compounds, misspellings, and inflected forms appear constantly. The translation models of 2015 typically kept 30,000 to 50,000 words [Sennrich et al. 2015, Section 1 Introduction], and a model of this kind can neither translate nor produce a word outside its list [Sennrich et al. 2015, Section 1 Introduction]. A missing word has to be replaced by a common entry for everything unknown, and its content is lost.

**Characters.** With characters, every word can be spelled, but the sequence becomes about as long as the text has letters. The vocabulary is not small either, if all writing systems are to be covered. The authors of GPT-2 put the number of Unicode symbols that would be needed at more than 130,000 [Radford et al. 2019 (GPT-2), 2.2. Input Representation].

**Bytes.** With bytes, 256 entries suffice for every text in every language, and nothing is ever unknown. The sequence is now at its longest, since a Chinese character becomes three entries. The authors of GPT-2 also observed that their own models of single bytes fell behind on a large corpus [Radford et al. 2019 (GPT-2), 2.2. Input Representation]. This was the state in 2019, and §7 describes newer designs that read bytes.

The length of the sequence matters because the model performs its operations once for each token, and because its context holds a limited number of tokens. The size of the vocabulary matters because each entry adds a row to two matrices and has to occur often enough to be trained. Sennrich et al. describe these two opposing aims, a small vocabulary and a compact text [Sennrich et al. 2015, Section 3.1 Related Work], and proposed a compromise.

**Subwords.** A *subword* is any piece between the smallest unit and a whole word. Frequent words receive an entry of their own, and rare words are composed of several pieces. GPT-2 combined this idea with bytes as the smallest pieces, so that a base of 256 entries is enough [Radford et al. 2019 (GPT-2), 2.2. Input Representation] and a word that was never seen can still be written byte by byte. The table compares the four units for “␣reloads”, a word that the constructed training text does not contain.

| Unit                            | Entries in the vocabulary                    | “␣reloads” as             | Text outside the training sample       |
|:--------------------------------|:---------------------------------------------|:--------------------------|:---------------------------------------|
| Words                           | as many as are kept, often tens of thousands | an unknown word           | lost                                   |
| Characters                      | up to one for each symbol of every script    | 8 entries                 | possible, if the symbol is in the list |
| Bytes                           | 256                                          | 8 entries                 | always possible                        |
| Subwords, small tokeniser of §2 | 256 bytes and 8 learned pieces               | 4 entries: ␣, re, load, s | always possible, with more entries     |

Figure 1 shows the steps for a text of two words. Most tokens of the English word cover several characters, whereas the Chinese character, which the constructed training text does not contain, is divided into three tokens.

**Figure 1.** One text in four forms, encoded with the small tokeniser of §2. The unit changes from row to row. In the first text, nine characters are stored as eleven bytes, which the tokeniser joins into seven tokens, and the model receives only the seven numbers in the last row. The letters of “load” share one token, whereas the Chinese character zhōng, “中”, the last in the first row, is divided into three, each of which is a single byte. *Try:* compare “␣load” with “␣loa”: the shorter text needs more tokens. *Simplified:* the vocabulary has eight learned entries. The tokeniser of a large model has tens or hundreds of thousands and may hold common Chinese characters as single tokens.

**To remember.** Every choice of units exchanges the size of the vocabulary for the length of the sequence. Subwords are the usual compromise, and if their smallest units are bytes, no text is unknown, although a text unlike the training sample needs more tokens.

## 2. Learning a vocabulary

**In short.** Most large models use byte-pair encoding. The text is first split into pieces, usually words with their leading space. Then the two neighbouring tokens that occur together most often are joined, again and again, until the vocabulary has the desired size. A rule is needed for ties, because two programs that break them differently learn different tokenisers. The vocabulary reflects the sample on which it was learned, and because of the split no token is longer than one piece, which limits what a larger vocabulary can save.

The pieces of a subword vocabulary are not chosen by a linguist. They are learned from a sample of text by counting, before the training of the model begins. The usual method is *byte-pair encoding*, abbreviated BPE. All the published models that Land and Bartolo tested in 2024 use it [Land and Bartolo 2024, Section 3.1.2 Intermediate BPE fragments]. BPE was originally a method for compressing data, and in 2015 Sennrich et al. adapted it to words [Sennrich et al. 2015, Section 3.2 Byte Pair Encoding (BPE)]. This section applies it by hand to the constructed training text and then discusses what the result depends on.

### Splitting the text first

Before anything is counted, the text is split into pieces called *pretokens*, and no merge may cross from one piece into the next [Liu et al. 2025b, Section 2.1 Background on BPE]. The authors of GPT-2 explain one reason. When they applied the method to the bytes directly, the vocabulary filled with versions of common words that differ only in the punctuation after them [Radford et al. 2019 (GPT-2), 2.2. Input Representation]. They therefore prohibited merges between different kinds of characters and made an exception for the space [Radford et al. 2019 (GPT-2), 2.2. Input Representation], which may be joined to the word after it. This is why the words of the constructed training text begin with a space.

The rules differ between tokenisers. The table applies three published ones to the sentence from the background section. We applied them with our own version of the published patterns.

| Rules of                                                                           | Pieces                                                                             | Number |
|:-----------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------|-------:|
| GPT-2 (openai/gpt-2: src/encoder.py)                                               | `The` `␣reader` `␣didn` `'t` `␣reload` `␣12345` `␣files` `␣from` `␣中国` `.`       |     10 |
| cl100k, used by GPT-3.5 and GPT-4 (openai/tiktoken: tiktoken_ext/openai_public.py) | `The` `␣reader` `␣didn` `'t` `␣reload` `␣` `123` `45` `␣files` `␣from` `␣中国` `.` |     12 |
| o200k, also from OpenAI (openai/tiktoken: tiktoken_ext/openai_public.py)           | `The` `␣reader` `␣didn't` `␣reload` `␣` `123` `45` `␣files` `␣from` `␣中国` `.`    |     11 |

All three keep a word together with the space before it. They differ in two places. GPT-2 keeps a number of any length in one piece, whereas the other two cut it into groups of at most three digits and leave the space outside. The endings of contractions, such as `'t`, are a piece of their own in the first two and stay with the word in the third. Each piece can become a single token if it is frequent enough, but no token can contain parts of two pieces. Under the later rules no vocabulary, however large, can hold “12345” as one entry. The rules also treat signs that look alike differently: GPT-2 separates `'t` only after a straight apostrophe, so the same word with a typographic apostrophe is divided in another way.

**To remember.** Compare the splitting rules of two tokenisers before their vocabularies. A token can never cross the border of a piece, so the rules decide what the merges can learn, above all for numbers, contractions, and line breaks.

### Merges by hand

The method has three steps. All single bytes form the first vocabulary [Liu et al. 2025b, Section 2.1 Background on BPE], and every word is written as a sequence of bytes. Then the program counts how often each pair of neighbouring tokens occurs in the sample, adds the most frequent pair to the vocabulary as a new token, and replaces the pair by this token everywhere. The counts are updated and the next pair is chosen, until the vocabulary has reached its target size (Liu et al. 2025b). Joining one pair is called a *merge*.

The constructed training text has 18 words and 104 bytes. In the first count, the pair “a” and “d” occurs 18 times, once in every word. No other pair is as frequent, so “ad” becomes the first new entry. The word “␣read” is now written with four tokens instead of five: ␣, r, e, ad.

In the second count two pairs are equally frequent. “r” and “e” are neighbours in “␣read”, “␣reads”, “␣reader”, and “␣tread”, which is 5 + 3 + 2 + 1 = 11 times. “e” and “ad” are neighbours in the same words, also 11 times. The method itself does not say which of them comes first, so a rule is needed. Our rule is that the pair later in alphabetical order is taken. The first tokens of the two pairs are compared first, then the second ones, and the space stands before all letters. The rule selects “r” and “e”, because “r” comes after “e”.

The table continues in this way up to eight merges. The new entries are numbered from 256, because the numbers 0 to 255 belong to the single bytes.

| Merge | Pair                              | Count | New entry | Identifier | Tokens of the training text |
|------:|:----------------------------------|------:|:----------|-----------:|----------------------------:|
|       |                                   |       |           |            |                         104 |
|     1 | a + d                             |    18 | ad        |        256 |                          86 |
|     2 | r + e (tie with e + ad)           |    11 | re        |        257 |                          75 |
|     3 | re + ad                           |    11 | read      |        258 |                          64 |
|     4 | ␣ + read                          |    10 | ␣read     |        259 |                          54 |
|     5 | o + ad (tie with ␣ + l and l + o) |     7 | oad       |        260 |                          47 |
|     6 | l + oad (tie with ␣ + l)          |     7 | load      |        261 |                          40 |
|     7 | ␣ + load                          |     7 | ␣load     |        262 |                          33 |
|     8 | e + r                             |     5 | er        |        263 |                          28 |

The other merges follow in the same way. After the second one, “␣read” is ␣, re, ad, and “␣load” is ␣, l, o, ad.

- **Merges 3 and 4.** “re” and “ad” are neighbours 11 times, more often than any other pair, and become “read”. The space stands before “read” in 5 + 3 + 2 = 10 places, but not in “␣tread”, where “t” stands between them.
- **Merge 5.** Three pairs now occur 4 + 3 = 7 times, all in “␣load” and “␣loader”: the space with “l”, “l” with “o”, and “o” with “ad”. Of their first tokens, “o” is the last in the alphabet, so “oad” is joined.
- **Merges 6 and 7.** The space with “l” and “l” with “oad” are again equal, and “l” comes after the space, so “load” is joined. Then the space and “load” follow, also 7 times.
- **Merge 8.** “e” and “r” occur 2 + 3 = 5 times, in “␣reader” and “␣loader”. The next most frequent pairs, “␣read” with “s” and “␣load” with “e”, occur 3 times.

Every merge shortens this training text by exactly its count. After eight merges the 104 bytes are 28 tokens, or 3.7 bytes per token. The words “␣read” and “␣load” are now single tokens, “␣reader” is “␣read” and “er”, and “␣tread” is “␣”, “t”, and “read”. The vocabulary has 264 entries, the 256 bytes and the eight merges. One more is added by hand in §3.

> **Calculation.** Length of the training text: Bytes: 5 × 5 + 3 × 6 + 2 × 7 + 4 × 5 + 3 × 7 + 1 × 6 = 104; After eight merges: 104 − 18 − 11 − 11 − 10 − 7 − 7 − 7 − 5 = 28 tokens; 104 ÷ 28 = 3.7 bytes per token

**The opposite rule for ties.** If the pair earlier in alphabetical order is taken instead, the second merge joins “e” and “ad”, because “e” comes before “r”. The eight new entries are ad, ead, read, ␣read, ␣l, ␣lo, ␣load, and er. The training text again takes 28 tokens. The two tokenisers nevertheless differ. The new word “␣reloads” takes four tokens with the first rule and seven with the second, which has not learned “re” or “load” as separate pieces. Two correct programs can thus learn different tokenisers from the same text.

**To remember.** A vocabulary is the result of counting and of a rule for ties. State the rule, including the place of the space, and treat the ordered list of merges as part of the tokeniser, because the same size and the same compression of the training text do not show that two tokenisers are equal.

### What the sample determines

The small tokeniser has an entry for “␣load” because its sample contained the word often enough. For “␣tokens”, in contrast, it needs seven, one for each byte, because none of the pairs in this word was ever joined. In the same way, a tokeniser trained mostly on English joins English words early and leaves other languages, code, and numbers in many small pieces.

A second effect is less visible. Of the eight entries that were learned, four never appear when the training text is encoded: “ad”, “re”, “oad”, and “load” were steps on the way to longer entries that contain them. Such intermediate entries stay in the vocabulary. In a new text they can be useful, as “re” and “load” are in “␣reloads”, but some of them are almost never used, and §4 shows what follows for the model.

**To remember.** Learn a vocabulary, or choose one, on a sample that resembles the training mixture in its languages, code, and numbers, because the merges favour whatever the sample contained.

### Tokens longer than a word

In languages that separate words by spaces, a tokeniser that splits the text at spaces can learn a token such as “␣loader” or a part of a word, but never two words. Figure 2 shows the consequence on a second constructed text, which consists of whole sentences and has 244 bytes. After 50 merges it takes 65 tokens, or 3.75 bytes per token. The curve then approaches a limit that no further merge can pass.

**Figure 2.** Byte-pair encoding on a constructed text of 244 bytes: bytes per token against the number of merges. Plain BPE (grey) stops at 5.30 bytes per token, the average length of a word with its space (dashed line), because the text is split at spaces first and no token can then be longer than a word. If merges across spaces are allowed after merge 40 (teal), the curve passes this limit. At 50 merges the first sentence takes 11 tokens with plain BPE and 8 with merges across spaces, in which “loader reads the”, “and the”, and “packs the”, each with its leading space, have become single tokens. *Try:* move the merges to 69 and beyond. *Simplified:* the text is very small and constructed for this figure, so the second stage soon learns whole phrases. On real corpora the gain is measured on held-out text (§5).

The same limit appears on real text. Once every frequent word is a single token, further merges add only rare words, and the number of bytes per token barely grows. On the English evaluation corpus of Liu et al., BPE hardly improves beyond about 50K entries, and it reaches 4.45 bytes per token at 200K [Liu et al. 2025b, Section 2.3 Encoding efficiency], and with every word in the vocabulary it could not exceed 4.68. The limit comes from the split and not from the merges, which could continue across spaces.

SuperBPE removes the limit in a second stage: after a first stage of ordinary BPE up to a chosen size, the training continues from the vocabulary learned so far, but the text is no longer split at spaces first [Liu et al. 2025b, Section 2.2 SuperBPE tokenization]. The new tokens often capture common multi-word expressions [Liu et al. 2025b, Section 4.2 Loss distribution analysis, ‘Low-loss tokens’], such as “by accident”. With a vocabulary of 200,000 entries, SuperBPE represents the same text in fewer tokens than BPE, on average by up to 33% [Liu et al. 2025b, Abstract].

**To remember.** Expect little from a larger vocabulary once frequent words are single tokens, if the text is split at spaces. A further saving requires tokens that cross word boundaries, and its value must then be measured on a trained model.

Learning on a large text

A real sample has billions of bytes, and a vocabulary of 100,000 entries requires almost as many merges, so counting the whole text again before each merge would take far too long. Two measures reduce the work, and both are already described by Sennrich et al.

The first uses the split. Because no merge crosses the border of a piece, all copies of a word are divided in the same way. The program can therefore work on a list of the distinct words and weight each by its frequency [Sennrich et al. 2015, Section 3.2 Byte Pair Encoding (BPE)]. For the constructed training text, one count then covers 36 bytes instead of 104. In a large text the reduction is much greater, because frequent words are repeated millions of times.

> **Calculation.** Work of one count over the training text: Every word where it stands: 18 words with 104 bytes; Each distinct word once: 6 words with 5 + 6 + 7 + 5 + 7 + 6 = 36 bytes

The second measure avoids counting again. A merge changes only the pairs that touch the places where it was applied. After the first merge in the example, “e” and “a” are no longer neighbours, and “e” and “ad” are, but the count of “␣” and “r” is the same as before. The program keeps an index of where each pair occurs and updates only what has changed [Sennrich et al. 2015, Section 3.2 Byte Pair Encoding (BPE)].

**To remember.** Count each distinct word once with its frequency, and after a merge update only the pairs that it touches. The result is the same as that of the slow procedure, which can serve as a test of the fast one.

Unigram and SentencePiece: other ways to learn a vocabulary

Papers on language models, older ones in particular, often name two alternatives to byte-pair encoding with a split at spaces. One is another method, and the other is a program.

The *unigram* method of Kudo works in the opposite direction. It starts from a large vocabulary [Kudo 2018, Section 3.2 Unigram language model] and repeatedly removes the entries that contribute least to the probability of the training text. Every entry has a probability, and a text is divided so that the product of the probabilities of its pieces [Kudo 2018, Section 3.2 Unigram language model] is largest. Because it assigns probabilities to divisions, it can also offer several divisions of the same sentence [Kudo 2018, Section 3.2 Unigram language model].

*SentencePiece* is a program that can train either method. It needs no text that is already divided into words [Kudo and Richardson 2018, Abstract], and it treats the space as an ordinary symbol [Kudo and Richardson 2018, Section 3.1 Lossless Tokenization]. This is useful for languages such as Chinese and Japanese, which are written without spaces between words. It also shows that the split of this section is a choice, and that the statement of this section, a token is never longer than a word, holds only where such a split is used.

Which method leads to better models was tested by Bostrom and Durrett. Their unigram models matched or exceeded those with byte-pair encoding in English and Japanese [Bostrom and Durrett 2020, Abstract]. The models had the size and the training objective of RoBERTa-base, with 20,000 entries [Bostrom and Durrett 2020, Section 4 Downstream Task Experiments], that is, they filled in masked words and did not generate text, and each was pretrained only once [Bostrom and Durrett 2020, Table 4]. We found no such comparison for large generative models in the texts read.

**To remember.** Read in a paper which method was used and whether the text was split at spaces, because both are choices. A result for one kind of model, such as small masked models, does not settle the question for another.

## 3. Encoding and decoding

**In short.** A new text is encoded by applying the learned merges in the order in which they were learned. Decoding joins the bytes of the entries again. If the smallest units are bytes and no step normalises the text, it returns the original exactly, whereas a list of tokens that is decoded and encoded again can come back as a different list. Special tokens, which mark for example the end of a document, are added by hand, and text from outside must never turn into one. All stages of a model have to use exactly the same tokeniser.

Once a vocabulary has been learned, the tokeniser is applied to every document of the corpus, to every prompt, and in the opposite direction to every answer. Its rules are deterministic, so mistakes arise mainly where two programs apply different rules, or where text and tokens are treated as if they were interchangeable.

### Encoding a new text

To encode a text, the program splits it with the same rules as during learning. In each piece it starts from the single bytes and applies the learned merges [Sennrich et al. 2015, Section 3.2 Byte Pair Encoding (BPE)], in the order in which they were learned. GPT-2’s program, for example, always joins the pair that was learned first [openai/gpt-2: src/encoder.py, ¶10] among those present.

The word “␣reloads” does not occur in the constructed training text. It starts as eight bytes: ␣, r, e, l, o, a, d, s. The merges of §2 are now tried one after another.

1.  “a” and “d” are neighbours and become “ad”.
2.  “r” and “e” become “re”.
3.  “re” and “ad” are not neighbours, so the third merge changes nothing, and neither does the fourth.
4.  The fifth merge joins “o” and “ad” to “oad”, and the sixth joins “l” and “oad” to “load”.
5.  The seventh would join “␣” and “load”, but “re” stands between them. The eighth finds no “e” before an “r”.

The result is ␣, re, load, s, with the identifiers 32, 257, 261, and 115.

The order matters, and not the length of the entries. In “␣here”, the pair “r” and “e” is joined by the second merge, so the eighth, “e” and “r”, no longer applies. The tokens are ␣, h, e, re. A program that instead looked for the longest entry from left to right would find ␣, h, er, e. Both lists represent the same text, but the model was trained only on lists of the first kind.

**To remember.** Apply the merges in the order in which they were learned. A program that searches for the longest entry produces valid tokens in a wrong division, and no error reports it.

### Decoding and the round trip

Decoding is simpler. Each identifier, except those of special tokens, stands for a string of bytes, the strings are joined, and the bytes are read as UTF-8. If the tokeniser uses bytes as its base and changes nothing beforehand, a text that is encoded and decoded returns unchanged. Some tokenisers first *normalise* the text, for example by replacing characters that Unicode regards as equivalent. SentencePiece therefore promises only that the normalised text returns [Kudo and Richardson 2018, Section 3.1 Lossless Tokenization].

The opposite direction has no such guarantee. A model produces tokens one by one and is free to choose any of them, including a list that the encoder would never produce.

Suppose that a model with the small tokeniser produces 32, 257, 256, which are ␣, re, and ad. Decoded, they give “␣read”. If this text is encoded again, the result is the single token 259. The text is the same, but the list of tokens is not.

The difference matters when a probability was recorded for each token. In reinforcement learning, for example, a model writes an answer, and the training then uses the probability that each chosen token had. If only the text is stored and encoded again for the training, these probabilities can belong to tokens that are no longer there. Mistral names this error in the report on its own training and gives an example in which the generated tokens “the” and “re” became the single token “there” when the text was encoded again [Mistral Large 4, Section 4.4.2 Train-inference mismatch] (see Lecture 6.4 §1). No measurement of how often it happens was found in the texts read.

Decoding token by token raises a further question. The character “中” is three tokens in the small tokeniser, 228, 184, and 173, and the first of them alone is not a valid character. The UTF-8 standard requires programs to guard against such incomplete sequences [RFC 3629 (Yergeau 2003), ¶5]. GPT-2’s program replaces them by a substitute sign [openai/gpt-2: src/encoder.py, ¶6]. An answer that is sent to the user token by token, as Lecture 7.1 §1 describes, can therefore show a broken sign for a moment, unless the program holds back the bytes until the character is complete.

**To remember.** A text survives encoding and decoding if the smallest units of the tokeniser are bytes and it does not normalise the text. A list of tokens need not survive the opposite way, so store the tokens themselves wherever each of them matters.

### Special tokens

The documents of a corpus are joined into long sequences, and the model has to recognise where one ends and the next begins. A sign from ordinary text cannot serve for this, because any sign could also occur inside a document. The vocabulary therefore receives special tokens, entries that stand for no text. Land and Bartolo describe them as entries defined by hand that usually bypass the splitting of the text [Land and Bartolo 2024, Section 2.1 Tokenizer analysis]. They take no part in the merges. In the published definition of cl100k, for example, the merges and the special tokens stand in two separate lists, and the mark for the end of a text has the identifier 100,257 [openai/tiktoken: tiktoken_ext/openai_public.py, This is equivalent, but executes faster].

The small tokeniser receives one special token, the end token, with the identifier 264. The vocabulary then has 265 entries. A document that consists of “␣reader” becomes 259, 263, 264.

Other special tokens mark the roles in a conversation, and Lecture 6.0 §1 shows how a dialogue is written with them. Each of them also has a written form, so that programs can display it. For cl100k, the end of a text is written `<|endoftext|>`. An ordinary document can contain exactly these characters, for example a guide to language models. If the tokeniser converts them into the special token, the document appears to end in the middle. Land and Bartolo suspect this cause where special tokens that should have been completely untrained had apparently been seen in training [Land and Bartolo 2024, Section 3.1.3 Special tokens]. In a service the consequence is more serious, because the message of a user could then open a false turn of the conversation (see Lecture 6.0 §2).

**To remember.** Encode every text from outside, whether a document, a prompt, or the result of a search, so that it can never become a special token. Only the program that assembles the sequence may insert one.

### One tokeniser for all stages

Each row of the embedding matrix corresponds to one token, so a model trained with one vocabulary cannot read the identifiers of another. Every stage that follows pretraining, from mid-training to fine-tuning, evaluation, and serving, must therefore cut text exactly as pretraining did, including the rules applied before the merges.

A mismatch in these rules does not raise an error. It changes the identifiers silently. OLMo 2, the predecessor of Olmo 3, shows how this happens. Shortly after its first release, its team found that the base model split text by other rules than the instruct model [OLMo et al. 2024, C.3 OLMo 2-Instruct Preview Models], the version fine-tuned to follow instructions: the custom rules for splitting text had not survived the training of the latter [OLMo et al. 2024, C.3 OLMo 2-Instruct Preview Models]. The team retrained the fine-tuned models [OLMo et al. 2024, C.3 OLMo 2-Instruct Preview Models] and marked the released ones as previews.

Olmo 3 keeps the tokeniser of OLMo 2, which is derived from OpenAI’s cl100k [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Tokenizer’], and has 100,278 entries [Ai2, Olmo 3 32B, configuration at step 1,000, ¶4]. Its training data are tokenised in advance (allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-of), so a change of tokeniser means a new tokenisation of the whole corpus as well as a new model.

Speed of encoding

A corpus has to be encoded at least once, and the time for this can be estimated from published measurements. Jiang and Gong measured widely used programs on English Wikipedia, with 30 processes side by side that each used one thread [Jiang and Gong 2026, H.1 Experiment Setup]. In one process, OpenAI’s tiktoken with the vocabulary cl100k encoded 11.2 MiB a second [Jiang and Gong 2026, Table 5], and Hugging Face’s library with the vocabulary of Llama 3.1 1.84 MiB a second [Jiang and Gong 2026, Table 5]. In both cases all articles were joined into one long text. When each article was encoded separately, the first program was about as fast as before, and the second reached 2.74 MiB a second [Jiang and Gong 2026, Table 5]. The authors measured these programs as the baseline for their own method. The two programs were run with different vocabularies, so the values do not show whether the program or the vocabulary causes the difference.

The pretraining of Olmo 3 32B covered 5.5 trillion tokens [Olmo Team 2025 (Olmo 3), Section 2.4 Costs]. If a token holds 4.4 bytes, the value that the authors of another study give for the tokeniser of Llama 3 [Pagnoni et al. 2024, Section 5.1 Parameter Matched Compute Optimal Scaling Trends], this is about 24 TB of text. Encoding all of it once takes about 570 core-hours at the first speed and 3,500 at the second, which is 4.5 or 27 hours on 128 processor cores. Documents can be encoded independently of one another, so the work can be divided among as many cores as are available. With the speed for separate documents, the longer time falls to about 2,300 core-hours, or 18 hours. The estimate assumes that every core reaches the measured speed and that reading the files is not the limit.

> **Calculation.** Time to encode the pretraining data of Olmo 3: 5.5 trillion tokens × 4.4 bytes (assumed) = 24 TB; At 11.2 MiB a second: 2.1 million seconds, or about 570 core-hours; At 1.84 MiB a second: 12.5 million seconds, or about 3,500 core-hours; On 128 cores: 4.5 hours and 27 hours; At 2.74 MiB a second (separate documents): about 2,300 core-hours, or 18 hours on 128 cores

**To remember.** Estimate the time to encode a corpus as its bytes divided by the speed of one core and by the number of cores. The work is slow for one core, but it is easily divided.

Tokenisers of five recent models

The reports of large models that were read for this lecture describe their tokenisers in a sentence or two, and most of them take over an existing vocabulary rather than design one.

| Model                                                                                                                               | Vocabulary                                                                                 | Origin, as reported                                                      |
|:------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| Llama 3                                                                                                                             | 128,000 [Grattafiori et al. 2024, Section 3.2 Model Architecture]                          | 100,000 tokens of OpenAI’s tiktoken and 28,000 added for other languages |
| DeepSeek-V3, kept in V4 with a few added special tokens and the same size [DeepSeek-AI et al. 2026a, Section 4.1 Data Construction] | 128,000 [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction]                          | byte-level BPE, own                                                      |
| MiniMax-M2                                                                                                                          | 200,064 [Chen et al. 2026i, Section 2.1 Overall Architecture]                              | not named                                                                |
| MAI-Base-1                                                                                                                          | 200,019 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.1 Model Architecture] | OpenAI’s o200k_base, adopted for easier use with existing tools          |
| Olmo 3                                                                                                                              | 100,278 [Ai2, Olmo 3 32B, configuration at step 1,000, ¶4]                                 | derived from OpenAI’s cl100k                                             |

Some reports explain their choice. Llama 3’s added tokens raised both the compression and the performance on tasks, and left the tokenisation of English unchanged [Grattafiori et al. 2024, Section 3.2 Model Architecture]. Microsoft states that tokenisers trained in-house had performed somewhat better, but chose the published one (MAI-Thinking-1: Building a Hill-Climbing Machine). DeepSeek’s tokeniser joins punctuation with line breaks, which may cause the so-called token boundary bias [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction] for prompts without a final line break (§4), so its team split some of these joined tokens at random in training [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction].

Two reasons for adopting a vocabulary are plausible: its quality is hard to judge (§6), and tools for it already exist.

**To remember.** When a report names its tokeniser, find out whether the vocabulary was taken over, and from where, because an adopted vocabulary reflects the sample of its makers and not the training data of the new model.

**To remember.** Store the tokeniser, with its rules for splitting text, together with the weights, and compare the token identifiers of a few test texts at every hand-over between stages.

## 4. Faults caused by tokenisation

**In short.** Some faults of a model originate in its tokeniser. Entries that hardly occurred in the training can produce unpredictable output. The way in which digits are grouped changed the share of correct sums in tests of OpenAI’s models of 2023. A prompt that ends inside a token can lead to a wrong continuation, mainly in code, in languages written without spaces, and in languages with long compounds. Errors in counting letters are often attributed to the tokeniser, but the evidence for this is divided.

When a model answers a simple question wrongly, the cause can lie in its training, in its size, or in the numbers that it received. The last possibility can be tested directly, because the tokens of a prompt can be displayed without running the model. This section describes three faults with a known connection to the tokeniser and, in a box, one whose cause is disputed.

### Tokens that were hardly trained

The row of an entry in the embedding matrix is useful only if the entry occurred in the training text. If it hardly occurred, its row stays close to its initial value or is changed only by side effects of the training, and the model can respond unpredictably when such a token appears in a prompt. The best-known example is “␣SolidGoldMagikarp”, an entry of the vocabulary that was made for GPT-2.

The small tokeniser shows how such entries arise. “oad” was needed as a step towards “load”, but no word of the training text contains it as a separate token. A model trained on this text would never see the identifier 260, although a word such as “␣toad” in a prompt would contain it.

Land and Bartolo, of the company Cohere, searched for hardly trained tokens in published models. They first select suspicious entries from the weights and then test whether the model can repeat them on request [Land and Bartolo 2024, Section 2.3 Verification of candidate tokens]. They found such tokens in every model that they tested [Land and Bartolo 2024, Section 5 Discussion and Conclusion], including those of their own company, typically 0.1 to 1% of the vocabulary. The intermediate steps of the merges are one source. The main factor besides the size of the vocabulary, however, appears to be whether the tokeniser was trained on data similar to those of the model [Land and Bartolo 2024, Section 5 Discussion and Conclusion].

Three models illustrate this. GPT-2 XL had 67 confirmed cases [Land and Bartolo 2024, Section 3.2 Model-specific observations] among 999 tested entries. GPT-J, a later model from other developers, used the same vocabulary with other training data and had 200 of 999 [Land and Bartolo 2024, Section 3.2 Model-specific observations]. “␣SolidGoldMagikarp” was confirmed in GPT-J but not in GPT-2 [Land and Bartolo 2024, Section 3.2 Model-specific observations]. GPT-NeoX 20B, whose tokeniser was trained on the same data set as the model [Land and Bartolo 2024, Section 3.2 Model-specific observations], had 10 of 993 [Land and Bartolo 2024, Section 3.2 Model-specific observations]. The models also differ in other respects, so this is an indication and not a controlled comparison.

**To remember.** Test the entries of a vocabulary that was taken over from elsewhere. Ask the model to repeat each suspicious token, because an entry that is common in one corpus may hardly occur in another.

### Numbers

Arithmetic depends on the position of the digits, and a tokeniser can hide this position. If numbers are treated like words, the merges create entries for frequent numbers only, so “380” may be one token and “381” two. Many tokenisers therefore use a rule. Some split every number into single digits. One argument for this is that a model that sees “342792” as one token would have to learn by heart the result of every sum, difference, and product of this number with each other number token [Hugging Face, Smol Training Playbook, Architecture Choices, ‘The Tokenizer’]. Others, such as Llama 3’s tokeniser, have unique tokens for the numbers from 1 to 999 [Hugging Face, Smol Training Playbook, Architecture Choices, ‘The Tokenizer’].

Groups of three digits raise the question of the side from which they are counted. By the rules of cl100k they start on the left, whereas a person who writes commas starts on the right.

| Number        | Groups from the left | Groups between commas |
|:--------------|:---------------------|:----------------------|
| 7654321       | 765, 432, 1          | 7, 654, 321           |
| 5432109       | 543, 210, 9          | 5, 432, 109           |
| Sum: 13086430 | 130, 864, 30         | 13, 086, 430          |

In the last column, the third group of the sum depends on the third groups above it, and on nothing else. In the middle column the groups of the sum are divided at other positions than those of the two numbers, because the sum has one digit more. Its last group, “30”, cannot be derived from “1” and “9” alone.

Singh and Strouse measured the effect of this choice with models of OpenAI. They asked GPT-3.5, in the version of March 2023, for sums of numbers with seven to nine digits, and gave eight solved examples in each prompt. Written without separators, 75.6% of the sums were correct, and with commas, which force the groups to start on the right, 97.8% [Singh and Strouse 2024, Section 3.1 Main results]. Where the sum was longer than both numbers, as in the table, the share without separators fell to about 8% [Singh and Strouse 2024, Section 4.1 L2R tokenization is significantly worse when answer is longer than addends]. Other separators had nearly the same effect [Singh and Strouse 2024, Section 3.2 Controlling for comma-based semantic priors]. Later versions of GPT-3.5 showed the difference as well. It was much smaller in GPT-4 of June 2023, and larger again in GPT-4 Turbo [Singh and Strouse 2024, Section 6 Tokenization-dependent effects mostly extend to future models].

All these models date from 2023, and we found no repetition of the test with later models in the texts read, so the numbers do not describe present models. The results show an effect of the grouping within one model. They do not show which grouping is best for training. For that, the authors write, the same model would have to be trained on the same data with different groupings [Singh and Strouse 2024, Section 8 Discussion], an experiment that they could not carry out and that we did not find in the texts read.

**To remember.** Before two models are compared in calculation, look at how each groups the digits, and write the numbers in a form that gives both the same groups. Otherwise the test measures the tokeniser as well as the model.

### Prompts that end inside a token

A model learns from sequences that the tokeniser has produced. The end of a prompt can interrupt a word at a place where the tokeniser would never have put a border.

In the small tokeniser, “␣load” is one token. If a user types “␣loa” and expects the model to add the “d”, the prompt consists of four tokens, ␣, l, o, a. This sequence never occurs in the training text, because the complete word is always a single token. A model that was trained on this text therefore has no reason to continue with “d”. A space at the end of a prompt has the same effect. The next word would have to be “read” without its space, a token that followed only the “t” of “␣tread”.

Xu et al. show the same with a real model. After “natural language processin”, Llama 3.2 with one billion parameters gave the letter “g” a probability of only 0.002 [Xu et al. 2026, Section 2 Background on partial token problem], because “␣processing” is one token in its vocabulary. In English the problem is mostly avoided if a prompt ends with a complete word and without a space [Xu et al. 2026, Section 2 Background on partial token problem]. In a chat it is also generally not noticed, because special tokens separate the prompt from the answer [Xu et al. 2026, Section 6 Related work and discussion, ‘Partial token problem’].

It is different where complete words end inside a token. Chinese is written without spaces, German joins words into compounds, and code contains sequences of punctuation marks such as `():` that are often one token. Depending on the tokeniser, 14 to 25% of the word borders in Chinese text [Xu et al. 2026, Section 3 Misalignment between tokens and “words”, ‘Code’] did not coincide with the border of a token. In code, at least half of the borders after a punctuation mark lay inside a token for six of seven tokenisers, and 16 to 33% for that of Gemma [Xu et al. 2026, Table 1]. The authors then asked models to repeat a sentence of which the beginning was already given. When the beginning ended at a word but inside a token, Qwen3-32B continued correctly in 15% of the Chinese cases, against 94% when it ended where a token ends [Xu et al. 2026, Table 3]. In German and in code the losses were of similar size, and larger models were not less affected [Xu et al. 2026, Section 4.3 Results, ‘Scaling does not mitigate the problem’]. The cases were selected so that the prompt always ended inside a token, so the shares do not state how often the fault occurs in use.

Two remedies change only the generation and not the model. *Token healing* takes one or more tokens off the end of the prompt and allows only continuations that begin with the removed text [Xu et al. 2026, Section 2 Background on partial token problem]. An exact method, ByteSampler, considers all divisions into tokens that agree with the prompt, including those in which a token extends beyond its end [Xu et al. 2026, Section 5 Exploring inference-time solutions]. For the prompt “␣loa” of the example, it would also consider that the user has begun the token “␣load”. With Qwen3-32B, token healing raised the share in Chinese to 99% [Xu et al. 2026, Table 4], in German to 83% [Xu et al. 2026, Table 4], and in code to 94% [Xu et al. 2026, Table 4], and the exact method reached 100% in all three, at the price of about one additional pass through the model [Xu et al. 2026, Section 5.2 Results]. The team of DeepSeek-V3 chose another way and divided some joined tokens at random during the training (box “Tokenisers of five recent models” in §3), but did not publish a measurement of the effect.

**To remember.** Let a prompt end where a token ends, and in English without a space at the end. A service that completes code, or text in languages without spaces or with long compounds, needs a method that repairs the end of the prompt.

Counting letters, a fault with a disputed cause

Many models fail to count the letter “r” in “strawberry”, and the usual explanation is that they receive tokens and not letters. The evidence supports this explanation only in part.

A controlled experiment by Cosma et al. supports it. They trained small models, with 10 million parameters in the basic version, not counting the embeddings [Cosma et al. 2025, Section 3.4 Training configuration], on constructed tasks with letters, such as removing every “r” from a sentence. The larger the vocabulary, the later in the training the models learned such tasks [Cosma et al. 2025, Section 4 Experiments & Results]. The authors describe tokenisation as the cause of the failure in counting letters, but their own tasks do not include counting [Cosma et al. 2025, Section 3.2 Experimental Setup, ‘Word-level and Character-level tasks’].

Fu et al. obtained evidence against it. They asked eight models to count the letters in 10,000 words and found almost no relation between the errors and the frequency of the word [Fu et al. 2024 (counting letters), 4.1. Frequency features]. The errors increased with the number of letters, and most of all with letters that occur more than once. For a letter that occurs twice, the share of errors was similar whether both occurrences were in one token or in two [Fu et al. 2024 (counting letters), 4.2. Count difficulty features]. The authors conclude that the models recognise the letters and fail to count them (Fu et al. 2024 (counting letters)).

The two results do not contradict each other, because one concerns the learning of small models and the other the counting of finished ones. The cause remains open.

**To remember.** Do not attribute an error to the tokeniser only because it concerns letters. Test it: give the same word with a space between the letters, and see whether the error remains.

## 5. What a vocabulary costs

**In short.** A tokeniser that puts more bytes into each token makes every document cheaper to train on, because the operations of training are counted per token. It does so with a larger vocabulary, which enlarges the input and output matrices of the model. With a vocabulary of 100,000 entries, the output matrix adds less than 2% to the operations of each token in a model of 32 billion parameters, and about a fifth in a model with one billion other parameters. The same tokeniser also needs very different numbers of tokens for the same content in different languages.

Lecture 1.1 counts about $6N$ operations for each training token of a model with $N$ parameters. A document therefore costs in proportion to the number of tokens into which the tokeniser cuts it.

### Bytes per token

The number of tokens of a text of $n_{\mathrm{byte}}$ bytes is $n_{\mathrm{byte}}/c$, so the training operations for it are about $6N\,n_{\mathrm{byte}}/c$. Raising $c$ lowers the cost of the same text in the same proportion. Liu et al. trained models with three SuperBPE tokenisers, which differ in the size at which the second stage begins. That of the strongest model reaches 6.09 bytes per token, against 4.46 for ordinary BPE with the same vocabulary of 200,000 [Liu et al. 2025b, Table 2] on their corpus. A document of 10,000 bytes then takes about 2,200 tokens with BPE and about 1,600 with SuperBPE, 27% fewer (the 33% of §2 belong to the variant that compresses best), and at the speed at which Olmo 3 32B was trained, 1,960 tokens per second on each GPU [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Training’], one GPU would spend 0.8 seconds on it instead of 1.1.

> **Calculation.** One document with two tokenisers: 10,000 ÷ 4.46 = 2,242 tokens; 10,000 ÷ 6.09 = 1,642 tokens; 1,642 ÷ 2,242 = 0.73, or 27% fewer; At 1,960 tokens a second on one GPU: 1.1 s against 0.8 s

The saving has a condition. It holds only if the model learns as much from each byte as before. A token that covers more bytes is also harder to predict, and whether the model trained on fewer, longer tokens is better or worse at equal cost can only be measured by training it (§6).

**To remember.** Estimate the saving of a tokeniser as the ratio of bytes per token on your own data, and treat it as a saving only after a trained model confirms that quality did not fall.

### The size of the vocabulary

The vocabulary appears in the model twice: in the embedding matrix at the input, with $V$ rows of width $h$, and in the output layer, which computes a score for each of the $V$ entries. Unless the two share their values, they hold $2Vh$ parameters. The input matrix is only looked up, whereas the output layer is a matrix product and costs about $6hV$ operations for each training token. The $6N$ of Lecture 1.1 does not contain these terms, so a larger vocabulary adds cost that the usual estimate omits.

Olmo 3 32B has a width of 5,120 [Olmo Team 2025 (Olmo 3), Table 33] and a vocabulary of about 100,000 [Ai2, Olmo 3 32B, configuration at step 1,000, ¶3], and its configuration describes the output layer as a separate part, which we read as two separate matrices. One matrix of $V \times h$ then holds about 510 million parameters, and two such matrices about 3% of the model. The output layer adds about 1.6% to the operations of each token.

> **Calculation.** Share of the vocabulary in Olmo 3 32B: One matrix: 100,000 × 5,120 = 512 million parameters; Two matrices: 1.02 billion, or 3.2% of 32 billion; Output layer: 6 × 512 million = 3.1 billion operations for each token; Rest of the model, 64 layers with 31.2 billion parameters: 6 × 31.2 billion = 187 billion, so the output layer adds 1.6%

In a small model the share is much larger. The same vocabulary in a model with one billion other parameters and a width of 2,048 adds about a fifth to the operations of each token. A larger vocabulary has a second cost that is not counted in operations. Its entries are rare, so many of them are seldom trained (box below).

> **Calculation.** The same vocabulary in a small model: Output layer: 100,000 × 2,048 = 205 million parameters; 205 million ÷ 1 billion other parameters = 20% more operations for each token

Rare tokens and very large vocabularies

The frequencies of tokens follow roughly Zipf’s law, so each entry added to a large vocabulary is rarer than the last. Rare entries receive few updates: in an experiment by Yu et al. on web text, 100M training tokens gave more than 100 updates to 97.6% of the entries of a 32K vocabulary, but only to 7.3% of those of a 2M vocabulary [Yu et al. 2025c, Section 3.2 Learning f-gram Embeddings with 𝓐 𝐟 ​ - ​ 𝐠𝐫𝐚𝐦 mathcalAmathrmftext-gram]. The same team trained GPT-2 models of 85 to 708 million parameters apart from the embeddings [Yu et al. 2025c, Appendix D Challenges of Scaling Vocabulary Size in Embedding Layers], with vocabularies from 32,000 to two million entries and found that the models became worse beyond 512K entries [Yu et al. 2025c, Section 1 Introduction]. An entry that was almost never trained can give an unpredictable output when a text contains it (§4). The vocabularies of the models named in §3 lie between about 100,000 and 200,000 entries.

**To remember.** Weigh the compression of a larger vocabulary against the entries that will hardly be trained. The larger the vocabulary, the more training tokens it takes until each entry has been seen often enough.

**To remember.** Count the vocabulary separately from the $6N$ of the model: about $2Vh$ parameters and $6hV$ operations for each token. With 100,000 entries, the output layer adds less than 2% to the operations of a model of 32 billion parameters and about a fifth to those of a model with one billion other parameters. With twice as many entries, both shares double.

### Differences between languages

A vocabulary learned mostly on English text cuts English into long tokens and other languages into short ones. Petrov et al. measured this on translations of the same text: in some cases, one language needs up to 15 times as many tokens as another [Petrov et al. 2023, Abstract]. They call the ratio of the token counts for the same content the *tokenisation premium*. The tokeniser of ChatGPT and GPT-4, cl100k, from which that of Olmo 3 is derived, needs about 1.6 times more tokens for Italian than English, 2.6 for Bulgarian, 3 for Arabic [Petrov et al. 2023, Section 1 Introduction]. Byte-level schemes do not remove the difference, because scripts need different numbers of characters for the same content, and UTF-8 different numbers of bytes for a character: the same text takes more than four times as many bytes in Burmese or Tibetan as in Chinese [Petrov et al. 2023, Section 1 Introduction].

The premium is paid three times: in the training operations for each document, in the amount of content that fits into a context of fixed length, and in the cost of each answer when the model is served. Teams that train for many languages therefore measure tokenisers language by language. The Apertus team, for example, compared four tokenisers on 55 languages and chose the one that treats the languages more evenly and has a smaller vocabulary [Apertus team 2025, Section 2.2 Tokenizer].

**To remember.** Measure bytes per token, or tokens for the same content, separately for every language and domain of the mixture, because an average over the mixture hides the languages that pay several times as much.

## 6. Comparing tokenisers

**In short.** To choose a tokeniser, one trains models with each candidate and compares them. The average loss per token cannot be used, because a tokeniser with short tokens makes each token easier to predict. Loss per byte of text corrects for the number of tokens, but two models that have learned nothing still receive different values, and its ranking of trained models can differ from that of the tasks. A fair comparison therefore keeps the training operations equal and decides on tasks, with repeated runs.

A tokeniser is judged by the model trained with it, but the usual measure of a language model, its loss, depends on the tokeniser itself.

### Loss per token and loss per byte

The training loss is the cross-entropy of each next token, the negative logarithm of the probability that the model gave to the token that actually followed. Averaged over tokens, it is not a fair measure, since each tokeniser divides the total loss of the same text by another number of tokens [Schaeffer and Koyejo 2026, Section 1 Introduction]. A tokeniser with many short tokens produces many easy predictions. In the extreme case of untrained models, the average loss per token ranks the model with the smallest vocabulary first, although none of the models has learned anything [Schaeffer and Koyejo 2026, Section 2 Myth \#1: Bits-Per-Byte Is Agnostic to the Tokenizer and/or the Vocabulary Size].

The standard correction divides the total loss of a text by its number of bytes, which belongs to the text and not to the tokeniser. Expressed in bits, this is the bits per byte:

$$
\mathrm{BPB} \;=\; \frac{\mathcal{L}}{n_{\mathrm{byte}}\,\ln 2} \;=\; \frac{n_{\mathrm{tok}}}{n_{\mathrm{byte}}}\times\frac{\mathcal{L}}{n_{\mathrm{tok}}\,\ln 2},
$$

where $\mathcal{L}$ is the total cross-entropy of the text in nats (computed with the natural logarithm), $n_{\mathrm{tok}}$ its number of tokens, and $\ln 2$ converts nats into bits. The second form shows the two factors: tokens per byte, which is $1/c$, and bits per token. Lower values are better.

**To remember.** Never compare loss per token between models with different tokenisers. Compare loss per byte, or scores on tasks.

### What loss per byte does not show

Schaeffer and Koyejo point out that the two factors of this product, tokens per byte and bits per token, do not offset each other [Schaeffer and Koyejo 2026, Abstract]. A model that has learned nothing gives every entry of the vocabulary the same probability and so pays $\log_2 V$ bits for each token. Its loss per byte is

$$
\mathrm{BPB}_{\mathrm{untrained}} \;=\; \frac{\log_2 V}{c}.
$$

This value depends only on the tokeniser. With the two tokenisers of §5, which share a vocabulary of 200,000 entries, an untrained model scores about 3.95 bits per byte with BPE and about 2.89 with SuperBPE. SuperBPE thus starts with an advantage of about one bit per byte before any learning, simply because each of its tokens covers more bytes. Schaeffer and Koyejo measured the same effect on their own English corpus and found that the two released tokenisers lie 0.88 bits per byte apart, although the corpus is the same and neither model is trained [Schaeffer and Koyejo 2026, Section 2 Myth \#1: Bits-Per-Byte Is Agnostic to the Tokenizer and/or the Vocabulary Size]. The two values differ presumably because the corpora differ, but both describe the same bias (Schaeffer and Koyejo 2026).

> **Calculation.** Loss per byte of two models that have learned nothing: Bits for each token: log₂ 200,000 = 17.61; Byte-pair encoding: 17.61 ÷ 4.46 = 3.95 bits per byte; SuperBPE: 17.61 ÷ 6.09 = 2.89 bits per byte; Difference: 1.06

A second difficulty concerns trained models. At the end of training, SuperBPE’s 8B model and its BPE baseline were almost equal in loss, at 0.7482 against 0.7465 [Liu et al. 2025b, Section 4.1 Language modeling] bits per byte, so the initial advantage of SuperBPE no longer showed. On tasks, however, SuperBPE scored four points higher. The authors traced the remaining difference in loss to three very common words that BPE predicts cheaply as separate tokens: without these three kinds of token, SuperBPE has the lower loss per byte [Liu et al. 2025b, Section 4.2 Loss distribution analysis, ‘Low-loss tokens’].

**To remember.** When loss per byte is compared between tokenisers, report the value of an untrained model, $\log_2 V / c$, beside it, because it shows how far the tokenisers differ before any learning. Do not rank trained models by loss per byte alone.

### A fair comparison

The comparison of Liu et al. shows the procedure that remains. They trained an 8B model with each tokeniser on the same corpus and kept the training operations equal: the model whose contexts contain fewer tokens is trained for more steps, until the totals match [Liu et al. 2025b, Section 3.1 Setup]. The model with SuperBPE scored on average 4.0 points higher than the BPE baseline over 30 tasks [Liu et al. 2025b, Abstract] and was better on 25 of them [Liu et al. 2025b, Section 3.2 Results on downstream tasks].

Equal operations do not mean equal data. The context of each sequence was held at about 18,300 bytes, so the model with shorter token sequences took more steps, 107,982 against 76,543 [Liu et al. 2025b, Table 2], and read about 41% more bytes in total. Part of its gain may therefore come from having read more text. The authors provide a control: a SuperBPE model of 11 billion parameters, trained with the same operations, read about as many bytes in training as the 8B model with BPE [Liu et al. 2025b, Section 3.1 Setup] and reached the same average score as the 8B SuperBPE model, 43.8 against 39.8 for BPE [Liu et al. 2025b, Table 5]. The additional data are therefore not the only possible source of the gain. Furthermore, the tokeniser that compressed best was not the best for the model: the highest compression does not necessarily make the best tokeniser for pretraining [Liu et al. 2025b, Section 2.3 Encoding efficiency]. The paper reports no repeated runs of a configuration.

> **Calculation.** Data read by the two models: Byte-pair encoding: 76,543 steps × 18,262 bytes for each sequence = 1.40 billion; SuperBPE: 107,982 × 18,268 = 1.97 billion; 1.97 ÷ 1.40 = 1.41, for each sequence of the batch

A comparison that is fair in the sense of this section consists of four elements: equal training operations, the amount of data read by each model, scores on the tasks for which the model is intended, and repeated runs to estimate the variation between runs (see Lecture 1.4). A study of smaller models, TokSuite, shows why the amount of data has to be stated. Its fourteen models use different published tokenisers and are otherwise identical [Altıntaş et al. 2026 (TokSuite), Abstract], with about one billion parameters each. They were trained on the same number of tokens, and therefore on different amounts of text, so four of them were trained again on the same text [Altıntaş et al. 2026 (TokSuite), G.2. Text-matched Models]. The authors conclude that the amount of text influences the scores on ordinary tasks but does not explain how much the models lose when the surface of a text is altered [Altıntaş et al. 2026 (TokSuite), 7. Discussion].

Two further proposals, Length-MAX and SupraTok, illustrate how a comparison can lack one of them (box below).

Length-MAX and SupraTok: two savings in tokens and how they were compared

Two proposals for vocabularies report large savings in tokens, and their comparisons of trained models each leave a question open. Length-MAX, by Dong and Su, encodes text with 14 to 18% fewer tokens than BPE at vocabularies of 10,000 to 50,000 entries [Dong and Su 2025, Abstract], and with 9.8% fewer at 100,000 [Dong and Su 2025, Section 4.1 Tokenization Efficiency, ‘Vocabulary scaling’]. Its authors trained GPT-2 models of 124 million to 1.3 billion parameters, five times each [Dong and Su 2025, Abstract], and also report scores on tasks, but they measure the saving in training by the steps needed to reach the same validation loss [Dong and Su 2025, Section 4.2 Training and Inference Cost, ‘Convergence speed’], without stating whether this loss is counted per token. SupraTok, by Tănase and Pelican, which also merges across spaces, needs 15.0% fewer tokens [Tănase and Pelican 2025, Section 4.5 Generation Latency Evaluation] than BPE at a vocabulary of 64,000 entries. Its comparison of trained models fixes the number of training tokens, so that the more compressive tokeniser reads more of the original text within the same budget [Tănase and Pelican 2025, Section 4.1 Experimental Methodology]. In both cases a part of the reported gain may be due to the measure or to additional data.

**To remember.** When a gain from fewer tokens is reported, ask whether the loss is counted per token or per byte, and whether both models read the same amount of text.

Three demands that no metric meets together

Schaeffer and Koyejo ask three things of a measure for pairs of a tokeniser and a model. With the tokeniser fixed, only the true distribution of the data should score best. Two pairs that give every text the same probability should score the same, however their tokenisers cut the text. And models that have learned nothing should score the same under every tokeniser. They prove that no metric can meet all three demands, so that “choosing a metric is choosing a research question” [Schaeffer and Koyejo 2026, Abstract]. Bits per byte satisfies the first two and gives up the third, which is the untrained gap of the previous subsection. It answers the question which pair of tokeniser and model encodes a text in fewer bits, and not the question which model has learned more.

**To remember.** State the question before choosing a measure for tokenisers, because no measure answers all of them.

**To remember.** Choose a tokeniser by training candidates at equal training operations, report how much data each model read, and decide on task scores from repeated runs. A single run, or a difference in loss alone, does not settle the choice.

#### Unigram-normalised loss (research level)

A second measure, used to fit scaling laws for the size of the vocabulary, subtracts what the tokeniser alone predicts: $\mathcal{L}_{u}$ is the model’s loss per token, reduced by the loss that the tokeniser’s unigram distribution alone would give [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results], where the unigram model predicts every token by its frequency and ignores the context. It inherits the dependence on the tokeniser, because $\mathcal{L}_{u}$, apart from the conversion to a value per token, is the amount by which the model’s bits per byte differ from those of its unigram model [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results, ‘Unig…].

Tao et al. chose this measure because, as they write, a model with a larger vocabulary has a higher loss per token without being worse [Tao et al. 2024, Section 2.2 Scaling law with vocabulary]. They trained models of 33 million to 3 billion parameters [Tao et al. 2024, Abstract] and concluded that larger models require larger vocabularies. For a model of the size of Llama 2 70B they predicted at least 216,000 entries instead of 32,000 [Tao et al. 2024, Abstract]. They also tested the prediction on models with about 3 billion parameters at equal training operations. With the predicted vocabulary, the average score on seven tasks rose at each of three budgets, by 0.6 points at the middle budget (from 47.9 to 48.5 [Tao et al. 2024, Table 2]) and by up to 1.3 points at the largest (from 50.3 to 51.6 [Tao et al. 2024, Table 3]).

> **Calculation.** Average scores of Tao et al. on seven tasks: Small budget: 43.9 − 43.2 = 0.7 points, with 24,000 entries; Middle budget: 48.5 − 47.9 = 0.6 points, with 35,000 entries; Large budget: 51.6 − 50.3 = 1.3 points, with 43,000 entries

Tao et al. supported the measure by its correlation with loss per character across their runs. Schaeffer and Koyejo re-analysed the runs and found that the reported correlation of 0.989 with bits per byte is produced by a confounder, and that only 0.057 remains once this is corrected [Schaeffer and Koyejo 2026, Abstract]: the size of the model lowers both measures together, and within each size the correlation ranges from −0.61 to +0.48 [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results, ‘The…].

They also examined how the 35,000 entries tested at the middle budget were obtained. This value was not observed directly. It is the lowest point of a curve fitted to the losses of many runs, and near this point the curve is almost flat. In the released code for the fit they found an error of units. Once it was corrected, the optimum at the middle budget moved from 35,000 to about 20,000 entries [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law]. Fits that place it anywhere from 10,000 to 64,000 [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law] describe the runs nearly as well, although the corrected procedure itself selected a value below 32,000 in every check [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law]. The dispute does not simply favour small vocabularies, however. Loss per character, measured on the same runs, was lowest at the largest vocabulary that was trained, about 96,000 entries, for every size of model compared [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results, ‘The…]. This is only the best of the sizes tested, and loss per character itself depends on the tokeniser, so the result does not show that the largest vocabulary is the best.

The re-analysis also doubts the scores on tasks at the middle budget. Each vocabulary was tested with a single trained model [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law], by the critics’ reading of the stated spread no gain on a single task exceeded the standard error of a difference, calculated as if the two models had answered different questions [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law], and the fitted law itself predicts almost the same loss for both models [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results, ‘The…]. The critics add that this is not the right test, because both models answered the same questions, and that the data for a better one were not released (Schaeffer and Koyejo 2026). We found no discussion of the smallest and the largest budget in the re-analysis. There, too, the average rose, and Tao et al. report no repeated runs. All these scores compare vocabularies of 24,000 to 43,000 entries with one of 32,000 and say nothing about models of 70 billion parameters.

**To remember.** Do not derive the size of a vocabulary from the unigram-normalised loss alone, because its optimum depends on the fit and the measure itself still depends on the tokeniser.

## 7. Models without a fixed vocabulary

**In short.** Instead of a fixed vocabulary, a model can read raw bytes and group them itself into pieces of varying length. The large part of the model then runs once for each piece. Two such designs match ordinary models, one at up to 8 billion parameters and the other at somewhat more than one billion, with pieces of 4.5 to 5 bytes, close to a good tokeniser. They move work from the tokeniser into the model, and in one design into the data loader, the program that supplies the training with data.

Several difficulties of the previous sections stem from the fixed vocabulary: its rare entries, the short pieces into which it cuts whatever its sample neglected, the borders that a prompt can violate, and the bias it introduces into comparisons. A model that reads bytes avoids the vocabulary, but a text has four to five times as many bytes as tokens, so a model that ran its full width on every byte would cost four to five times as much. The designs that have been tested at scale therefore group bytes into variable pieces and run the large part of the model once for each piece.

The Byte Latent Transformer (BLT) groups bytes into patches of varying size, on which most of the computation is done [Pagnoni et al. 2024, Abstract]. A small byte-level language model estimates how predictable the next byte is, and a new patch begins where it becomes unpredictable. Since the large model dominates the cost, the cost depends above all on the average size of the patches [Pagnoni et al. 2024, Section 2 Patching: From Individual Bytes to Groups of Bytes], so the patch size plays the role that bytes per token play for a tokeniser. In a scaling study with equal training operations up to 8B parameters, BLT models were able to match tokenised models such as Llama 3, up to 8B parameters and 4T bytes [Pagnoni et al. 2024, Section 10 Conclusion]. At 8B parameters, the version that did so on tasks had patches of about 4.5 bytes, like the tokens of Llama 3 [Pagnoni et al. 2024, Section 5.2 Beyond Compute Optimal Task Evaluations, ‘Coding related generation tasks’], whereas another version, with patches of 6 bytes, was behind on most tasks [Pagnoni et al. 2024, Section 5.2 Beyond Compute Optimal Task Evaluations, ‘Coding related generation tasks’]. H-Net learns the boundaries together with the rest of the network. In training on 100 billion tokens of web text [Hwang et al. 2025b, Section 3 Experiments, ‘Experimental Setup’], above 1B parameters, a version that reads bytes equals a strong Transformer with BPE in perplexity and on tasks [Hwang et al. 2025b, Section 1 Introduction, ‘Signal Propagation’] (perplexity is the exponential of the average loss, which the paper measures per byte, so that models with different inputs can be compared [Hwang et al. 2025b, Section 3 Experiments, ‘Experimental Setup’]), with pieces of 4.5 to 5 bytes [Hwang et al. 2025b, Section 1 Introduction, ‘Signal Propagation’]. A further proposal learns the boundaries by a method from reinforcement learning and has been tested at the scale of 100 million parameters [Dauncey et al. 2026, Abstract].

The two larger designs differ in how they affect the data loader (see Lecture 2.5 §4). H-Net places the grouping inside the model, so its loader delivers bytes and nothing else changes. BLT places the small model that finds the boundaries in the input path: the boundaries are found by a light preprocessing step while the data are loaded [Pagnoni et al. 2024, Section 2.3 Entropy Patching: Using Next-Byte Entropies from a Small Byte LM]. In the paper’s experiments this model is a transformer with 100M parameters [Pagnoni et al. 2024, Section 4.2 Entropy Model], which the loader runs on every byte. The frontier models whose reports were read for this lecture all use a fixed vocabulary (§3). The authors of BLT note that their implementations may still need more wall-clock time than tokenised models [Pagnoni et al. 2024, Section 9 Limitations and Future Work].

**To remember.** Treat models that group bytes themselves as promising: one design has been tested up to 8 billion parameters, and no test beyond that size was found in the texts read. If one is adopted, budget the model that finds boundaries as part of the loader’s work, or place it inside the model.

## 8. Summary

**In short.** A tokeniser for text divides it into entries of a fixed vocabulary, which is learned by joining frequent pairs in a sample. Its splitting rules, its merges, and its special tokens belong to the model and stay the same in every stage. It determines the training cost of every document, causes some of the faults of a model, and can be judged only by training models with it, at equal operations and on tasks.

- **Units.** Words give short sequences and leave some text unknown, and bytes leave nothing unknown and give the longest sequences. Subwords built from bytes are the usual compromise (§1).
- **Learning.** The text is split first, and then the most frequent pair is joined again and again. The splitting rules, the rule for ties, and the sample determine the result. If the text is split at spaces, no token is longer than a word (§2).
- **Encoding and decoding.** Merges are applied in the order in which they were learned. Text survives the round trip if the smallest units are bytes and it is not normalised, whereas a list of tokens need not. Text from outside must never become a special token. A mismatch between two stages changes the token identifiers without an error (§3).
- **Faults.** Look at the tokens first when a model fails on a rare word, on long numbers, or at the end of an unfinished prompt (§4).
- **Cost.** The training operations of a document scale with $1/c$. The vocabulary adds $2Vh$ parameters and $6hV$ operations for each token. With 100,000 entries, the latter add less than 2% in a model of 32 billion parameters and about a fifth in a model with one billion other parameters. Measure bytes per token for every language (§5).
- **Comparison.** Do not compare loss per token between tokenisers. Report loss per byte with its untrained value $\log_2 V/c$, train at equal operations, state the data read, and decide on tasks with repeated runs (§6).
- **Bytes as input.** Models that group bytes themselves have matched tokenised models, in one design up to 8B parameters, and move work into the model or the loader (§7).

## 9. Open questions

**In short.** It is not settled which measure predicts the value of a tokeniser at the largest scales, how numbers are best divided, how much a model loses through tokens that it hardly saw, or whether models that read bytes will replace tokenisers.

- **A measure for tokenisers.** Every measure of §6 answers a different question. Which one predicts quality on tasks at frontier scale is open, and the largest controlled comparison read here covers models of 8 and 11 billion parameters.
- **Size of the vocabulary.** Whether the best vocabulary grows with the size of the model is unresolved since the re-analysis of the fits that suggested it.
- **Numbers.** No study read here trained the same model with two ways of grouping digits. The measured effect comes from prompts to finished models.
- **Spelling and counting.** Whether errors with letters are caused by the tokens or by the counting is disputed (§4).
- **Division at random.** Training on several divisions of the same text could make a model less sensitive to the end of a prompt. DeepSeek-V3 used a limited form of it, but no measurement of the effect was found.
- **Bytes as input.** Models that group bytes themselves have been tested up to 8 billion parameters, and the authors of the Byte Latent Transformer, the design tested at that size, state that their implementation may not yet match tokenised models in time, as opposed to operations.

## 10. Check yourself

**Explain**

1.  Why did vocabularies of whole words give way to subwords with bytes as their smallest units?
2.  Why can byte-pair encoding on text that was first split at spaces not exceed the average length of a word with its space, and how does SuperBPE pass this limit?
3.  Why does the average loss per token favour small vocabularies when untrained models are compared, and why does loss per byte not remove the bias completely?
4.  (Research) A study fits a curve to the losses of many models and reports that a vocabulary of 35,000 entries is the best. How can the fit itself have produced this value?

**Estimate**

5.  A constructed training text consists of “␣set” four times, “␣sets” twice, “␣reset” three times, and “␣rest” twice. Find the first four merges. If two pairs are equally frequent, take the one that is later in alphabetical order, where the space stands before all letters. How is the new word “␣resets” then divided? A second program takes the earlier pair instead. Which first merge does it learn, and why can two correct programs therefore produce different tokenisers?
6.  A tokeniser reaches 4 bytes per token on your corpus of 12 GB, and another reaches 5. How many tokens does the corpus have with each, and how many bytes fit into a context of 8,192 tokens?
7.  A model with 7 billion parameters, not counting the vocabulary, has a width of 4,096 and a vocabulary of 150,000 entries, with separate input and output matrices. How many parameters do the two matrices hold, and what share of the operations of each token does the output layer add?
8.  An untrained model has a vocabulary of 50,000 entries and a tokeniser with 3.9 bytes per token. Another has 200,000 entries and 4.6 bytes per token. What loss per byte does each score, and what does the difference say?

**Diagnose**

9.  A fine-tuned model performs much worse than its base model on texts with numbers and line breaks, and no error was reported. Which component do you check first, how do you check it, and why was no error reported?
10. A service completes program code. It works well after most names, but when a request ends with `main(` it often inserts a space or a wrong sign. In a chat with the same model this does not happen. What do you suspect, and how do you test it?
11. A team trains a new model on medical texts with the vocabulary of an older model for web pages. One harmless product name makes the model produce unrelated text. What do you examine?

**Decide**

12. Two models of the same size were trained on the same number of tokens. The tokeniser of model A has 4 bytes per token and that of model B has 5. Model B scores one point higher on your tasks and has a higher loss per token. Each was trained once. Do you adopt the tokeniser of B?
13. (Research) You plan a model with 30 billion parameters. Suppose that a paper derives from models of up to 3 billion that 200,000 entries would be the best size of the vocabulary, and that it names one trained model for each size. Do you use this value?

Answers

1.  The number of words has no limit, so a list of words always leaves some text unknown, and that text is lost. Subwords give frequent words an entry of their own and compose rare ones from pieces. With the 256 bytes in the vocabulary, any text can be written, although unusual text needs more tokens (§1).
2.  The text is split at spaces before counting, and merges cannot cross these boundaries, so the longest possible token is a whole word with its leading space. SuperBPE continues training without the split, so frequent phrases such as “␣of the” become single tokens (§2).
3.  An untrained model pays $\log V$ for each token, which is smallest for a small vocabulary, and the average over tokens does not account for the number of tokens per text. Dividing by bytes removes that, but the untrained value $\log_2 V / c$ still depends on the tokeniser (§6).
4.  The best value is the lowest point of a fitted curve, and nobody observed it. If the curve is almost flat near this point, very different values describe the runs nearly as well, and a small change in the method, such as an error of units, moves the optimum far. The measure that was fitted also matters, because loss per token, unigram-normalised loss, and loss per byte favour different sizes. Ask for the range of values that fit almost equally well (§6, Research).
5.  “s” with “e” and “e” with “t” both occur 4 + 2 + 3 = 9 times, and the rule selects “s” with “e”. Then “se” with “t” occurs 9 times. The space with “set” occurs 4 + 2 = 6 times. “r” with “e” occurs 3 + 2 = 5 times, as does the space with “r”, and the rule selects “re”. The word “␣resets” becomes ␣, re, set, s. The second program joins “e” and “t” first, because “e” comes before “s”. Both programs join a most frequent pair at every step, and the method does not say what to do when two pairs are equal, so both are correct and their vocabularies differ (§2, §3).
6.  3 billion and 2.4 billion tokens. The context holds about 33,000 or 41,000 bytes (§5).
7.  $2 \times 150{,}000 \times 4{,}096 = 1.23$ billion parameters, about 15% of the total of 8.23 billion. The output matrix alone has 0.61 billion parameters. Its operations are $6hV$ against $6N$, so it adds $0.61/7 \approx 9\%$ to the operations of each token (§5).
8.  $\log_2 50{,}000 / 3.9 = 15.6/3.9 = 4.00$ and $\log_2 200{,}000 / 4.6 = 17.6/4.6 = 3.83$ bits per byte. Neither model has learned anything. The difference of about 0.17 comes from the tokenisers alone (§6).
9.  The tokeniser and its rules for splitting text. Encode a few such texts with the tokeniser of the base model and with that of the fine-tuning, and compare the identifiers. No error was reported because every division consists of valid identifiers, only not of those with which the model was trained (§3).
10. The prompt probably ends inside a token, because `():` or a similar sequence is one entry of the vocabulary. Encode the prompt alone and together with the expected continuation, and see whether the border of the prompt is also a border between tokens. Then shorten the prompt by one token and compare the answers. In the chat, special tokens separate the message from the answer (§4).
11. Whether the name, or a part of it, is an entry of the vocabulary that the medical corpus hardly contains. Display the tokens of the prompt, count each of them in the training data, and ask the model to repeat them (§4).
12. Not yet. For models of the same size, equal numbers of tokens mean about equal training operations, if the vocabularies are equally large. Within these operations, however, model B has read 25% more text, so a part of its gain may come from the data, which helps in the main run only if enough text is available. The higher loss per token says nothing, because the tokens of B are longer. Repeat each run to see how far the scores vary, state the operations with the output layer included and the amount of text that each model read, and train a further model with the tokeniser of A on as much text as B read (§5, §6).
13. Not without a test. The value was extended from models a tenth of the size, it depends on the fit and on the measure, and a single model for each size does not show how far the scores vary. Use it as one candidate: train smaller models with it and with an existing vocabulary, at equal training operations and with repeated runs, on your own mixture, and decide on tasks. Count also the parameters and operations that the larger vocabulary adds (§5, §6, Research).

## 11. Limits of the evidence

**In short.** The comparisons of tokenisers come from models of at most 11 billion parameters, mostly without repeated runs. The faults of §4 were measured on published models, mostly through prompts, and not by training the same model with two tokenisers.

The conclusions of this lecture rest on three kinds of evidence, each with its own limit.

- **The method.** The example of §1 to §4 was constructed for this lecture, and every value in it can be checked by hand. It shows how the method works and not how often an effect occurs. The rules for splitting text are published. We applied them with our own version of the patterns, because the library for which they were written was not available, and we do not show the token numbers of any real vocabulary, because the lists themselves were not among the texts read.
- **Faults.** The number of hardly trained tokens, the effect of the grouping of digits, and the effect of an unfinished token were measured on finished models. These differ in more than their tokenisers. The tests with digits concern models of one company from 2023, and the tests with unfinished tokens a task of repeating a sentence.
- **Comparisons.** The largest controlled comparison read here trains four models of 8 billion parameters and one of 11 billion, and reports no repeated runs. The reports of frontier models state their choice of tokeniser in a sentence and give no comparison.

The descriptions of encoding, decoding, and vocabularies, where no source is marked, are common knowledge of the field. The costs of a vocabulary and the time to encode a corpus are our own estimates from published figures and stated assumptions. We found no measurement of one tokeniser on prose, code, and mathematics in the texts read, so the lecture says only that the number of bytes per token differs between them.

**To remember.** Treat a difference between tokenisers from a single run of a small model as a hint, and repeat the comparison on your own data before changing a large run.

Table of evidence

The principal measured results of the lecture, with their setting and source.

| Result                                                                                                     | Setting                                                                                        | Source                                           |
|:-----------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|:-------------------------------------------------|
| SuperBPE: up to 33% fewer tokens at a vocabulary of 200,000, 27% with the tokeniser of the strongest model | English corpora                                                                                | Liu et al. (Liu et al. 2025b)                    |
| SuperBPE: +4.0 points on 30 tasks, 25 of 30 won                                                            | 8B, equal training operations, no repeated runs reported                                       | Liu et al. (Liu et al. 2025b)                    |
| Tokenisation premium: up to 15 times, 1.6 for Italian, 3 for Arabic                                        | translations of the same text                                                                  | Petrov et al. (Petrov et al. 2023)               |
| Untrained gap of 0.88 bits per byte between BPE and SuperBPE                                               | vocabulary of 200,000, English corpus                                                          | Schaeffer and Koyejo (Schaeffer and Koyejo 2026) |
| BLT and H-Net match tokenised models                                                                       | up to 8B and above 1B parameters                                                               | (Pagnoni et al. 2024) (Hwang et al. 2025b)       |
| Hardly trained tokens in every tested model, typically 0.1 to 1% of the vocabulary                         | published models of 2019 to 2024, tested by the authors                                        | Land and Bartolo (Land and Bartolo 2024)         |
| Correct sums: 75.6% against 97.8% with commas                                                              | GPT-3.5 of March 2023, numbers of 7 to 9 digits, 8 solved examples in the prompt               | Singh and Strouse (Singh and Strouse 2024)       |
| Correct continuation: 15% against 94%                                                                      | Qwen3-32B, Chinese, prompt ends inside a token or at its end                                   | Xu et al. (Xu et al. 2026)                       |
| Larger vocabulary, later learning of tasks with letters                                                    | models of about 10M parameters, constructed tasks without counting                             | Cosma et al. (Cosma et al. 2025)                 |
| Errors in counting letters hardly related to the frequency of the word                                     | eight models, 10,000 words                                                                     | Fu et al. (Fu et al. 2024 (counting letters))    |
| Predicted vocabulary: +0.6 to +1.3 points on average                                                       | about 3B parameters, seven tasks, equal training operations, no repeated runs reported         | Tao et al. (Tao et al. 2024)                     |
| Speed of encoding: 11.2 and 1.84 MiB a second on each core                                                 | English Wikipedia, all articles joined into one text, two programs with different vocabularies | Jiang and Gong (Jiang and Gong 2026)             |

## Further reading

- Sennrich, Haddow, and Birch (2015), §3: the original description of byte-pair encoding for words, with a short program (Sennrich et al. 2015).
- Radford et al., *GPT-2* (2019), §2.2: why the merges start from bytes and why the text is split first (Radford et al. 2019 (GPT-2)).
- Land and Bartolo, *Fishing for Magikarp* (2024): how to find tokens that a model hardly saw (Land and Bartolo 2024).
- Liu et al., *SuperBPE* (2025): tokens across word boundaries, and a comparison at equal training operations (Liu et al. 2025b).
- Schaeffer and Koyejo (2026): why no measure compares tokenisers neutrally (Schaeffer and Koyejo 2026).
- Hugging Face, *The Smol Training Playbook* (2025): choosing a tokeniser for a real run (Hugging Face, Smol Training Playbook).

## References

- Ai2, Olmo 3 32B, configuration at step 1,000. huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step1000/config.json. https://huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step1000/config.json
- allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-of. allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-official.txt. https://github.com/allenai/Olmo-core/blob/main/src/olmo_core/data/mixes/OLMo-mix-0925-official.txt
- Altıntaş et al. 2026 (TokSuite). TokSuite: Measuring the Impact of Tokenizer Choice on Language Model Behavior. https://raw.githubusercontent.com/mlresearch/v306/main/assets/altintas26a/altintas26a.pdf
- Apertus team 2025. Apertus: Democratizing Open and Compliant LLMs for Global Language Environments. https://arxiv.org/abs/2509.14233
- Bostrom and Durrett 2020. Byte Pair Encoding is Suboptimal for Language Model Pretraining. https://arxiv.org/abs/2004.03720
- Chen et al. 2026i. The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence. https://arxiv.org/abs/2605.26494
- Cosma et al. 2025. The Strawberry Problem: Emergence of Character-level Understanding in Tokenized Language Models. https://arxiv.org/abs/2505.14172
- Dauncey et al. 2026. You Can Learn Tokenization End-to-End with Reinforcement Learning. https://raw.githubusercontent.com/mlresearch/v306/main/assets/dauncey26a/dauncey26a.pdf
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- Dong and Su 2025. Length-MAX Tokenizer for Language Models. https://arxiv.org/abs/2511.20849
- Fu et al. 2024 (counting letters). Why Do Large Language Models (LLMs) Struggle to Count Letters?. https://arxiv.org/abs/2412.18626
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Hwang et al. 2025b. Dynamic Chunking for End-to-End Hierarchical Sequence Modeling. https://arxiv.org/abs/2507.07955
- Jiang and Gong 2026. Incremental BPE Tokenization. https://arxiv.org/abs/2605.30813
- Kudo 2018. Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates. https://arxiv.org/abs/1804.10959
- Kudo and Richardson 2018. SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. https://arxiv.org/abs/1808.06226
- Land and Bartolo 2024. Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models. https://arxiv.org/abs/2405.05417
- Liu et al. 2025b. SuperBPE: Space Travel for Language Models. https://arxiv.org/abs/2503.13423
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- OLMo et al. 2024. 2 OLMo 2 Furious. https://arxiv.org/abs/2501.00656
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- openai/gpt-2: src/encoder.py. openai/gpt-2: src/encoder.py. https://github.com/openai/gpt-2/blob/master/src/encoder.py
- openai/tiktoken: tiktoken_ext/openai_public.py. openai/tiktoken: tiktoken_ext/openai_public.py. https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py
- Pagnoni et al. 2024. Byte Latent Transformer: Patches Scale Better Than Tokens. https://arxiv.org/abs/2412.09871
- Petrov et al. 2023. Language Model Tokenizers Introduce Unfairness Between Languages. https://arxiv.org/abs/2305.15425
- Radford et al. 2019 (GPT-2). Language Models are Unsupervised Multitask Learners. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- RFC 3629 (Yergeau 2003). UTF-8, a transformation format of ISO 10646. https://www.rfc-editor.org/rfc/rfc3629.html
- Schaeffer and Koyejo 2026. Tokenizer Myths and Where To Find Them. https://arxiv.org/abs/2611.04215
- Sennrich et al. 2015. Neural Machine Translation of Rare Words with Subword Units. https://arxiv.org/abs/1508.07909
- Singh and Strouse 2024. Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs. https://arxiv.org/abs/2402.14903
- Tao et al. 2024. Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies. https://arxiv.org/abs/2407.13623
- Tănase and Pelican 2025. SupraTok: Cross-Boundary Tokenization for Enhanced Language Model Performance. https://arxiv.org/abs/2508.11857
- Xu et al. 2026. Are you going to finish that? A Practical Study of the Partial Token Problem. https://arxiv.org/abs/2601.23223
- Yu et al. 2025c. Scaling Embedding Layers in Language Models. https://arxiv.org/abs/2502.01637
