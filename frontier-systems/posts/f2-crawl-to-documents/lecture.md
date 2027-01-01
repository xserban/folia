# From web crawl to documents

Source: https://xserban.github.io/folia/frontier-systems/posts/f2-crawl-to-documents/ · Version 0.24 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Penedo et al. 2024, Section 3.2 Text extraction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows web pages and PDFs from the crawl to the documents that a model is trained on, and shows what each step costs on billions of pages. This lecture builds on 0.1 and on the count of training operations in 1.1. Lectures 2.2 to 2.5 continue it.*

## Introduction

**In short.** Most of the data that a language model reads in pretraining comes from web pages and documents that were not written for this purpose. This lecture follows them from the crawl to the documents that are retained: how the main text is extracted from a page or a PDF, which filters and classifiers select documents, what these steps cost on billions of pages, and how strict a filter may be before the training run has too little data left.

A large language model learns from the data it reads in pretraining, and nearly all of these data are collected rather than written for the model. The largest part consists of web pages, and further parts of PDFs, code, and books. A crawl of the web holds hundreds of billions of pages, many of which are menus, adverts, lists of products, copies of other pages, or text in a language that the model is not intended to learn. In the pipelines described here, a few percent of the pages or fewer survive the preparation.

The preparation matters for two reasons. First, the model never sees a page that has been removed, so every step also determines what the model can learn. Second, the steps run on the whole crawl, so that a step which takes a millisecond per page requires tens of thousands of hours of machine time in total. The preparation therefore has to be cheap, and its results have to be verified by counts, samples, and trained models, because no team can read billions of pages.

This lecture covers the steps from the raw crawl to a set of *documents*, each a piece of clean text in an identified language that has passed the filters. Lecture 2.2 treats deduplication, the removal of repeated documents. Lecture 2.3 determines how often each kind of document is read in training, Lecture 2.4 divides the documents into tokens, and Lecture 2.5 arranges these in batches.

**Running example.** Olmo 3, a family of open models published by the Allen Institute for AI in 2025, is the example of Lecture 0.1 and of this one. Its report describes every step from the crawl to the final mixture, gives the number of documents after each step, and states the cost of one large step (Olmo Team 2025 (Olmo 3)). Its web data are taken from 104 snapshots of Common Crawl, and further data from PDFs, code, and a few smaller sources.

**Outline.** The background section defines the terms and explains how a filter is evaluated. §1 describes the pipeline as a whole, with the counts of Olmo 3. §2 treats the sources, §3 the extraction of text from web pages and PDFs, §4 heuristic filters, and §5 quality classifiers. §6 examines how strict a filter may be, and §7 estimates the cost of processing billions of pages and describes how such a job is run.

**To remember.** Every step of the preparation determines which data the model never sees. Evaluate each step by what it removes as well as by what it retains.

## Background: pages, documents, and filters

**In short.** A crawl stores web pages as raw HTML. A document is the text extracted from one page or file. Counts are given in documents or in tokens, and a token is roughly three quarters of an English word. Whether a filter helps is determined by training small models on the data with and without it and comparing their scores. Differences of about one point between such models can be due to chance.

Before the steps of the preparation can be compared, the objects they process and the measure by which they are evaluated have to be defined. Readers who have built a training corpus can go on to §1.

### Pages, documents, and tokens

A web crawler is a program that fetches pages and follows their links. Common Crawl, a non-profit organisation, publishes a new crawl several times a year as a *snapshot*, and most open pipelines start from these. Each snapshot is available in two forms. WARC files (Web ARChive format) hold what the crawler received, the whole HTML of each page and metadata of the request, whereas WET files (WARC Encapsulated Text) hold only extracted text [Penedo et al. 2024, Section 3.2 Text extraction]. HTML is the markup that a browser renders as the visible page, and WARC files preserve it unchanged.

A *document* is the text that a pipeline extracts from one page or one file. Pipelines count their data in documents and in tokens, the units a model reads. The number of tokens in a text depends on the tokeniser, the program that divides text into tokens (see Lecture 2.4 §5), so token counts from two reports are only approximately comparable. The size of a corpus also changes at every step of the pipeline, and a count is therefore meaningful only together with the step after which it was made.

**To remember.** Before comparing two counts of data, establish after which step and with which tokeniser each was made.

### How a filter is evaluated

A filter cannot be evaluated by reading its output, because only a tiny part of it can be read, and because the pages that a reader prefers are not always the ones that improve a model. Teams therefore perform a data ablation: they train the same small model with the same settings on the data with and without the filter, and compare the two models on a set of benchmarks.

DataComp-LM (DCLM), a large controlled study of such choices, supplies many of the comparisons in this lecture. It names its experiments by the size of the model and the length of the run, which is 20 tokens for each parameter, multiplied by a factor called the Chinchilla multiplier [Li et al. 2024a, Competition scales: Supporting participants with different compute constraints]. The model “1B-1x” has about 1.44 billion parameters and reads 28.8 billion tokens, and “7B-2x” has 7 billion parameters and twice the standard number of tokens (Li et al. 2024a). The main metric, *Core*, averages 22 benchmarks on a scale on which random guessing scores 0 and a perfect model 100. *Core_V2*, used by other authors, is another version of this average, so scores on the two scales must not be compared with each other.

Two such models also differ by chance, because the initial weights and the order of the data are random. When Li et al. trained the same 1B-1x models three times, the Core_V2 scores for two methods of extraction were $28.3\pm 0.7$ and $28.6\pm 1.0$ [Li et al. 2026a, Section 3.2 Results], where the second number is the standard deviation over the runs. The difference between two single runs then has a standard deviation of about 1.2 points. A gain of one point in one run each is therefore not sufficient evidence. The DCLM paper gives no variation between runs for Core, for which this lecture assumes a similar one. Lecture 1.4 §7 explains how many repeated runs a comparison requires.

> **Calculation.** Standard deviation of a difference: Standard deviations of the two extractors over three runs: 0.7 and 1.0 points; √(0.7² + 1.0²) = 1.2 points

**To remember.** Evaluate a filter by a model trained on its output, and compare the gain with the variation between repeated runs.

## 1. The pipeline

**In short.** The preparation is a pipeline of steps, each operating on what the previous step retained. Cheap steps that remove much usually come first, and expensive ones last. In Olmo 3, heuristic filters and the choice of language retained 15% of 253 billion web pages, deduplication retained a quarter of those, and about 4% of the pages were left. The open projects take the same steps, sometimes in another order, and differ mainly in how much they retain.

Because each step processes only the documents that the previous step has retained, the order of the steps determines how much work each of them has to do, and the counts between the steps show where data were lost. This section introduces the steps and then follows one pipeline with its published counts.

### The steps and their order

A pipeline for web data has six kinds of step. For a single document they follow one another in time. Different parts of the crawl pass through them simultaneously, however, so the steps overlap for the crawl as a whole. Deduplication across the corpus is an exception, because it compares all documents with one another.

1.  *Collection.* Fetch pages, or take them from a crawl such as Common Crawl (§2).
2.  *Extraction.* Extract the main text from the HTML of each page, or from a PDF (§3).
3.  *Heuristic filtering.* Apply simple rules that remove pages from blocked addresses, pages in other languages, and pages whose form indicates low quality: too short, too many symbols, or the same line repeated many times (§4).
4.  *Deduplication.* Remove exact copies and near-duplicates of documents, and long repeated passages (see Lecture 2.2).
5.  *Quality classification.* Assign each document a score with a trained classifier, and select or sort the documents by it (§5).
6.  *Mixing.* Determine how many tokens of each source and quality tier the training run reads (§6, and Lecture 2.3).

The order usually follows the cost of a step per document. A survey of such methods finds that cheap filters that discard large amounts of data usually come early, and specialised ones, often more expensive, follow later [Albalak et al. 2024, Section 3.9 Current Best Practices and Landscape For Data Selection, ‘3.9.1 Best Practice…]. A rule that counts characters costs almost nothing and removes much, so it is applied to every page, whereas a neural classifier is far more expensive per document and is applied only to what the rules retained. Deduplication often precedes the quality score, because the score would otherwise be computed several times for the same text.

This order is a rule of thumb. Beam, a model of 2026, removes near-duplicates before it applies its heuristic filters, and for MAI-Thinking-1 Microsoft applied a quality model before them: the 70% of the English documents with the lowest scores were discarded before rules modelled on Gopher’s were applied [MAI-Thinking-1: Building a Hill-Climbing Machine, B.1 Web HTML] (§4).

**To remember.** Begin with cheap steps that remove much, so that the expensive steps process only a small part of the crawl.

### Olmo 3 from crawl to documents

The web data of Olmo 3 show how much each step removes. The team extracted the text of 104 snapshots of Common Crawl, up to the end of 2024, which gave 252.6 billion documents to start from [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘A.2.1 CommonCrawl’]. Heuristic filters and the choice of English left 38.7 billion. Exact deduplication left 12.7 billion, and the removal of near-duplicates 9.8 billion. The last step, which cut out long passages that occur more than once, left 9.7 billion (Olmo Team 2025 (Olmo 3)). This step removes 14% of text bytes [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Deduplication’], but few whole documents. About 4% of all pages remained. Figure 1 shows the counts.

> **Calculation.** What is left of Olmo 3’s web pages: After heuristic filters and language: 38.7 ÷ 252.6 = 15%; After deduplication: 9.7 ÷ 38.7 = 25%; Of the whole: 9.7 ÷ 252.6 = 3.8%

The remaining 9.7 billion documents were not filtered further but sorted. A topic classifier assigned each to one of 24 topics, and a quality classifier to one of 20 quality tiers within its topic. The result is a pool of 8 trillion labelled tokens, grouped into *buckets* by topic and quality [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Final web data pool’]. Only in the last step, the mixing, did the team determine how much of each bucket the run would read (§6). The 4% is therefore the share from which the run could choose, and not the share that it read.

**Figure 1.** Documents left after each step of a web pipeline. In Olmo 3, heuristic filters and the choice of language remove most of the pages, and deduplication removes three quarters of the rest: 9.7 of 252.6 billion pages are left, about 4%. *Try:* switch to Beam, whose count begins later, after exact copies and pages in other languages were taken out, and is given in tokens. *Simplified:* each step is drawn as one bar, although it contains several operations. The last step of Olmo 3 removed 14% of the text, which a count of documents hardly shows.

The counts between the steps are more informative than the final share, because they identify the step that caused a loss. In Olmo 3 the filters on the length of a document removed the most, 103.4B documents (40.42% of the pool) [Olmo Team 2025 (Olmo 3), Table 36], whereas the language filter, which ran after most of the others, removed only a further 2.4% [Olmo Team 2025 (Olmo 3), Table 36]. These are shares of documents, and not of text. Since the filters on length remove both very short and very long documents, the loss of text can be determined only if tokens are counted as well.

**To remember.** Record the number of documents and of tokens after each step. The final share alone does not show where data were lost.

Four open pipelines compared step by step

The table compares four open pipelines of 2024 and 2025, with entries from their papers (Penedo et al. 2024) (Li et al. 2024a) (Su et al. 2024) (Olmo Team 2025 (Olmo 3)). Token counts were made with different tokenisers and are only approximately comparable. fastText is a small and fast text classifier (§4).

| Step              | FineWeb                                                             | DCLM-Baseline               | Nemotron-CC                                              | Olmo 3 (Dolma 3)                                                      |
|:------------------|:--------------------------------------------------------------------|:----------------------------|:---------------------------------------------------------|:----------------------------------------------------------------------|
| Crawl             | 96 snapshots                                                        | all snapshots before 2023   | 99 snapshots                                             | 104 snapshots to the end of 2024                                      |
| Extraction        | trafilatura                                                         | resiliparse                 | jusText                                                  | resiliparse                                                           |
| Language          | fastText, English at 0.65 or more                                   | fastText, English           | two classifiers, 0.3 or more                             | fastText, English at 0.65 or more                                     |
| Heuristic filters | Gopher, C4 without the rule on punctuation, three of its own        | RefinedWeb rules            | C4, Gopher, perplexity, only on low tiers                | DCLM rules and two rules of MADLAD-400                                |
| Deduplication     | within each snapshot                                                | within parts of the pool    | near-duplicates across the whole corpus                  | exact copies across the whole corpus, near-duplicates within 32 parts |
| Quality           | none (FineWeb-Edu: a classifier trained on a large model’s ratings) | fastText, best 10% retained | best of three classifiers, five tiers                    | fastText, 20 tiers for each topic                                     |
| Result            | 15T tokens (FineWeb-Edu 1.3T)                                       | 3.8T tokens                 | 6.3T tokens, 4.4T of them neither repeated nor rewritten | 8T-token pool                                                         |

The four take the same steps, but not in the same order. FineWeb deduplicates before some of its heuristic filters, and Nemotron-CC applies such filters only after the quality score. Three of them use a fastText classifier for quality, Nemotron-CC as one of its three classifiers. The four also differ in how they deduplicate and in how much they retain: FineWeb-Edu and DCLM-Baseline retain a small share, while Nemotron-CC and Olmo 3 retain more and sort it into tiers.

## 2. Sources

**In short.** The web supplies most of the data, either through Common Crawl or through a crawler operated by the team itself. A crawl is already a selection: it contains only the pages that its crawler finds and is permitted to fetch, and a growing number of sites refuse crawlers that collect training data. PDFs, code, mathematics, and books are added because the web lacks some kinds of content in usable form, and a source is added only if it is large enough to affect the model.

The choice of sources precedes every filter, and it limits what all later steps can retain. This section compares public and proprietary crawls, and then explains which further sources are added and why.

### Web crawls

Most open pipelines start from Common Crawl. DCLM’s pool contains all Common Crawl data prior to 2023 [Li et al. 2024a, DCLM-Pool], about 200 billion documents. The end date was chosen deliberately: crawls from 2023 onwards were left out to keep large amounts of generated text out of the datasets [Li et al. 2024a, Appendix E DCLM-Pool]. Generated text has since become common on the web, and §5 returns to it.

Large companies also operate crawlers of their own. For MAI-Thinking-1, Microsoft reports that its crawler fetched and parsed about 1.2 trillion pages [MAI-Thinking-1: Building a Hill-Climbing Machine, B.1 Web HTML]. Beam’s web data, 245 billion raw HTML pages, come from external suppliers and from a selection of Common Crawl considered valuable [Team et al. 2026c, Section 2.2 Data, ‘Preprocessing’]. A proprietary crawler gives the team control over which pages are fetched and how often, but its data cannot be examined from outside.

A crawl is a selection in two respects. It reaches only pages to which links lead, and it fetches only pages whose owners permit it. A site states in a file called robots.txt which crawlers it admits. Longpre et al. examined these files for the sites behind three open corpora and found that in a single year, from 2023 to 2024, some 5% or more of all tokens in C4, and 28% or more of those from its largest, most actively maintained sites, [Longpre et al. 2024a, Abstract] had become fully closed to crawlers that collect training data. Microsoft’s crawler obeys the Robots Exclusion Protocol (robots.txt) [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.4.1 Data Sources, Licensing, and Governance], and for the PDFs of Olmo 3 the team states that it complied with robots.txt [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘3.4.2 Preparing our olmOCR science PDFs Data Pool’]. The reports of Beam and DeepSeek-V4.1-Flash do not mention robots.txt. Lecture 9.7 §2 treats these signals and their legal meaning.

**To remember.** Treat a crawl as a selection. Record which crawler fetched it, when, and under which site policies, because later crawls will lack some sites and contain more generated text.

### Other sources

Some content is not available from web pages in usable form. Mathematical formulas are often lost in extraction, code loses its indentation, and scientific papers are mostly published as PDFs. Teams therefore add separate sources and build separate pipelines for them. The Llama 3 team built such pipelines for code and mathematics, because tokens are distributed very differently in code and mathematics than in ordinary language [Grattafiori et al. 2024, Section 3.1 Pre-Training Data, ‘3.1.1 Web Data Curation’].

Olmo 3 follows the same pattern. Besides web pages, its mixture of 6 trillion tokens contains PDFs, code from GitHub, scientific papers with their LaTeX source, pages on mathematics, and Wikipedia. The PDFs were collected by a separate crawl that yielded 238 million distinct PDFs [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘3.4.2 Preparing our olmOCR science PDFs Data Pool’], and they make up 13.6% of the mixture. Wikipedia and Wikibooks, although edited with care, account for only 0.04%, because they are small.

> **Calculation.** Shares of the pretraining mixture: PDFs: 805 billion ÷ 5,930 billion tokens = 13.6%; Wikipedia and Wikibooks: 2.51 billion ÷ 5,930 billion = 0.04%

A source justifies its own pipeline only if it is large enough to affect the model. The criterion of the Olmo 3 team is whether a source could supply enough tokens to affect a model’s capabilities at the scale of pretraining [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining]. A small source of excellent text is better placed in the later stages of training, which read fewer tokens (see Lecture 2.3 §5).

**To remember.** Add a source for content that the web lacks, and estimate its number of tokens before building its pipeline, since a small source has little effect in pretraining.

Documents that retain their images, for multimodal models

A model that learns from images requires documents in which text and images keep their original order, called *interleaved* documents. In Mistral Large 4, almost all data sets have this form [Mistral Large 4, Section 2.2 Data]. DeepSeek reports for V4.1-Flash that its crawler had been biased towards pages of text and had to be restarted from Common Crawl [DeepSeek-AI et al. 2026b, Section 4.1 Data Construction, ‘Multimodal Data Curation’]. Its pipeline orders the steps by cost: the text of a document is filtered and deduplicated before its pictures are fetched [DeepSeek-AI et al. 2026b, Section 4.1 Data Construction, ‘Multimodal Data Curation’], so that images are downloaded only for documents that may be retained. The share of such data in the mixture is treated in Lecture 2.3 §3, and duplicate images in Lecture 2.2 §5.

## 3. Extraction

**In short.** An extractor is a program that identifies the main text of a page and discards menus, adverts, and footers. Extracting the text again from the raw pages yields better models than using the text that Common Crawl provides. Extractors differ in what they preserve, especially tables, code, and formulas, so the choice of extractor already influences which pages survive the later filters. PDFs require a model that reads the rendered page, at a far higher cost per page: about 61,000 GPU-hours for a billion pages with an open model.

Extraction is the first step that changes the data. It determines what counts as content, and everything it discards is lost to the later steps. This section explains how text is extracted from web pages and what is lost, and then turns to PDFs, for which the problem is harder and the cost much higher.

### From a web page to its main text

A large part of a web page is not its main text. Menus, cookie notices, footers, adverts, and lists of links are repeated on every page of a site, and are called boilerplate. An extractor traverses the HTML and decides for each part whether to retain it. The common extractors use fixed rules. jusText, for example, splits a page into blocks and decides from simple statistics, such as the length, the density of links, and the frequency of stopwords, which blocks are main text [Li et al. 2026a, Section 2 Related work, ‘Text extraction approaches’]. A short block that consists mostly of links and contains few stopwords, the most common words of a language such as “the” and “and”, is probably a menu. resiliparse uses simpler rules and is designed for speed, whereas trafilatura uses more elaborate rules with fallbacks.

The first decision is whether to extract at all, since Common Crawl provides text of its own in the WET files. FineWeb’s team inspected these files and judged that too many menus and too much other boilerplate remained in them [Penedo et al. 2024, Section 3.2 Text extraction]. DCLM measured the effect with 1B-1x models, applying the same later filters in each case. Core was 24.1 with resiliparse, 24.5 with trafilatura and 20.7 with the WET files [Li et al. 2024a, Table 3], a difference of more than three points and thus well above the variation between runs. The WET text was also about twice as long per page, 6,580 characters (2,824 tokens) [Li et al. 2024a, Table 16] against 3,227 characters for resiliparse, probably because of the boilerplate it retained.

The extractors also differ in throughput. In DCLM’s measurement, resiliparse processed 4.55 MB of WARC files a second on one processor core, and trafilatura 0.56 MB [Li et al. 2024a, Table 16], about eight times less, a difference that determines the cost of extraction for a whole crawl (§7).

**To remember.** Extract the text again from the raw pages, and compare extractors by models trained on their output, because a clean appearance of the text does not show its value for training.

### What an extractor loses

Extractors are traditionally evaluated against pages on which annotators have marked the main text. Such benchmarks rank them, but the ranking does not always show how well a language model learns from their output [Li et al. 2026a, Section 2 Related work, ‘Choosing text extractors for LLM pretraining’]. One reason is that extractors treat some kinds of content worse than others. Li et al. found that jusText usually discards tables completely [Li et al. 2026a, Section 4.2 Qualitative extractor differences], and that it frequently loses code blocks [Li et al. 2026a, Section 5.2 Qualitative extractor differences], probably because code contains few stopwords. When pages with tables made up a fifth of the training data, the score on a benchmark of questions about tables was 11.9 with resiliparse, 3.7 with trafilatura and 1.6 with jusText [Li et al. 2026a, Table 3]. Microsoft’s team reports a similar limitation: equations and code do not always survive trafilatura intact, so the team wrote its own extraction pipeline for scientific and technical documents [MAI-Thinking-1: Building a Hill-Climbing Machine, B.1 Web HTML].

The extractor also influences which pages survive the later filters. These filters evaluate only the extracted text, so a good page whose text was truncated or garbled is removed. Li et al. applied three extractors to the same pages and then passed each result through the filters of DCLM, the last of which is a quality classifier: a small model that assigns each page a score, of which the best 11% are retained (§5). The surviving sets overlapped only in part: 61% of the pages survived with only one of the three extractors [Li et al. 2026a, Figure 1]. The *union* of the three sets, in which each page is retained once, contained up to 1.47 times as many tokens as the largest single set, at a similar score (Figure 2).

> **Calculation.** Union against one extractor: 283 billion ÷ 193 billion tokens = 1.47

**Figure 2.** Tokens retained and Core_V2 score of the models trained on them, for three extractors and their unions, each followed by the same filters. In the first state (7B-1x, 7 billion parameters and 138 billion training tokens), the larger union retains 283 billion tokens, 1.47 times the 193 billion of resiliparse alone, with a score of 43.1 against 42.6. The other union, which differs only in which copy of a page is retained, scores 41.3, so the scores do not show which dataset is better. *Try:* switch to 7B-2x, where the quality classifier also retained more than the best 11%, and compare resiliparse at a looser threshold. *Simplified:* every point is one training run, and the bars show one standard deviation of repeated runs, about one point, measured with smaller models.

**To remember.** Evaluate an extractor on tables, code, and formulas before using it, and compare the pages that survive the later filters, because another extractor yields a different set of pages.

A looser threshold for one extractor against the union of three

A looser quality threshold for one extractor also yields part of the union’s additional tokens. At the scale 7B-2x, resiliparse with the best 15% and 18% retained yielded 540 and 650 billion tokens, the second close to the 662 billion of the largest union, with Core_V2 scores of 47.6 and 47.1 against 47.6. The authors summarise that a union yields up to 71% more tokens without a loss on Core_V2 if the filters for trafilatura and jusText retain the best 15% [Li et al. 2026a, Section 3.2 Results] (their text names resiliparse instead of jusText, against Table 1), and conclude that at a similar number of tokens, a union is better than a looser threshold for resiliparse alone [Li et al. 2026a, Section 3.2 Results]. At about 650 billion tokens the difference on Core_V2 is half a point, which is within the variation between runs. On MMLU, a benchmark of multiple-choice questions on school and academic subjects, it is larger, 50.8 against 47.4, in one run each.

The union was most beneficial when a run had to repeat a small pool many times: resiliparse alone required 15.0x [Li et al. 2026a, Table 7] repetitions and reached a Core_V2 of 30.8, while the two unions with the same threshold required about 10 and reached 32.3 and 32.4. With a looser threshold for the other two extractors, the unions required about 9 and reached 33.5. The union therefore matters most when the run is short of data.

### PDFs

PDFs contain scientific papers, reports, manuals, and books, much of it dense text that web pages rarely offer. Extracting this text is harder than extracting it from HTML. As the authors of olmOCR, the tool used for Olmo 3, explain, a PDF contains no paragraphs, headings, or other units of text, but only individual characters with their positions, spacing, and other data for drawing the page [Poznanski et al. 2025, Section 1 Introduction]. A program that reads the stored characters obtains them in the order in which they are drawn, which need not be the reading order, and obtains nothing from a scanned page. Tables, formulas, and pages with two columns are affected most.

The current solution is to render each page as an image and to transcribe it with a vision-language model, a language model that also accepts images. This is far more accurate on difficult pages, but it requires running a model with billions of parameters on every page. The cost follows from the throughput in pages per second. olmOCR, a model with 7 billion parameters, needed 36 minutes and 47 seconds for 10,000 pages on one H100, with the model quantised to 8 bits (FP8) [The OLMOCR Project: Building Fully Open OCR using VLMs, E Pricing Calculations], about 4.5 pages a second. A billion pages then require about 61,000 GPU-hours, or about \$165,000 at the authors’ rate of \$2.69 an hour. For a real corpus this is a lower bound, because files that are converted and later discarded, pages that have to be read a second time, and storage are added to it.

> **Calculation.** Reading a billion pages: 36 min 47 s = 2,207 s, and 10,000 pages ÷ 2,207 s = 4.53 pages a second; 1,000,000,000 ÷ 4.53 = 221 million seconds = 61,306 GPU-hours; 61,306 × \$2.69 = \$164,912

A billion pages is roughly the size of Olmo 3’s PDF data. The olmOCR team converted more than 100 million PDFs, about 1 trillion tokens in all, [The OLMOCR Project: Building Fully Open OCR using VLMs, Section 5 Deployment at Scale] for Olmo 3, which corresponds to a billion pages if a PDF has ten pages. The number of pages was not published, so the ten pages are our assumption, which the last box of this section examines.

The cost has to be compared with the use of the data. One training pass of a model with 7 billion parameters over these 1 trillion tokens takes about 30,000 H100-hours, if the accelerators reach 40% of their peak throughput (Lecture 1.1 explains the count). At ten pages per PDF, reading the PDFs therefore costs about twice as much as training a small model on them once. Relative to the training of a much larger model, the cost is small.

> **Calculation.** One pass of a small model over the PDF tokens: 6 × 7 billion parameters × 1 trillion tokens = 4.2 × 10²² operations; At 40% of the 989 TFLOP/s of an H100: 4.2 × 10²² ÷ (0.4 × 989 × 10¹² × 3,600) = 29,500 H100-hours; Reading at ten pages per PDF against training: 61,306 ÷ 29,500 = 2.1

**To remember.** Estimate the cost of reading PDFs from the throughput of the model and the number of pages converted, which exceeds the number retained. The cost is small only relative to a large training run.

How a vision-language model reads a page, and how it is evaluated

A model that receives only the image tends to invent text: it was prone to complete sentences that the page leaves unfinished, and to make up longer passages where the image was ambiguous [Poznanski et al. 2025, Appendix A Methodology, ‘Implementation’]. Most PDFs, however, are created digitally and contain their characters. olmOCR therefore provides the model with both the image and the stored characters with their positions, a method its authors call *document anchoring*: it locates the important elements of each page, such as blocks of text and images, and adds their coordinates to the prompt together with the raw text stored in the PDF file [Poznanski et al. 2025, Appendix A Methodology, ‘Approach’]. Its benchmark consists of 7,000 tests, verified by hand, on 1,400 documents [The OLMOCR Project: Building Fully Open OCR using VLMs, Section 1 Introduction], each a simple check, for example that a cell of a table or a formula is transcribed correctly. The second version was trained further with the share of passed tests as a reward, and this training raised the overall score by 5.3 points, mainly through better results [The OLMOCR Project: Building Fully Open OCR using VLMs, Section 6 Lessons fromOpen Development] on mathematical formulas and complex tables. Scanned old documents remain difficult for all systems evaluated.

How reliable the estimates for PDFs are: the price per page, and the number of pages

Two inputs of the estimate are uncertain, the price per page and the number of pages. The price of about \$165 for a million pages is derived from the timing in the appendix of the second olmOCR paper. The same paper labels its table of costs “Cost = estimated USD to process 10,000 pages” [The OLMOCR Project: Building Fully Open OCR using VLMs, Section 4 Results] and prints \$165 there, which disagrees with its own timing by a factor of a hundred. Other rows of the table show that the label is wrong and not the timing. The entry for the Mistral service is \$1,000, and the appendix gives its price as \$1 per 1,000 pages [The OLMOCR Project: Building Fully Open OCR using VLMs, E Pricing Calculations], so \$1,000 pays for a million pages. The first paper, measured on other pages, labels its table per million pages and gives \$176 per million pages on an L40S GPU and \$178 on an H100 [Poznanski et al. 2025, Table 6], which agrees. Olmo 3 was converted with this first version. All these prices count only GPU time at the rates of one cloud provider in 2025, and exclude storage and the work before and after the reading.

The ten pages per PDF agree with the 1,000 tokens per page [Poznanski et al. 2025, Section 4.3 Cost Evaluation] that the team assumes elsewhere. The measured throughput implies fewer tokens per page, and then about 13 pages. Moreover, more files were converted than were retained. Of the 238 million PDFs of the crawl, documents in other languages and spam were removed before the conversion as far as the file contained its text. The conversion yielded 160 million usable files [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘olmOCR text extraction’], and 101 million entered the pool after the later filters. At ten pages per file, the total work was therefore at least 1.6 times that for the files retained.

> **Calculation.** Pages in a PDF: 1 trillion tokens ÷ 100 million PDFs = 10,000 tokens, or ten pages of 1,000 tokens; Measured: 3,500 tokens a second ÷ 4.53 pages a second = 772 tokens a page, or 13 pages

> **Calculation.** Files converted and files kept: 160 million ÷ 101 million = 1.6 times the files; 1.6 billion pages at \$178 per million and \$2.69 an hour (first version, H100): 1,600 × 178 ÷ 2.69 = about 106,000 GPU-hours

## 4. Heuristic filters

**In short.** After extraction, cheap rules remove most of the pages. A language classifier selects pages in the intended languages, with a confidence threshold that has to be set for each language. Rules on the form of a text remove pages that are too short, too repetitive, or full of symbols, and each rule also removes good pages. Technical pages are affected most, so some teams separate them first. Further filters remove personal data and unsafe content, for reasons other than quality.

A heuristic filter, or *rule*, computes a simple statistic of a document, such as its length or the share of lines that end with a full stop, and removes the document if the value lies beyond a threshold. Rules cost almost nothing per document and are easy to interpret, which is why they are applied early. Their limitation is that a single statistic cannot separate good documents from bad ones reliably. This section treats language identification, rules on the form of the text, the special case of technical pages, and filters that remove data for legal or safety reasons.

### Language identification

Language identification assigns to each document the most probable language and a confidence between 0 and 1. Since it runs on every document, it must be cheap. The classifiers in use are fastText models, small linear classifiers over words and short character sequences that run at high throughput on CPUs. FineWeb2’s authors note that classifiers built on transformers would be too slow and too costly at this scale [Penedo et al. 2025, Section 4.2 Language Identification (LID), ‘Choice of classifier’].

A pipeline retains a document if its confidence for an intended language reaches a threshold. English pipelines have used values between 0.3 and 0.65. A single threshold is unsuitable for many languages, because the classifier is not equally confident in all of them: confidence is high for a large language without close relatives, and low for a small language that resembles a large one. The FineWeb2 team trained models for nine languages at many thresholds and found that languages such as Arabic and Russian did best with thresholds above 0.8, but Swahili near 0.3, at which almost 65% of its data were removed [Penedo et al. 2025, Section 4.2 Language Identification (LID), ‘Confidence thresholds’]. It then set the threshold for each language at the median confidence minus one standard deviation, limited to the range [Penedo et al. 2025, Section 4.2 Language Identification (LID), ‘Confidence thresholds’] from 0.3 to 0.9. This rule requires only the distribution of confidences for that language, and no separate training runs. Figure 3 shows its effect.

**Figure 3.** One common threshold compared with a threshold for each language, on three invented distributions of confidence. At a common threshold of 0.70, the language of which the classifier is sure retains all its documents, the language with a close neighbour 53%, and the small language 3%. With thresholds of their own (0.90, 0.55, and 0.30), they retain 89%, 81%, and 34%. *Try:* lower the common threshold to 0.50, the value of the corpus CC-100. *Simplified:* the distributions are constructed to resemble the cases that FineWeb2 describes, and are not measured.

A high confidence for each document does not guarantee that the collected data are mostly in the right language. For a small language, even a low rate of false positives on the large languages adds many wrong documents, because the large languages are so much more frequent. FineWeb2 reports that the corpus of a small language with a large close relative is often full of false positives from the latter, in some cases over 90% of the data [Penedo et al. 2025, Section 4.4 Filtering recipe, ‘4.4.3 Precision filtering lower-resource languages’], and it filters about a third of its languages further with word lists.

**To remember.** Set the threshold for each language from its own distribution of confidence, and inspect samples of small languages, because rare errors on large languages can dominate their data.

Why the data of a small language can consist mostly of another language

The share of correct documents in the collected data, the *precision*, depends on three quantities. Let a language make up a share $\pi$ of the crawl, let the classifier identify a share $\mathrm{TPR}$ of its documents (the true-positive rate), and let it wrongly assign the language to a share $\mathrm{FPR}$ of all other documents (the false-positive rate). Then

$$
\text{precision} = \frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR} + (1 - \pi)\,\mathrm{FPR}} .
$$

Suppose that a language makes up one page in 100,000, and that the classifier identifies 95% of its pages and misclassifies one in 10,000 of the others. Then only about 9% of the collected data are in the language. The formula is given in FineWeb2’s appendix (Penedo et al. 2025). The numbers are ours, chosen to show the effect.

> **Calculation.** Precision of the collected data: True positives: 0.00001 × 0.95 = 0.0000095 of all pages; False positives: 0.99999 × 0.0001 = 0.000100; Share in the language: 0.0000095 ÷ (0.0000095 + 0.000100) = 9%

### Rules on the form of the text

Most rules in use originate from two corpora, Google’s C4 and DeepMind’s MassiveText, whose rules are called the Gopher rules. Their papers are not among the texts read for this lecture. The rules remove documents with fewer than about 50 words, with many symbols, with few stopwords, or with the same line or phrase repeated many times. FineWeb evaluated them systematically with small models.

| Rule                                                                    | Data removed                                                                             | Effect                                            |
|:------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------|:--------------------------------------------------|
| C4: remove lines that do not end with a punctuation mark                | around 30% of all tokens [Penedo et al. 2024, Section 3.5 Adding C4’s filters]           | the largest gain of a single rule                 |
| C4: all other rules together                                            | ~7% [Penedo et al. 2024, Section 3.5 Adding C4’s filters] of the tokens                  | a higher score than the rule on punctuation alone |
| FineWeb: three rules of its own, derived by comparing good and bad data | ~22% of tokens [Penedo et al. 2024, Section 3.6 Developing additional heuristic filters] | about 1% higher on the average of the benchmarks  |

FineWeb omitted the strict rule on punctuation despite its gain, because too much data would have been lost [Penedo et al. 2024, Section 3.5 Adding C4’s filters], and included a milder form among its own three, which removes 10.14% of tokens [Penedo et al. 2024, Section 3.6 Developing additional heuristic filters]. This choice illustrates the trade-off that recurs throughout the lecture: a rule can improve the data per token and still remove too many tokens.

**To remember.** Measure for each rule both its gain in a trained model and the share of tokens it removes, and omit a rule whose gain does not justify the loss of data.

### Technical pages

The usual rules were designed for ordinary prose, and they misjudge technical pages. A page of mathematics contains many symbols, a page of code few full stops, and a table many short lines. Beam’s developers measured this on the technical web data of their final mixture: the usual rules would have discarded 80 to 88% of the tokens in each field, about 1.8 trillion in total or 13% of the 13.73 trillion unique tokens in the mixture [Team et al. 2026c, Section 2.2 Data, ‘Domain Partitioning’]. They therefore split the pool by field and built a separate filtering pipeline for each part [Team et al. 2026c, Section 2.2 Data, ‘Domain Partitioning’], after three small classifiers had identified pages on mathematics, code, and science. Microsoft’s team adopted separate rules for scientific pages for the same reason, since filters made for general web pages often penalise equations and numerical expressions too heavily [MAI-Thinking-1: Building a Hill-Climbing Machine, B.1 Web HTML].

Good pages of other kinds are lost as well. Nemotron-CC found that the usual filtering costs the dataset 18.1% of its high-quality tokens [Su et al. 2024, Section 2.1 HTML-to-text Extractor & Filter, ‘Filtering’], as rated by FineWeb-Edu’s classifier. It therefore applies the heuristic rules and a perplexity filter only to pages that its own classifiers rate low (Su et al. 2024).

**To remember.** Separate technical pages before the general rules, or apply these rules only to pages that a classifier rates low. Otherwise they remove mathematics and code that are difficult to replace.

### Personal data and unsafe content

Some data are removed for reasons other than quality: personal data, such as addresses and identity numbers, and content that is unsafe or illegal. These filters run in the same pipeline and are subject to the same constraint of cost. The Dolma team considered model-based detectors of personal data impractical at its scale and chose carefully written regular expressions, which are somewhat less accurate but much faster [Soldaini et al. 2024, Section 5.3 Content Filtering, ‘Filtering Personally Identifiable Information’]. These patterns match e-mail addresses, IP addresses, and telephone numbers (Soldaini et al. 2024).

For its PDFs the Olmo 3 team took a different approach, because the same personal data can be harmless in one document and harmful in another. A research paper names its authors and their employers for publication, whereas a bank statement with the same data is private. The team concluded that a detector of PII is effective only if it considers the type of document [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘PII filtering’], where PII stands for personally identifiable information. One language model therefore searched the first page of each PDF for sensitive personal data, a second one determined the type of the document from its beginning [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘PII filtering’], and rules that combine both results removed 4.9% of the pool.

Lecture 9.7 §3 explains how such detectors are evaluated and how many errors remain over a trillion tokens.

**To remember.** Assess personal data by the type of document as well as by the data themselves, and estimate the cost of a slower detector from the number of documents it has to process.

## 5. Quality classifiers

**In short.** A quality classifier is a cheap model trained to distinguish selected good examples from ordinary web pages. It assigns a score to every document, and the pipeline selects or sorts the documents by this score. Because the classifier identifies what resembles its examples, the choice of examples defines what “quality” means. Classifiers raised benchmark scores by several points in the open datasets of 2024, but they also shifted the topics, the length, and the form of the data, and favoured text generated by language models. A large language model can now provide the labels on which a small classifier is trained.

Rules remove pages that are clearly defective, but the remaining pages still differ greatly in value, and simple statistics cannot rank them. The best results in DCLM’s comparison were obtained with a learned filter, a quality classifier. This section explains how such a classifier is trained, how strongly it depends on its examples, which side effects it has, and how a large model can supply its labels.

### How a classifier is trained

A quality classifier is built in four steps. The team first selects a set of *positive* examples, documents of the kind the model should learn from, and a set of *negative* examples, usually a random sample of web pages. It then trains a cheap model to distinguish the two, and applies this model to every document, which yields a score. Finally, it retains the documents above a threshold, usually set as a percentile so that a chosen share survives. In DCLM, the score was the probability predicted for the positive class, and a percentile of the scores set the threshold [Li et al. 2024a, fastText classifiers, ‘Training’].

The score measures only the resemblance of a document to the positive examples. Whether such documents improve a model has to be measured by training. DCLM compared seven filters on the same pool with 1B-1x models: the fastText classifier reached Core 30.2, the best of the seven filters, against 27.5 for the heuristics alone, 29.0 for perplexity filtering and 28.6 for asking a language model whether each document was useful (AskLLM) [Li et al. 2024a, Table 4]. Perplexity measures how poorly a small language model predicts a text, and filtering by it removes unusual text. The gain of nearly three points over the heuristics alone exceeds the variation between single runs.

**To remember.** A quality classifier identifies documents that resemble its positive examples. Train a model on the selected data to determine whether these documents are useful.

### The choice of examples

Because the classifier learns resemblance, the choice of its examples has a large effect. DCLM used the same fastText model and changed only the positive examples, retaining the best 10% each time, with models of 7 billion parameters (Li et al. 2024a).

| Positive examples                                                                                        | Core                            |
|:---------------------------------------------------------------------------------------------------------|:--------------------------------|
| Instructions with answers (OpenHermes 2.5) and answered questions from the forum “Explain like I’m five” | 41.0 [Li et al. 2024a, Table 5] |
| Text resembling the reference data of GPT-3                                                              | 37.5                            |
| Wikipedia                                                                                                | 35.7                            |
| OpenWebText2, pages linked from a social news site                                                       | 34.7                            |

The best positive examples are questions with clear answers, a form that a model later encounters as a chat assistant. FineWeb-Edu instead used labels from a large model. Llama-3-70B-Instruct rated the educational quality of 460,000 pages, drawn at random from one crawl snapshot, between 0 and 5 [Penedo et al. 2024, Section 4 FineWeb-Edu], with a prompt that focused on knowledge at school level, and a small classifier was trained on these ratings. The resulting dataset, about 9% of FineWeb, raised MMLU from 33% to 37% and ARC from 46% to 57% [Penedo et al. 2024, Section 4 FineWeb-Edu] with models of 1.7 billion parameters. Both are multiple-choice benchmarks, MMLU on school and academic subjects and ARC on school science.

It seems natural to select the examples that human readers rate best. DCLM tested this assumption with AskLLM, a filter in close agreement with human ratings. Its selection yielded a Core of only about 28.5, against more than 31 for several fastText classifiers [Li et al. 2024a, Appendix N Human judgment]. The authors conclude that “human intuition may not reliably identify the most useful documents for language model training purposes” [Li et al. 2024a, Appendix N Human judgment].

**To remember.** Select positive examples that match the intended use of the model, and evaluate the choice by training, since agreement with human judgement does not predict the gain.

### Side effects

A classifier also shifts the distribution of topics, because some topics resemble its positive examples more than others. WebOrganizer, a tool that labels pages by topic and format, found that Science & Technology is 4.1% of its corpus, 15.8% after FineWeb-Edu’s filter and 8.4% after DCLM’s [Wettig et al. 2025, Table 9]. The authors conclude that any quality filter automatically raises the share of some kinds of page, unless the mixture is set explicitly [Wettig et al. 2025, Section 5 Quality Filters as Implicit Domain Mixers]. For FineWeb-Edu, sampling the same mixture of topics and formats at random was enough to obtain on average 84% of the gain, and 73% on MMLU [Wettig et al. 2025, Section 5 Quality Filters as Implicit Domain Mixers, ‘Approximating quality filters by do…]. For DCLM’s classifier this share was much lower, which suggests that it relies more on selecting documents within each topic.

Length and form change as well. The DCLM classifier favours pages with supervised fine-tuning data patterns [Shum et al. 2025, Section 4.2 FastText Feature Contribution] such as “Question:” and “Answer:”, and its documents are shorter, on average 2,500 characters against 5,100 for FineWeb-Edu [Shum et al. 2025, Section 4.4 Length Distribution of Selected Data]. Two classifiers can therefore retain very different data. Of the documents that at least one of these two rated high in one snapshot, only 10.1% were rated high by both [Su et al. 2024, Table 8].

A more recent side effect concerns text generated by language models. Russell et al. applied a commercial detector to Common Crawl. In the crawl of June 2026, the share labelled as generated was 27.5% of the tokens left after FineWeb’s quality filters [Russell et al. 2026, Section 1 Introduction], and in a sample of 10,000 raw documents, generated texts passed FineWeb’s pipeline 2.3 times as often as human ones (29.3% against 12.8%), and DCLM’s full pipeline 9.8 times as often (14.5% against 1.5%) [Russell et al. 2026, Section 2 Measuring AI-Generated Web Data, ‘AI-generated data is more likely to survive q…]. FineWeb’s pipeline contains no quality classifier. There, generated text passed the language filter and the heuristic filters more often, probably because it is well formed. In DCLM’s pipeline the difference arose at the classifier, which retained 40% of the generated documents that reached it, but 9.5% of the human ones [Russell et al. 2026, A.1 Effects of Quality Filtering, ‘AI text survives both pipelines more often’], probably because generated text often explains or answers questions. The study was funded by the vendor of the detector, whose own measurements supply part of the error rates. The effect of generated text on a model is treated in Lecture 2.3 §4.

**To remember.** After applying a classifier, compare the topics, length, form, and share of generated text of the retained data with those of the input, because a classifier implicitly changes the mixture.

### A large model as teacher

A large language model can judge a page more precisely than a fastText model, but applying it to a whole crawl is too expensive. Ryan et al. estimate that an 8-billion-parameter model applied to all of Common Crawl would cost $1.78\times 10^{26}$ FLOPs [Ryan et al. 2026, Section 4 Converting Generative Curation into a Cascade (GC-Cascade)], about 50 times our estimate for the pretraining of Beam. The solution is distillation: the large model labels a sample, and a small model is trained to reproduce its decisions.

In their *generative curation*, the large model receives a written specification of useful training data and decides for ~474 million pages [Ryan et al. 2026, Section 4 Converting Generative Curation into a Cascade (GC-Cascade)] whether to retain each page and which text to extract from it. A rule-based program then reproduces the extraction, and a cascade of three small models reproduces the selection. Each model of the cascade processes only the pages that the previous one could not decide. The cascade reaches the same decision as the large model for 94.6% of the pages [Ryan et al. 2026, Abstract] and requires about 34,000 times fewer operations to run. Its measured throughput is higher by a smaller factor, 921 [Ryan et al. 2026, Section 4 Converting Generative Curation into a Cascade (GC-Cascade)]. After both datasets had been mixed by topic and quality, models of 1 and 2.9 billion parameters, the largest sizes tested, reached a lower loss on its output than on DCLM’s selection when they read many tokens. In short runs DCLM’s selection was better. Without this mixing, DCLM was slightly ahead on average.

> **Calculation.** A large model against a cascade: 1.78 × 10²⁶ ÷ 5.3 × 10²¹ = about 34,000; With the cost of building the cascade: 1.78 × 10²⁶ ÷ 5 × 10²² = about 3,600; Pretraining of Beam: 6 × 23 billion × 23.8 trillion = 3.3 × 10²⁴ FLOPs; 8B model: 54 times this. Cascade with its construction: 1.5%

Other teams apply the same principle. Beam’s developers trained a classifier on labels from a tuned language model. On their own data, averaged over several model sizes, it achieved 1.35 times the compute efficiency of DCLM’s fastText classifier, measured by validation on general web text [Team et al. 2026c, Section 2.2 Data, ‘Quality Classification’], so that models trained on its selection reached the same loss with about a quarter less computation.

**To remember.** Let a large model label a sample according to a written specification, train a small model on the labels, and measure their agreement before applying the small model to the whole crawl.

How the taught cascade compares with DCLM and Nemotron-CC

The comparison of generative curation with earlier pipelines covers the yield, the agreement with the large model, and the loss of trained models, all on one fixed pool of web pages. Because most pages are discarded, a high share of equal decisions is easy to reach. The authors therefore also report the F1 score, which combines precision and recall for the retained pages, and find an F1 agreement [Ryan et al. 2026, Section 4 Converting Generative Curation into a Cascade (GC-Cascade)] of 0.87.

The cascade retained 103.5 billion tokens against 9.5 billion [Ryan et al. 2026, Table 9] for DCLM’s pipeline. The pipeline of Nemotron-CC retained nearly as much, 95 billion, of which about a quarter was rewritten text. These yields hold for the small pool only. At full scale the same page recurs in many crawls, and deduplication across all of them removes more [Ryan et al. 2026, Appendix L Alternative Baseline Reproduction]. The dataset released with the paper contains 17.1 trillion tokens [Ryan et al. 2026, Section 1 Introduction], against 3.8 trillion in DCLM-Baseline, which was drawn from fewer crawls. The authors compare the loss of the trained models in bits per byte of text (bpb, lower is better). DCLM is ahead when the budget is small, whereas at 1 and 2.9 billion parameters the cascade reaches the lowest of the best values observed on both evaluations [Ryan et al. 2026, Section 5.2 Results]. This advantage depended on mixing the data by topic and quality afterwards. Without the mixing, DCLM was ahead by about 1% on average (Ryan et al. 2026).

#### Selection by learned weights, prediction, and influence (research level)

Research since 2024 has proposed three further methods of selecting documents, each evaluated only on models of a few billion parameters. *Meta-rater* combines 25 scores of each document with weights learned from 256 small training runs, and the resulting model exceeds one trained on 30 billion random tokens by 3.23 points of average accuracy [Zhuang et al. 2025, Section 4.2 Results and Analysis, ‘Meta-rater outperforms all baseline models’; Zhuang et al. 2025, Table 1; Zhuang et al. 2025, Section 4.1 Experimental Setup, ‘Training’], both with 1.3 billion parameters. Rating the corpus with its four new models, however, costs about as many operations as training that model, 25.52 against 23.40 [Zhuang et al. 2025, Table 2] in units of $10^{19}$. All ratings together cost about 1.4 times this training run [Zhuang et al. 2025, Section 4.2 Results and Analysis, ‘Meta-rater is computationally efficient’], but only 17% of a run with 3.3 billion parameters and 100 billion tokens. *PreSelect* retains documents on which the losses of strong and weak models are ordered like their benchmark scores, on the hypothesis that data whose losses predict the later abilities of models are also useful for learning [Shum et al. 2025, Abstract], and reports that a 1-billion-parameter model on 30 billion selected tokens outperformed one on 300 billion random tokens. *MATES* estimates how much one training step on a document would lower the loss on reference data, using a small model trained to predict this influence, and improves the average accuracy on downstream tasks by 1.3 and 1.1 points over random selection [Yu et al. 2024, Section 5.1 Overall performance, ‘MATES outperforms the state-of-the-art data selection a…] at 410 million and 1 billion parameters. Its successor shows that documents interact: after only about a hundred documents, a selection that rates each one separately already differs from one that considers those selected before [Yu et al. 2025b, Section 1 Introduction]. None of the large reports read for this lecture names one of these methods, although MAI-Thinking-1 also trains a quality model on several scores of each document, an idea close to Meta-rater.

## 6. Strictness and supply

**In short.** A strict filter can improve the data per token but leaves fewer tokens. A long run trained only on the best tenth of the web has to read the same documents many times, and repeated data are worth less than new data. The number of epochs, that is, how often each token is read, is the number of tokens the run reads from a source divided by the unique tokens of that source. Pipelines for long runs therefore retain more of the web, sort it into quality tiers, and read the best tiers more often. The share worth retaining grows with the size of the run, so a threshold chosen with small models tends to be too strict.

The ablations of the previous sections trained models that read each document about once. A frontier run reads trillions of tokens, and if the filter leaves too few, the same documents recur. Whether a filter is too strict therefore depends on the size of the run that will use its output. This section introduces the arithmetic, shows how data are organised in quality tiers, and examines how the best strictness changes with scale.

### Epochs over a source

Let a run read $D_{\mathrm{web}}$ tokens from the web, and let the filter retain $U$ unique tokens, each read equally often. The number of times each token is read, the number of epochs, is then

$$
n_{\mathrm{ep}} = \frac{D_{\mathrm{web}}}{U} .
$$

A strict filter lowers $U$ and raises $n_{\mathrm{ep}}$. Whether it is beneficial depends on the value of a repeated token. A rule of thumb from earlier work, summarised by Nemotron-CC, states that the benefit of further repetition declines after four epochs [Su et al. 2024, Section 1 Introduction] compared with new tokens. Lecture 2.3 §2 shows how the value of a repeated token declines in measurements, and why four is a working limit and not a law.

The strictly filtered datasets of 2024 leave a long run few unique tokens. Nemotron-CC’s authors state, citing earlier work, that near-duplicates make up about 80% of DCLM-Baseline and FineWeb-Edu, which leaves 1 and 0.2 trillion unique tokens [Su et al. 2024, Section 1 Introduction]. A run that read 15 trillion tokens of DCLM-Baseline alone would therefore read each unique token about 15 times. The authors conclude that these datasets gained much on benchmarks through strict filtering with models, but lost 90% of the data [Su et al. 2024, Abstract].

The division has to be made separately for each source. Mathematics or code can be read for many epochs in a run in which web pages are read less than once. Lecture 2.3 §1 gives such figures for two large runs.

**To remember.** Before choosing a threshold, divide the tokens the run will read from the source by the unique tokens the threshold leaves. If the result is much above four, the threshold is probably too strict for that run.

### Quality tiers instead of one threshold

The alternative to a strict threshold is to retain more data and sort them. Nemotron-CC scores every document with three classifiers, divides the scores of each into 20 equal parts, and assigns to the document the best of its three ranks. A document thus needs a high score from only one classifier, which compensates for the small overlap between classifiers described in §5. The 20 parts are then grouped into five tiers, from High to Low, which together hold about 4.4 trillion unique tokens (Su et al. 2024).

Figure 4 shows the effect on a long run. Nemotron-CC’s own run read about 7.2 trillion tokens of web data. If only the 553 billion tokens of the High tier were retained, each would be read 13 times. With the best three tiers, each token is read about twice.

> **Calculation.** Epochs, by the tiers that are retained: Best tier only: 7,170 ÷ 553 = 13.0; Best two: 7,170 ÷ (553 + 504) = 6.8; Best three: 7,170 ÷ (553 + 504 + 2,023) = 2.3; All five: 7,170 ÷ 4,376 = 1.6

**Figure 4.** Number of epochs when a run of 7.17 trillion web tokens draws only on the best quality tiers of Nemotron-CC. With the High tier alone each token is read 13 times. With the best three tiers it is read 2.3 times, the first choice below four. *Try:* raise the tokens of the run to 20 trillion, which is 40% of a run of 50 trillion, where even all five tiers require 4.6 epochs. *Simplified:* every retained token is assumed to be read equally often, whereas the real run read the tiers at different rates and added rewritten text.

Olmo 3 varies the rate of reading with quality. It assigns each quality tier a rate that rises from tier to tier: in the example of its report, the lowest 40% of the data are not read at all, whereas the best 5% are read seven times [Olmo Team 2025 (Olmo 3), Figure 10]. This is called *quality-aware upsampling*. In experiments with models of 1 billion parameters it yielded a lower loss than reading only the best 10% for 5.6 epochs, on questions, mathematics, and code, although the report leaves open whether the two datasets had the same mixture of topics.

**To remember.** Sort the data into quality tiers and read the better tiers more often, so that the run obtains both good data and a sufficient amount of them.

The alternative to adding data of a lower tier is to read the good data more often. Lecture 2.3 §2 examines under which conditions this is better.

### Strictness and the size of the run

Filters are selected with small models, because an evaluation with a large one is too expensive. For the ranking of filters this is fairly reliable: DCLM compared the ranking of ten methods at smaller scales with that at 7 billion parameters and found a correlation of $r=0.982$ [Li et al. 2024a, Competition scales: Supporting participants with different compute constraints] between 3 and 7 billion. For the strictness it is less reliable. An experiment with a small model reads few tokens and seldom exhausts the good ones, so it tends to favour a stricter filter than is suitable for a long run.

Beam’s developers measured this directly. They retained the best $N$ of twenty quality tiers and trained models of increasing size and token budget. At the smallest scale the best choice was three tiers, and at the largest scales six [Team et al. 2026c, Section 2.2 Data, ‘Quality-Aware Upsampling’]. Because their final run was longer still, they chose nine tiers, which hold 45% of the web tokens [Team et al. 2026c, Section 2.2 Data, ‘Quality-Aware Upsampling’], an extrapolation that was not tested. Nemotron-CC’s authors argue in the same direction: their whole dataset was no better than DCLM-Baseline for a run of 1 trillion tokens, but they expect an advantage where unique data are scarce, as in a run of 15 trillion tokens [Su et al. 2024, Section 3.2 Main Results, ‘Short Token Horizon (1T)’].

**To remember.** Expect a large run to require a looser threshold than small experiments suggest. Evaluate the strictness at several sizes and budgets, and extrapolate the trend.

## 7. Processing billions of pages

**In short.** The cost of a step on the whole crawl is its cost per document times the number of documents that reach it. Heuristic filters and cheap classifiers cost about \$11,000 of processor time in Olmo 3, extraction costs a few thousand dollars per petabyte of raw pages with a fast extractor, and a neural classifier on the remaining text requires a few thousand GPU-hours. The experiments by which filters and classifiers are chosen are far more expensive, from tens of thousands to over a million GPU-hours. Such a job runs for hours or days on many machines. It is therefore divided into tasks that can be repeated, and verified by counts and by samples of what was removed.

Cost determines which steps are affordable on hundreds of billions of documents and in which order they run. This section estimates the cost of each step, and then describes how a job of this size is executed and verified.

### The cost of each step

The cost of a step is the product of two factors, the cost per document and the number of documents that reach the step. The first factor varies widely: reading a PDF of ten pages with a vision-language model costs about 37,000 times as much as applying heuristic filters and cheap classifiers to a web page. The second decreases with every step, which is why the order of §1 matters.

> **Calculation.** Cost of reading a PDF against filtering a web page: Filters and cheap classifiers: \$11,300 ÷ 252.6 billion pages = \$45 for a billion pages; PDFs: \$164,912 for a billion pages, or \$1,649,119 for a billion PDFs of ten pages (our assumption); 1,649,119 ÷ 45 = about 37,000

Olmo 3 reports the cost of its filters. The step that applied the heuristic filters, the language filter, and cheap quality classifiers to 252.6 billion documents took 1,030 machine-hours on i4i.32xlarge instances of Amazon EC2 [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘A.2.1 CommonCrawl’], rented machines with 128 virtual cores each, at a cost of about \$11,300. One core thus processed about 530 documents a second, at about 9 cents an hour. About a quarter of the time [Olmo Team 2025 (Olmo 3), Table 36] was spent on the classifiers, so the filters alone cost about \$8,500.

> **Calculation.** Throughput and price of the filters: 1,030 machine-hours × 128 cores = 131,840 core-hours; 252.6 billion ÷ (131,840 × 3,600 s) = about 532 documents a second on each core; \$11,300 ÷ 131,840 = 8.6 cents for a core-hour; Without the quality classifiers (24.58% of the time): 0.7542 × \$11,300 = about \$8,500

The other steps can be estimated in the same way. Extraction is measured in megabytes of raw pages per second (§3). At the processor price of Olmo 3, and if its virtual cores are as fast as the core of that measurement, extracting a petabyte of raw pages costs about \$5,000 with resiliparse and about \$43,000 with trafilatura. The DCLM paper does not state whether it counted the megabytes of the compressed or of the uncompressed files, and the sources read here do not state how many petabytes a whole crawl contains, so the total cannot be given. A neural classifier runs on GPUs. FineWeb-Edu’s classifier required 6,000 H100 GPU hours [Penedo et al. 2024, Section 4 FineWeb-Edu] for 15 trillion tokens, or 400 for each trillion. For the 8 trillion tokens that remained in Olmo 3 it would require about 3,200 GPU-hours, against about 121,000 if it were applied to all extracted pages.

> **Calculation.** Extraction of one petabyte of raw pages: 1 PB = 1,000,000,000 MB; At 4.55 MB a second: 1,000,000,000 ÷ 4.55 ÷ 3,600 = 61,050 core-hours, or about \$5,000; At 0.56 MB a second: 496,032 core-hours, or about \$43,000

> **Calculation.** The same classifier at two positions in the pipeline: 6,000 GPU-hours ÷ 15 trillion tokens = 400 GPU-hours for a trillion tokens; All pages, at DCLM’s average of 240 trillion tokens on 200 billion pages: 252.6 billion × 1,200 tokens = 303 trillion, or about 121,000 GPU-hours; After filters and deduplication: 8 trillion, or 3,200 GPU-hours

| Step                                               | Measured throughput or cost        | Cost at scale                               |
|:---------------------------------------------------|:-----------------------------------|:--------------------------------------------|
| Heuristic filters, language, and cheap classifiers | 530 documents a second on one core | about \$11,000 for 253 billion pages        |
| Extraction (resiliparse)                           | 4.55 MB a second on one core       | about \$5,000 per petabyte of raw pages     |
| Neural quality classifier                          | 400 GPU-hours per trillion tokens  | about 3,200 GPU-hours for 8 trillion tokens |
| Reading PDFs with a 7B model                       | 4.5 pages a second on one H100     | about 61,000 GPU-hours for a billion pages  |

The experiments by which the steps are chosen cost more than most of the steps themselves. FineWeb’s team trained more than 70 small models, which took an estimated 80,000 GPU-hours on H100s [Penedo et al. 2024, Section 3.1 Experimental setup], and DCLM’s runs took an estimated 1.2 million H100-hours [Li et al. 2024a, Appendix R Account of compute costs]. This cost explains why most of the evidence is limited to models of 1 to 8 billion parameters.

**To remember.** Estimate the cost of a step as its cost per document times the number of documents that reach it, and place an expensive step after the steps that remove most documents.

### Running and verifying the job

A job over a whole crawl runs on many machines at once, and some of them fail. The filtering step of Olmo 3 would occupy 100 machines for about ten hours, and reading a billion pages of PDFs would occupy 1,000 GPUs for about two and a half days. The job is therefore divided into many small tasks, each of which reads a fixed set of input files and writes its own output, so that a failed task can be repeated alone. DataTrove, the library behind FineWeb, works in this way: it records completed tasks, and after a restart it executes only the others [huggingface/datatrove, Installation]. Beam’s PDF pipeline applies the same principle to single pages: a page counts as failed after three unsuccessful repeats [Team et al. 2026c, Section 2.2 Data, ‘Failure Handling’], and such failures lead to the loss of a document only if more than two of its pages are affected.

> **Calculation.** Duration of the two jobs: 1,030 machine-hours ÷ 100 machines = 10.3 hours; 61,306 GPU-hours ÷ 1,000 GPUs = 61 hours, or 2.6 days

The output of such a job is verified in three ways. The counts after each step (§1) show whether a step removed far more or far less than expected, for example after a change of version. Samples of the retained and the removed documents show how a step behaves. FineWeb’s team, for example, tested deduplication across all snapshots together. For an old snapshot, the data that this method retained trained a worse model than the data it had removed, once the latter were freed of duplicates within the snapshot (see Lecture 2.2 §6), and samples confirmed the result: adverts, incoherent keyword lists, and badly formatted text were more frequent in the retained data than in the removed data [Penedo et al. 2024, Section 3.4 Deduplication]. The team then deduplicated only within each snapshot (Penedo et al. 2024). Finally, a small model trained on the output shows whether the data as a whole have improved.

**To remember.** Divide the job into tasks that can be repeated alone, record the version of every step and the count after it, and inspect samples of what each step removed.

When the order of the filters can be changed to save time

The order of heuristic filters affects the total time but often not the result. The Olmo 3 team notes that its heuristic filters are *commutative* and the filter for English takes the most time [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘A.2.1 CommonCrawl’], and therefore recommends placing it last. Commutative means that the order does not change the result. This holds for filters that only remove documents, but not in general for steps that modify a document, such as the removal of single lines. In the team’s own table, the filters on repetition within a document took more time than the language filter, 31.41 [Olmo Team 2025 (Olmo 3), Table 36]% of the total against 14.3%. Such a share also depends on the number of documents that reach a filter, and the filters on repetition ran earlier, on more documents. For one document they took about 1.3 times as long. The slowest filter should therefore be identified by measurement. It need not come last, because the best order also depends on how much each filter removes: the filters on repetition removed about a third of the documents that reached them, the language filter about a ninth.

> **Calculation.** Time of two filters for one document: Documents that reached the filters on repetition: 38.7 + 9.3 + 6.2 + 7.1 + 32.1 = 93.4 billion; Documents that reached the language filter: 38.7 + 9.3 + 6.2 = 54.2 billion; Share of the time for a billion documents: 31.41 ÷ 93.4 = 0.336%, and 14.3 ÷ 54.2 = 0.264%; 0.336 ÷ 0.264 = 1.3; Share of the documents removed: 32.1 ÷ 93.4 = 34%, and 6.2 ÷ 54.2 = 11%

## 8. Summary

**In short.** The preparation reduces hundreds of billions of pages to a few percent of them or fewer. Each step acts as a filter, extraction included, and each removes good data together with bad. Cheap steps usually come first, and every step is evaluated by a trained model and by what it removes. For a long run, retain more data and sort them into tiers, because a strict filter leaves too few unique tokens.

- **The pipeline.** The steps are collection, extraction, heuristic filtering, deduplication, quality classification, and mixing, usually with the cheap steps first. Record the count after each step, because it shows where data were lost (§1).
- **Sources.** A crawl is already a selection, and it changes as sites close and generated text spreads. Add sources such as PDFs and code for content that the web lacks, if they can yield enough tokens (§2).
- **Extraction.** Extract the text again from the raw pages. The extractor determines which tables, code, and formulas survive, and thereby which pages pass the later filters. Reading PDFs with a vision-language model costs about 61,000 GPU-hours for a billion pages (§3).
- **Heuristic filters.** Set the threshold of language identification for each language. Measure the gain and the loss of data of each rule. Separate technical pages before the general rules, and assess personal data by the type of document (§4).
- **Quality classifiers.** A classifier identifies what resembles its examples, so select them for the intended use, and examine its effect on topics, length, form, and generated text. A large model can label a sample for a small one (§5).
- **Strictness.** Divide the tokens the run reads from a source by the unique tokens retained. Much above four epochs, the filter is probably too strict. Sort the data into tiers, and expect a large run to require more data than small experiments suggest (§6).
- **Scale.** The cost of a step is its cost per document times the number of documents that reach it. The experiments by which steps are chosen cost more than most of the steps. Run the job in repeatable tasks, and inspect samples of what was removed (§7).

Every step trades the quality of the data against their quantity, and the right balance depends on the run that will use them.

## 9. Open questions

- **Does a filter selected with small models suit a large one?** The ranking of filters transfers fairly well up to 7 billion parameters. The best strictness does not, and no report read for this lecture varies a single filter at the size of a frontier run.
- **What do the filters remove?** Ablations measure the data that a filter retains. The data it removes, such as dialects, rare topics, long documents, or code, are seldom characterised.
- **What do PDFs contribute?** No study read for this lecture measures the effect of new tokens from PDFs, as distinct from better extraction of documents that were already used.
- **How should generated text be treated?** Detectors can label it, and the usual filters favour it. Microsoft filtered out domains with extensive generated text [MAI-Thinking-1: Building a Hill-Climbing Machine, B.1 Web HTML], but no report read here states how much was removed or retained.
- **How do proprietary pipelines select their data?** The reports of large runs give counts and sometimes the yield of each step, but do not release their classifiers, so their choices cannot be reproduced independently.

## 10. Check yourself

**Explain**

1.  Why does the choice of extractor influence which pages pass the later quality filter?
2.  Why does a quality classifier trained on questions with answers change the topics and the length of the data it retains?

**Estimate**

3.  A vision-language model reads 3 pages a second on one GPU. How many GPU-hours does it require for 500 million pages, and why is the result a lower bound for the real cost?
4.  A run reads 12 trillion tokens from the web. A strict filter leaves 2 trillion unique tokens, a looser one 5 trillion. How many epochs does each filter imply, and which stays within four?
5.  A classifier requires 2 milliseconds of one core per document. What does it cost in core-hours on 100 billion documents, and on the 15 billion left after filters that retain 15%?

**Diagnose**

6.  A model trained on your new corpus is much worse at mathematics than the previous one, although the quality classifier was not changed. Which steps do you examine first, and what do you compare?
7.  The data collected for a small language are mostly in another language. What is the likely cause, and how do you correct it?

**Decide**

8.  Your run will read 20 trillion tokens of web data. Small experiments show that retaining the best 10% of the pool yields the best model. Which threshold do you choose, and how do you evaluate it?

Answers

1.  The filter evaluates only the extracted text. If an extractor omits a table or damages the code of a page, the text becomes short or irregular, and the filter removes a page that was good. Different extractors therefore lead to different sets of pages (§3).
2.  It retains documents that resemble its examples, and some topics, forms, and lengths resemble them more than others. Examples with short answers favour short pages in the form of questions and answers (§5).
3.  500,000,000 ÷ 3 ÷ 3,600 = about 46,000 GPU-hours. Files that are converted and later discarded, pages that have to be read again, and storage add to it (§3).
4.  12 ÷ 2 = 6 epochs, and 12 ÷ 5 = 2.4 epochs. Only the looser filter stays within four (§6).
5.  100,000,000,000 × 0.002 s ÷ 3,600 = about 56,000 core-hours, and on 15 billion documents about 8,300. Running the filters first makes the classifier about seven times cheaper (§7).
6.  The extractor and the heuristic filters: whether formulas are preserved, and whether the rules on symbols or punctuation remove technical pages. Compare the counts after each step, and read samples of the removed pages on mathematics (§3, §4).
7.  The language classifier assigns the small language to a small share of a large, related language. Because the large language has far more pages, these false positives dominate. Set the threshold from the language’s own distribution of confidence, and filter further with word lists (§4).
8.  A looser one than the small experiments suggest, because they read few tokens and seldom have to repeat them. Divide 20 trillion by the unique tokens of each candidate, avoid results much above four, sort the data into tiers, and evaluate the choice at two or three sizes of model and budget (§6).

## 11. Limits of the evidence

**In short.** Nearly all measured effects were obtained with models of 1 to 8 billion parameters, often from one run for each choice and by the team that built the dataset. The large reports give counts but do not release their classifiers. Some costs are our own estimates from measured throughput.

The findings of this lecture rest mainly on data ablations, and three limitations apply to them.

- **Small models.** Most effects were measured with models of 0.4 to 8 billion parameters and at most 1 trillion tokens. The largest controlled experiment on repetition used 12.6 billion parameters (see Lecture 2.3 §2). Gains of one or two points often rest on a single run for each choice, which at the smaller sizes is within the variation between runs.
- **Interested authors.** Most results are reported by the team that built the dataset or the method. The study of generated text was funded by the vendor of its detector.
- **Proprietary pipelines.** The reports of Beam and MAI-Thinking-1 give counts, reasons, and a few thresholds, but not their classifiers, so their choices cannot be reproduced.

Where no source is given, the descriptions of the steps, the order of the pipeline, and the advice on running the job are common engineering knowledge or our own summary. The costs of extraction and of the neural classifier are our estimates from measured throughput, and the size of Olmo 3’s PDF data in pages rests on our assumption of ten pages per file.

**To remember.** Treat a gain of one or two points from a single run of a small model as preliminary, and look for an independent replication before relying on it.

Table of evidence

The main measured results of the lecture are listed with their setting and source.

| Result                                                                                                       | Setting                               | Source                               |
|:-------------------------------------------------------------------------------------------------------------|:--------------------------------------|:-------------------------------------|
| Extraction from raw pages against WET: Core 24.1 and 24.5 against 20.7                                       | 1B-1x, one run each                   | DCLM (Li et al. 2024a)               |
| Union of three extractors: up to 1.47 times the tokens, similar scores (41.3 and 43.1 against 42.6)          | up to 7B, one run each                | Li et al. (Li et al. 2026a)          |
| Threshold set for each language: best range for 7 of 9 languages                                             | 1.5B models                           | FineWeb2 (Penedo et al. 2025)        |
| Rule on punctuation removes about 30% of tokens                                                              | 1.7B, 28B tokens                      | FineWeb (Penedo et al. 2024)         |
| Usual rules remove 80 to 88% of technical tokens                                                             | Beam’s own data                       | Beam (Team et al. 2026c)             |
| fastText classifier: Core 30.2 against 27.5 for heuristics alone                                             | 1B-1x                                 | DCLM (Li et al. 2024a)               |
| Positive examples: Core 41.0 against 35.7 with Wikipedia                                                     | 7B-1x                                 | DCLM (Li et al. 2024a)               |
| FineWeb-Edu: MMLU 33% to 37%                                                                                 | 1.7B, 350B tokens                     | FineWeb (Penedo et al. 2024)         |
| Generated text passes the filters 2.3 and 9.8 times as often                                                 | 10,000 documents, commercial detector | Russell et al. (Russell et al. 2026) |
| Cascade taught by a large model: lowest loss at 1B and 2.9B, after mixing by topic and quality               | up to 2.9B                            | Ryan et al. (Ryan et al. 2026)       |
| Best number of quality tiers grows from three to six with scale                                              | Beam’s series of model sizes          | Beam (Team et al. 2026c)             |
| Cost of heuristic filters, language filter, and cheap classifiers on 252.6 billion documents: about \$11,300 | rented processors                     | Olmo 3 (Olmo Team 2025 (Olmo 3))     |

## Further reading

- Olmo Team, *Olmo 3* (2025), §3.4 and Appendix A.2: a complete open pipeline from crawl to mixture, with counts and cost (Olmo Team 2025 (Olmo 3)).
- Li et al., *DataComp-LM* (2024): controlled comparisons of extraction, heuristic filters, and classifiers (Li et al. 2024a).
- Penedo et al., *The FineWeb Datasets* (2024): a systematic evaluation of heuristic filters, and the classifier of FineWeb-Edu (Penedo et al. 2024).
- Su et al., *Nemotron-CC* (2024): quality tiers and the argument for retaining more data (Su et al. 2024).
- Beam technical report (2026), §2.2: a large pipeline with the yield of each step and the choice of tiers at several scales (Team et al. 2026c).
- Li et al., *Beyond a Single Extractor* (2026): why the extractor also acts as a filter (Li et al. 2026a).
- Ryan et al., *Generative Curation* (2026): a large model as teacher of a cheap cascade (Ryan et al. 2026).

## References

- Albalak et al. 2024. A Survey on Data Selection for Language Models. https://arxiv.org/abs/2402.16827
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- huggingface/datatrove. huggingface/datatrove. https://github.com/huggingface/datatrove
- Li et al. 2024a. DataComp-LM: In search of the next generation of training sets for language models. https://arxiv.org/abs/2406.11794
- Li et al. 2026a. Beyond a Single Extractor: Re-thinking HTML-to-Text Extraction for LLM Pretraining. https://arxiv.org/abs/2602.19548
- Longpre et al. 2024a. Consent in Crisis: The Rapid Decline of the AI Data Commons. https://arxiv.org/abs/2407.14933
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Penedo et al. 2024. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. https://arxiv.org/abs/2406.17557
- Penedo et al. 2025. FineWeb2: One Pipeline to Scale Them All -- Adapting Pre-Training Data Processing to Every Language. https://arxiv.org/abs/2506.20920
- Poznanski et al. 2025. olmOCR: Unlocking Trillions of Tokens in PDFs with Vision Language Models. https://arxiv.org/abs/2502.18443
- Russell et al. 2026. How Much Is an AI Token Worth? Scaling Laws for Wild AI-Generated Web Text. https://arxiv.org/abs/2609.40295
- Ryan et al. 2026. Generative Curation Yields Bigger and Better Data for Pretraining LLMs. https://arxiv.org/abs/2612.02061
- Shum et al. 2025. Predictive Data Selection: The Data That Predicts Is the Data That Teaches. https://arxiv.org/abs/2503.00808
- Soldaini et al. 2024. Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research. https://arxiv.org/abs/2402.00159
- Su et al. 2024. Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset. https://arxiv.org/abs/2412.02595
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- The OLMOCR Project: Building Fully Open OCR using VLMs. The OLMOCR Project: Building Fully Open OCR using VLMs. https://aclanthology.org/2026.acl-demo.62.pdf
- Wettig et al. 2025. Organize the Web: Constructing Domains Enhances Pre-Training Data Curation. https://arxiv.org/abs/2502.10341
- Yu et al. 2024. MATES: Model-Aware Data Selection for Efficient Pretraining with Data Influence Models. https://arxiv.org/abs/2406.06046
- Yu et al. 2025b. Group-Level Data Selection for Efficient Pretraining. https://arxiv.org/abs/2502.14709
- Zhuang et al. 2025. Meta-rater: A Multi-dimensional Data Selection Method for Pre-training Language Models. https://arxiv.org/abs/2504.14194
