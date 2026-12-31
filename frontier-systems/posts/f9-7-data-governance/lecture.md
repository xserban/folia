# Data governance

Source: https://xserban.github.io/folia/frontier-systems/posts/f9-7-data-governance/ · Version 0.17 (2026-12-26) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Dolma 3 pool data card, Dataset Sources], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what has to be known about a document before a model is trained on it, and why it cannot be added later. **It is not legal advice, and no lawyer has reviewed it.** It describes the sources as read up to 24 December 2026. This lecture builds on 9.1, whose example it continues, and on 2.1 and 2.2.*

## Introduction

The training data of a language model were written by other people. The largest web part of the collection from which the pretraining data of Olmo 3 were drawn holds 8.14 trillion tokens in 9.67 billion documents [Dolma 3 pool data card, Dataset Sources]. Each of these documents has an address and an author. Some state on which terms they may be used, some stand on a site that refuses such use, and some describe a person. Data governance is the work of establishing such facts, recording them, and acting on them.

After preprocessing, none of this is visible any more. The document has become a sequence of tokens in a file, and after training its influence is spread over the weights of the model. A question about the document can then be answered only from what was written down before: where it was found, on which day, on which terms, what its site stated for crawlers, and whom it concerns. This lecture asks what has to be known about a document before it is used, why it cannot be added later, and how such questions are decided for billions of documents that nobody can read.

**Running example.** The lecture continues the example of Lecture 9.1, an invented team that tests a new source of mathematical data. One file of this source, file 31, contained 40 of the team’s 1,000 evaluation questions. All 40 stand on a single page of exercises. §1 follows this page from the day on which a crawler fetched it to an objection that arrives on day 60, when three models have already been trained on it. The page, its site, and its history are invented.

**This lecture is not legal advice, and no lawyer has reviewed it.** It describes laws, guidance, and court decisions as they stood in the texts that we held on 24 December 2026, the last day on which sources were read. Many of these matters are under appeal or being amended. Each statement names the jurisdiction, the date, and the state of the matter in the source. Whether a particular use is lawful is a question for a lawyer.

**Outline.** The background explains the terms and the kinds of legal text. §1 follows the one page and shows which field of a record answers which question (Figure 1). §2 turns to a web corpus, in which terms and objections have to be judged by rules, and §3 to the detection of personal data and its errors (Figure 2). §4 compares a removal before and after training (Figure 3). §5 presents court decisions on training with copyrighted works, and §6 the duties to document training data in the European Union. §7 proposes a data policy. The licences of other companies’ models are treated in Lecture 7.7, and the reporting duties of a deployed service in Lecture 8.6.

**To remember.** Record the origin of a document, its terms, any objection, and the persons it concerns when it is collected. Afterwards the page, the site, and the model no longer show them.

## Background: licences, objections, and legal texts

**In short.** A licence is a permission by the rights holder, usually with conditions. That no licence was found is not a permission. An objection, commonly called an opt-out, states that a certain use is refused, and that no objection was found does not mean that anyone agreed. Personal data concern the person described, who is often not the author. Legal texts differ in force: a statute binds, a judgment decides a case, a settlement is an agreement, and a comment by an authority explains its view.

### Licence, reservation, and consent

A *work* is a text, an image, or a program protected by copyright. Its *rights holder* decides who may copy it, unless the law makes an exception. A *licence* is the rights holder’s permission, usually with conditions, for example to name the author or to make no commercial use. A corpus contains many works and is itself a collection, so one licence may apply to the collection and others to the documents in it.

Two exceptions recur in this lecture. In the United States, fair use is a defence that courts decide case by case by weighing four factors, among them the purpose of the use and its effect on the market for the work. In the European Union, Article 4 of Directive (EU) 2019/790 requires the Member States to provide an exception for “reproductions and extractions of lawfully accessible works and other subject matter for the purposes of text and data mining” [Directive (EU) 2019/790, ¶33]. It applies on condition that the use “has not been expressly reserved by their rightholders in an appropriate manner, such as machine-readable means in the case of content made publicly available online” [Directive (EU) 2019/790, ¶35]. This is the reservation of rights, commonly called an *opt-out*. The absence of a reservation is thus one condition of an exception, and not a permission by the owner. Article 3 has a separate exception for scientific research by research organisations and cultural heritage institutions [Directive (EU) 2019/790, ¶27].

*Consent* differs from both: a person who consents has been asked and has agreed.

**To remember.** Keep three findings apart: a permission was given, no refusal was found, and nothing is known.

### Personal data

Personal data are information about an identified or identifiable person, whoever wrote them and whether or not they are secret. The engineering literature often uses *personally identifiable information* (PII) for the narrower class that a program can search for, such as email addresses and telephone numbers. In the European Union the General Data Protection Regulation (GDPR) governs personal data. The European Data Protection Board (EDPB), in which the national supervisory authorities are represented, publishes opinions and guidelines on it.

### What each kind of legal text can establish

A sentence about law is only as strong as the text behind it. The table orders the texts of this lecture by their kind.

| Kind                           | Example in this lecture                        | What it establishes                                                                  |
|:-------------------------------|:-----------------------------------------------|:-------------------------------------------------------------------------------------|
| Statute                        | AI Act, Directive (EU) 2019/790                | binds those whom it addresses, a directive through national law                      |
| Appellate ruling               | *Thomson Reuters v. ROSS*, *Getty*             | decides the appeal                                                                   |
| Ruling at first instance       | *Bartz*, *Kadrey*, *GEMA*                      | decides between the parties, and may be appealed                                     |
| Opinion of an Advocate General | *Like Company*, C-250/25                       | proposes an answer to the Court of Justice, which has not yet decided                |
| Settlement                     | *Bartz*, 2026                                  | an agreement of the parties, here approved by the court, and not a ruling on the law |
| Allegation                     | complaint of a plaintiff                       | what one side claims                                                                 |
| Guidance of an authority       | EDPB, European Commission, US Copyright Office | how the authority reads the law                                                      |
| Voluntary code                 | General-Purpose AI Code of Practice            | commitments of its signatories                                                       |

A ruling also contains remarks on which its result does not depend. The text says so where a quotation comes from such a remark. This classification is ours.

**To remember.** Before citing a legal text, establish its kind, its jurisdiction, its date, and whether it is final.

## 1. One document and its record

**In short.** Five questions have to be answered about a document before it is used: where it was found and when, on which terms, what its site stated for crawlers, whom it concerns, and what was done with it later. The source of the example delivered the address and the date and left the rest open. When an objection arrives on day 60, the record decides whether the team can find the page, its copies, and the models that read it. Most of these facts cannot be established later with certainty, because pages and sites change.

This section follows one page completely, notes the field of a record that answers each question, and then tests the record with an objection.

### Origin

The mathematics source of the example was assembled by another group from a public crawl and consists of 50 files of 0.1 billion tokens each. At the average length of the web documents above, one file holds about 119,000 documents. One of them, in file 31, is a page with 40 exercises of school mathematics and their solutions, published on a site for teaching material. The crawler fetched it on 14 May 2023.

> **Calculation.** Documents in one file: 8.14 trillion tokens ÷ 9.67 billion documents = 842 tokens per document; 0.1 billion tokens ÷ 842 = 119,000 documents

The *address* identifies the page and its site, and every later question about the document begins with it. The *date of the fetch* matters as much, because an address shows different contents, terms, and rules at different times. A third fact is easily lost: *how the copy was obtained*, whether by the team’s own crawler, through a public crawl, by purchase, under an agreement, or from a third party who had it from elsewhere.

These facts form the provenance of the document. The lineage of a model (see Lecture 9.1 §3) leads back to file 31 and its content hash. Provenance continues the chain from the file to the page.

**To remember.** Store the address, the date of the fetch, and the way in which the copy was obtained with every document, and not only for the source as a whole.

### Terms

The mathematics source is offered under an open data licence. The page itself ends with the sentence “These exercises may be copied for teaching. Not for sale.” The program that extracted the text removed this line together with the menu and the footer of the page.

There are thus two statements, about two different objects. The licence of the collection covers the work of assembling it. A licence commonly used for large web corpora, ODC-By, by definition leaves the single documents of a corpus outside its scope [Kandpal et al. 2025, Section 2.1 License due diligence, ‘Use of collection licenses’], as the authors of the Common Pile, a corpus of openly licensed text, point out. The European Commission makes a similar remark about freely available data sets: their free availability does not necessarily mean that no rights exist in their content [European Commission 2025, notice and template for the training summary, 2.1. Publicly available datasets].

A record therefore needs separate fields for the terms of the collection and for the terms of the document, and for the latter also the evidence: the words of the statement, where they stood, and when they were read. Whether the sentence on the page permits the training of a model is a legal question, for which the record preserves the words.

**To remember.** The licence of a collection says nothing about the terms of a document in it. Keep the two apart, and store the words of any statement on the page.

### Rules of the site for crawlers

A website can state in a small text file, *robots.txt*, which crawlers may fetch which of its pages. The standard of 2022, RFC 9309, describes the contents of this file as rules that crawlers “are requested to honor” [RFC 9309, Robots Exclusion Protocol, ¶10] and adds that “these rules are not a form of access authorization” [RFC 9309, Robots Exclusion Protocol, ¶11]. The file is read when a page is fetched, and the operator of the site can change it at any time.

On 14 May 2023 the file of the site contained no restriction. Since October 2024 it has refused several crawlers that collect data for AI models, among them the public crawl from which the source was assembled. The source was assembled in 2025 from the older crawl, so the page was included. Nothing in file 31 indicates that the site now refuses such use.

Whether the later refusal concerns the earlier copy is disputed (§2). In either case the team must know of it. The record needs the rules as they stood on the day of the fetch, the rules at the latest check, and both dates. A site can also state restrictions in its terms of service, as ordinary prose.

**To remember.** Record what the site stated for crawlers together with the date, and state which signals were not examined.

### Persons

The page shows an email address for corrections, and it names two pupils and their school beside a solution that they contributed. A filter replaced the email address by a marker. It did not detect the names, because it searches for formats only.

The names are personal data, although no secret is disclosed and the page was public. The pupils did not write the page, and an agreement with its author would not settle their interests. The record needs two entries: which detector ran, in which version, and what it did at this document. Without the second entry, a fault found in the detector later means that all documents have to be processed again.

**To remember.** A person described on a page has an interest of their own. Record the detector and its version, and mark each document that it changed.

### The record

Figure 1 shows the resulting record of the page with ten fields, as the source delivered it and as a team could write it at the time of collection and check it once more before use.

**Figure 1.** The record of the exercise page. As the source delivered it, two of ten fields are filled for the page itself, three are known only for the source as a whole, and five are empty. *Try:* choose the question “An objection arrives” and see which of the fields that it needs are empty. Then switch to the record written at collection, to which the latest check of the crawler rules was added before day 1. *Simplified:* the page is invented and the list of ten fields is ours, not a standard.

An empty field can mean that nothing was found or that nobody looked. The entries “none found”, with the date and the method of the search, and “not examined” distinguish the two.

**To remember.** Write “none found” or “not examined” in place of an empty field, so that a later reader can tell the result of a search from its absence.

### An objection after the training

On day 60 a message arrives. The author of the exercises has learned that the page is part of the mathematics source, objects to its use, and asks that it be removed from the data and from the models. By then runs M and N have read the page, and run F has continued from the last checkpoint of M (see Lecture 9.1 §1). The page is no longer in the central store: on day 15 it was removed there because it contained evaluation questions, and file 31 became shorter under the same name. The old copy on the training servers was locked on day 46, but not deleted (see Lecture 9.5 §1).

The team has to answer five questions.

| Question                                                      | Where the answer stands                     | Result                                                           |
|:--------------------------------------------------------------|:--------------------------------------------|:-----------------------------------------------------------------|
| Do we hold the page?                                          | address in the files                        | central store: no. Training servers: yes                         |
| Which models read it?                                         | run records (see Lecture 9.1)               | M and N directly, F through M                                    |
| Do we hold copies from other sites?                           | list of duplicates dropped in deduplication | unknown, no such list was kept                                   |
| What did the page and its site state on the day of the fetch? | terms of the document, rules for crawlers   | unknown without the record                                       |
| Who is asking, and for what?                                  | the message                                 | the author of the exercises, who is not the operator of the site |

With the record, the team can act on the same day: take the page out of use in the second copy, search for its text at other addresses, add it to a list of exclusions that is applied to every new source, and state which models are concerned.

Deduplication keeps one copy of a repeated text and drops the others (see Lecture 2.2 §4). If the objection comes from a site whose copy was dropped, a search for its address finds nothing, although the text is in the corpus under another address.

**To remember.** An objection reaches every copy of the file, every copy of the text, and every model that read it. Each of the three is found only through a record.

### What can be recovered later

On day 60 a team without records can reconstruct only a part of them.

| Fact                   | On the day of collection   | On day 60                                                                                                    |
|:-----------------------|:---------------------------|:-------------------------------------------------------------------------------------------------------------|
| Address and date       | known to the crawler       | lost, if they were not stored with the text                                                                  |
| Terms on the page      | visible on the page        | the page may have changed, and extraction has removed the line. An archive of the crawl may still contain it |
| Rules for crawlers     | in the site’s file         | the file shows the present rules. Earlier versions exist only where an archive stored them                   |
| Personal data replaced | known to the detector      | not known, if the replacements were not marked                                                               |
| Copies dropped         | known to the deduplication | not known, if their addresses were not kept                                                                  |

For an audit of 14,000 web domains, Longpre and co-authors collected earlier versions of robots.txt files from a public archive of the web. The archive has temporal gaps [Longpre et al. 2024a, Section 3.1 The Rise of Restrictions on Open Web Data], and domains that could not be retrieved [Longpre et al. 2024a, Section 3.1 The Rise of Restrictions on Open Web Data] had to be left out.

With 300 bytes for each document, which is our assumption, the records of all 9.67 billion web documents would occupy about 2.9 TB, less than a tenth of the text.

> **Calculation.** Size of the records: 9.67 billion documents × 300 bytes = 2.9 TB; Text: 8.14 trillion tokens × 4 bytes = 33 TB; 2.9 ÷ 33 = 9%

**To remember.** A record describes a moment. Write it when the document is collected, because the page and the site will change, and preprocessing removes what the text still showed.

## 2. Terms and objections by rule

**In short.** One reader would need about 300 years for the web pages of one collection, so terms and objections are judged by programs. A program finds a licence only where it is stated in a form that it knows, and a corpus restricted to known terms is therefore built from selected sources. Objections in robots.txt can be applied automatically, but they name crawlers and addresses, not works. Between 2023 and 2024 they became frequent: English corpora filtered by the files of 2024 or 2025 lose about 5% to 8% of their tokens. The objection does not reach copies at other addresses, and it is disputed whether it reaches copies made earlier.

For the web part of a corpus a program has to answer the questions of §1, and its answers contain errors.

### From a reader to a rule

At one second for each page, a single reader without a pause would need about 306 years for the 9.67 billion web documents of the introduction. At this scale every decision about a document is made by a *rule*, a program that sorts documents by features that it can compute.

> **Calculation.** Time to read the web documents once: 9.67 billion documents × 1 second = 9.67 billion seconds; One year: 365.25 days × 86,400 seconds = 31.6 million seconds; 9.67 billion ÷ 31.6 million = 306 years

| What has to be known | A rule that a program can apply                                            | What the rule misses                                                 |
|:---------------------|:---------------------------------------------------------------------------|:---------------------------------------------------------------------|
| Terms                | search for statements of a licence, or admit only sources with known terms | terms shown as an image or in prose, false statements                |
| Objection            | read robots.txt for a list of crawler names                                | objections in terms of service, by message, or by blocking a crawler |
| Persons              | search for formats such as email addresses                                 | names and descriptions                                               |
| Later removal        | compare addresses with a list of exclusions                                | copies at other addresses                                            |

The last column decides what a developer can truthfully say. “We removed the pages whose robots.txt file of January 2025 refused one of these crawlers” is a statement that somebody else can check.

**To remember.** State a decision about data as a rule with its version, its date, and the cases that it does not detect.

### Licences

The authors of the Common Pile tried to detect openly licensed web pages automatically. A search for the words “CC BY” overlooks a very large amount of such text, because the licence is very often shown as a picture [Kandpal et al. 2025, C.1 Why we can’t always trust automatic license detection, ‘There are many ways to say th…]. They concluded that they knew as yet no automatic method that recognises licensed text reliably [Kandpal et al. 2025, C.1 Why we can’t always trust automatic license detection, ‘Licensing signals can be nois…] and resorted to manual review. A statement that is found can also be false. The authors use the term *license laundering* for the case that somebody, usually not the rights holder, passes on a protected work under a wrong licence [Kandpal et al. 2025, Section 2.1 License due diligence, ‘License laundering’].

Two strategies follow. A corpus of known terms starts from a list of sources, such as an encyclopaedia or an archive of public documents, and admits nothing else. A web corpus admits pages of unknown terms, and its developers rely on exceptions of the law or on the absence of an objection.

Three audits: missing labels, and restrictions of the sources behind a data set

Labels on platforms do not replace this work. In 2023 the Data Provenance Initiative looked up the licences of more than 1,800 data sets, most of them for fine-tuning, and compared them with the labels on three platforms. A label was missing for 72% of the data sets on GitHub, 69% on Hugging Face, and 70% on Papers with Code [Longpre et al. 2023, Table 2]. The audit recorded what the creators had stated, not whether they were entitled to grant the licence.

A second audit by the same initiative followed the terms one step back, to the sources from which each of nearly 4,000 data sets of text, speech, and video had been made. Of the text data sets, 25% carried a non-commercial licence [Longpre et al. 2024b, Section 3.2 Inconsistent Use Restrictions, ‘Data source terms are much more restrictive t…]. Counted in tokens, 99.8% had a source with some restriction to non-commercial use [Longpre et al. 2024b, Section 3.2 Inconsistent Use Restrictions, ‘Data source terms are much more restrictive t…], for text often because they were the output of models, by OpenAI or others, with a non-compete clause [Longpre et al. 2024b, Section 3.2 Inconsistent Use Restrictions, ‘Data source terms are much more restrictive t…]. Lecture 7.7 discusses such clauses.

NEXUS, a system of LG AI Research, follows these links automatically. Of 2,852 data sets whose own licence permits commercial use, it judged 605 (21%) permissible [Kim et al. 2025b, Abstract] once the terms of their sources were included. This is the classification of a system and not a ruling.

These are collections made for training. The percentages do not describe web crawls.

**To remember.** Follow the terms of a data set back to its sources, because restrictions can be lost at each step.

**To remember.** Decide first what happens to a document whose terms are unknown. In a web corpus this rule applies to most documents.

### Objections in robots.txt

The file robots.txt is the one objection that a pipeline can read at scale. It has three limits. It *names crawlers*, so a site has to list every program that it wants to refuse, or refuse all of them, including search engines. It *speaks of fetching*, and only indirectly of the use of the data. And it *belongs to the operator of the site*, who is often not the author: the US Copyright Office observes that owners of copyright in many cases do not control the platforms that show their works [US Copyright Office 2025, Part 3 (pre-publication), C. Analysis and Recommendations].

In the audit of 14,000 domains, about 1% of the tokens of three corpora were restricted in mid 2023, and 5% to 7% in April 2024 [Longpre et al. 2024a, Section 3.1 The Rise of Restrictions on Open Web Data]. A token counts as restricted if the file closed the entire site to at least one of the AI developers examined. Among the largest and most important domains the share was 20% to 33% [Longpre et al. 2024a, Section 3.1 The Rise of Restrictions on Open Web Data]. If the rate for all domains also held for the 8.14 trillion web tokens of Olmo 3, it would concern 0.41 to 0.57 trillion tokens.

> **Calculation.** Tokens concerned at the rate of the audit: 5% of 8.14 trillion = 0.41 trillion; 7% of 8.14 trillion = 0.57 trillion

The file does not contain every objection. In the same audit, 45% to 55% of the tokens came from sites whose terms of service restricted the use of the data in some form [Longpre et al. 2024a, Section 3.1 The Rise of Restrictions on Open Web Data]. This count is wider, since it includes restrictions on commercial use and on redistribution. A recital of Directive (EU) 2019/790 names “metadata and terms and conditions of a website or a service” [Directive (EU) 2019/790, t19] among the machine-readable means of a reservation. A pipeline that reads only robots.txt leaves open whether it has missed such reservations.

An objection also has to be obeyed, and nothing in the file enforces this. In controlled tests some crawlers followed it and others did not, and results for the same company differed between products and tests (box).

Three tests of crawlers and assistants

Liu and co-authors operated two test sites from September 2024 to March 2025 and recorded which crawlers fetched robots.txt and followed it. Lopez-Fonseca and co-authors tested ten assistants in 2026, in one configuration each, with 200 trials in total. Hartmann and co-authors published 24 invented profiles and queried six services through their programming interfaces for 120 days in 2026. The last two tests concern pages that are fetched to answer a question, not training. The last column gives the share of answers that contained the content when the address of a page was given, for pages without and with a refusal.

| Company or product | Crawlers for training or search, 2024 to 2025 | Assistant, 2026, consumer product | Assistant, 2026, address given |
|:-------------------|:----------------------------------------------|:----------------------------------|:-------------------------------|
| Amazon             | followed the file                             | not tested                        | not tested                     |
| Anthropic          | followed the file                             | followed the rules                | 100%, with a refusal 33.1%     |
| Apple              | followed the file                             | not tested                        | not tested                     |
| ByteDance          | fetched the file and did not follow it        | not tested                        | not tested                     |
| DeepSeek           | not observed                                  | fetched disallowed pages          | not tested                     |
| Google             | not observed                                  | fetched disallowed pages          | 64.0%, with a refusal 0.3%     |
| Diffy Chat         | not observed                                  | fetched disallowed pages          | not tested                     |
| Meta               | followed the file                             | not tested                        | not tested                     |
| Microsoft Copilot  | not observed                                  | fetched disallowed pages          | not tested                     |
| Mistral            | not observed                                  | followed the rules                | 17.5%, with a refusal 5.8%     |
| OpenAI             | followed the file                             | fetched no page, allowed or not   | 51.5%, with a refusal 0.1%     |
| Perplexity         | not observed                                  | mostly followed the rules         | 67.4%, with a refusal 0.3%     |
| Qwen               | not observed                                  | fetched disallowed pages          | not tested                     |
| xAI                | not observed                                  | fetched disallowed pages          | 94.0%, with a refusal 90.7%    |

Sources: the crawlers [Liu et al. 2024e, 5.2. Results, ‘5.2.1. Passive Measurement’], among which the crawler of Common Crawl also followed the file, while a further crawler of OpenAI, used by its assistant, came once without fetching it, although it and the crawler of Meta’s assistant followed the file [Liu et al. 2024e, 5.2. Results, ‘5.2.2. Active Measurement’] when the authors triggered them; the consumer products [Lopez-Fonseca et al. 2026, Section 6.2 Results, ‘6.2.2 Assistants accessing disallowed resources’]; the answers with a given address [Hartmann et al. 2026, §4.1, ¶2]. In the last column a refusal stood either in robots.txt or in a tag inside the page, which must be fetched to be read. Anthropic’s 33.1% were all tagged pages, and none was refused in robots.txt [Hartmann et al. 2026, §4.1, ¶2]. Without an address, xAI’s service was the only one that returned pages refused in robots.txt [Hartmann et al. 2026, §4.1, ¶2], and it and Anthropic’s returned content of tagged pages in 9.8% and 4.1% of the queries [Hartmann et al. 2026, §4.1, ¶2].

The two tests of 2026 disagree on Google’s assistant. They used different products and models, and whether this explains the difference is not established. The authors of the first test add that such access “does not, by itself, establish that the access was unauthorized or unlawful” [Lopez-Fonseca et al. 2026, Section 2.5 The Robots Exclusion Protocol and the Governance of Crawling].

**To remember.** The result of such a test holds for one product at one time. Test your own crawler and the suppliers of your data.

**To remember.** A rule on robots.txt shows that no refusal stated there was ignored. It does not show that anyone agreed, or that no objection was stated elsewhere.

### The date of an objection

Corpora combine the crawls of many years, so many copies are older than the objections. Common Crawl follows robots.txt, but it applies the restrictions only while it crawls [Fan et al. 2025, Section 3 Data Inspection]. Does a refusal of October 2024 concern a copy of May 2023, as in the example? The texts that we hold give different answers.

- **Applied to later fetches only.** A draft of the Internet Engineering Task Force (IETF) of August 2026 states that a change of robots.txt has no retroactive effect on resources [IETF draft, attaching AI preferences, August 2026, Associating AI Usage Preferences with Content in HTTP]. It is a draft and has no force as a standard.
- **Applied to all earlier copies.** The developers of Apertus fetched the files of about two million domains in January 2025, and everything that these files blocked was deleted from all crawls of 2013 to 2024 [Apertus team 2025, Section 3.1 Data Compliance, ‘3.1.1 Consent: robots.txt with Hindsight’], with an estimated loss of about 8% of the English and 4% of the multilingual tokens [Apertus team 2025, Section 3.1 Data Compliance, ‘3.1.1 Consent: robots.txt with Hindsight’]. Fan and co-authors did the same with another corpus and also lost 8% of the tokens [Fan et al. 2025, Section 3 Data Inspection].

Directive (EU) 2019/790 makes its exception depend on a reservation. The passages held here do not say what a reservation made after a copy means for that copy.

**To remember.** Store the signal of the day of the fetch and that of the latest check, each with its date, and state which of them the corpus follows.

### Copies at other addresses

An objection by address removes addresses and not texts. In their corpus, already filtered by robots.txt, Fan and co-authors simulated the case in which every news publisher objects. Removing the remaining articles of 1,158 publishers took away about 4% of the tokens [Fan et al. 2025, Section 5.2 Compliance Gap Measured from Training from Scratch, ‘What If All News Publish…]. Removing the passages that other sites had copied from news articles took away a further 14% [Fan et al. 2025, Section 5.2 Compliance Gap Measured from Training from Scratch, ‘What If All News Publish…]. The paper does not report how much of the 14% was matched wrongly or was only a short quotation, so the search for copies is itself a rule with unknown errors.

**To remember.** When an author objects, search for the text and not only for the address, and report how much was removed by each step.

Newer signals, and pictures

Several proposals state a preference about *use* and not about fetching. TDMRep, a report of a W3C community group of May 2024 that is not a W3C standard, lets a site state a reservation for text and data mining with a field set to 1 [TDMRep, W3C community group report 2024, ¶30]. A working group of the IETF drafts a vocabulary with a category for AI training. By the draft of 14 December 2026, which does not reflect a consensus of the group, compliance would include passing on the preferences for the training data with every distribution of the model [IETF draft, AI preferences vocabulary, December 2026, A Vocabulary For Expressing AI Usage Preferences].

A picture has two addresses, that of the page on which it appears and that of the server that stores it. The objection of a site is stated for the first, whereas image data sets often record only the second. The developers of Apertus 1.5 report that in this case objections stated for a domain cannot be applied for technical reasons [Apertus et al. 2026, Section 3.1 Pretraining Data, ‘3.1.1 Compliance and Provenance’]. Where the page is recorded, the rule for unknown domains decides nearly everything: admitting only domains in the list of robots.txt files that the developers had collected for the text corpus FineWeb would discard about 96% of one collection, while excluding only known refusals removes about 2% [Apertus et al. 2026, Section 3.1 Pretraining Data, ‘3.1.1 Compliance and Provenance’]. They used the second rule.

**To remember.** For a picture, store the address of the page as well as that of the file, since an objection is stated for the page.

## 3. Personal data by rule

**In short.** Email addresses and telephone numbers are detected with patterns, because larger models are too slow for trillions of tokens. In one measured corpus 77% of the strings flagged as email addresses were real, and 22% of those flagged as telephone numbers of the United States and Canada. Over a trillion tokens this means millions of harmless strings altered. How many real ones remain is mostly unknown, since nobody has marked them all in a web corpus. A page that describes a person without a formatted identifier is not detected by patterns at all.

A model can repeat what it was trained on, personal data included. In a sample of 483 instances from the Pile, a mixed corpus of 383 billion tokens, the model Pythia-6.9b reproduced 13.6% verbatim [Subramani et al. 2026, Abstract] when it was given the words that preceded them. The authors tested one family of models, of up to 6.9 billion parameters. Developers therefore search for such data before training.

### Patterns and their precision

Web corpora are mostly searched with *patterns*, fixed descriptions of a format, sometimes with checks of the context. Trained taggers and language models can also find names, but they are far slower (see Lecture 2.1 §4). A pattern is judged by two shares: precision, the share of flagged strings that are truly of the kind sought, and recall, the share of the true ones that are flagged (see Lecture 2.2, Background).

The precision can be estimated by drawing a sample of flagged strings and reading them. Subramani and co-authors did so in 2026 for patterns that they ran over the Pile.

| Kind                                       |      Flagged | Estimated real | Precision |
|:-------------------------------------------|-------------:|---------------:|----------:|
| Email address                              | 16.4 million |   12.6 million |       77% |
| IP address                                 |  7.8 million |    4.4 million |       57% |
| Telephone number, United States and Canada |  1.3 million |   0.28 million |       22% |

The counts are from the paper [Subramani et al. 2026, Table 1], and the precision is their ratio. Ten digits can also be a part number or a measurement, whereas a string with the form of an email address is rarely anything else (our explanation). An earlier study of web pages found 67.5% for telephone numbers and 74.5% for email addresses [Subramani et al. 2023, Section 4.3 Evaluating a Large Random Sample of PI Detections] with other patterns.

> **Calculation.** Precision of the three patterns: Email: 12,623,478 ÷ 16,389,977 = 77%; IP address: 4,411,309 ÷ 7,801,628 = 57%; Telephone: 278,332 ÷ 1,275,862 = 22%

**To remember.** A precision belongs to one set of patterns on one corpus. Draw a new sample before applying it to another.

### Errors in a trillion tokens

The calculation takes three steps, here for email addresses in one trillion tokens, at the rate of the Pile.

- **Flagged.** 16.4 million strings in 383 billion tokens correspond to 42.8 million in a trillion.
- **Flagged wrongly.** Of these, 77% or 33.0 million are real. The other 9.8 million are harmless strings that are replaced nevertheless.
- **Missed.** This number requires the recall. If the pattern finds 90% of the real addresses, the 33.0 million are 90% of all, and 3.7 million remain in the corpus. If it finds half, 33.0 million remain. [Calculation: Email addresses in one trillion tokens: Flagged: 16,389,977 ÷ 0.383 = 42.8 million; Real: 12,623,478 ÷ 0.383 = 33.0 million; Wrong: 42.8 − 33.0 = 9.8 million; Missed at a recall of 90%: 33.0 × 0.10 ÷ 0.90 = 3.7 million; Missed at a recall of 50%: 33.0 × 0.50 ÷ 0.50 = 33.0 million]

**Figure 2.** A detector that is right three times in four alters millions of harmless strings in a trillion tokens, and the number it leaves behind depends on a recall that was not measured. The first state shows email addresses at an assumed recall of 50%. *Try:* raise the recall to 90%. The bar of the missed items shrinks, while the other two do not change, so a study of precision alone cannot show the difference. Then switch to telephone numbers, where most flagged strings are something else. *Simplified:* one detector on one corpus, scaled in proportion to the tokens.

Figure 2 shows why the third step matters most. Neither study measured the recall. The earlier one gives the reason: it needs data in which all personal information is marked, which the authors lacked [Subramani et al. 2023, Section 4.3 Evaluating a Large Random Sample of PI Detections]. A report that states a precision of 99% is therefore compatible with a corpus that still contains most of its personal data.

Where recall was measured: source code

For the training data of StarCoder, 1,399 paid workers marked personal data in 12,000 files of source code. On files held out for the evaluation the developers measured precision and recall, in per cent.

|                                      | Email address |  IP address   |      Key      |
|:-------------------------------------|:-------------:|:-------------:|:-------------:|
| Patterns, precision and recall       | 96.2 and 97.5 | 71.3 and 87.7 | 3.6 and 49.2  |
| Trained tagger, precision and recall | 97.7 and 98.9 | 90.1 and 93.9 | 62.4 and 80.8 |

The values are from Table 8 of the report [Li et al. 2023a, Table 8]. Two facts favour the patterns. The email pattern was revised during the evaluation on this benchmark [Li et al. 2023a, Section 4.3 PII detection model, ‘Comparison against regex baseline’], and 7,100 of the 12,000 files had been selected with such patterns. The values hold for source code and not for prose.

**To remember.** A measured recall requires completely annotated files, and it holds for the kind of data that was annotated.

**To remember.** Report a detector with its version, the number of flagged items, the precision with the size of its sample, and the recall or the words “not measured”.

### Persons without an identifier

A page can name an illness, an employer, and a town without containing anything that a pattern would match. The Olmo 3 team therefore classified its PDFs by the type of document (see Lecture 2.1 §4). The report gives no precision or recall for this step, and it covered the PDFs and not the web pages. For web pages, names and descriptions remain in most corpora. The card of the web corpus FineWeb says so openly: the corpus very probably contains some personally identifiable information [FineWeb data card, Personal and Sensitive Information].

**To remember.** “Personal data removed” should read “these formats replaced”. Say which kinds were not searched for.

## 4. After the training

**In short.** Before training, a document is removed by a pass over files. Afterwards there is no place in the weights at which it is stored and could be deleted, and the reliable remedy is to train again without it. For a published model of 32 billion parameters, the training up to a first fine-tuning took more than a million GPU-hours. For personal data, the supervisory authorities of the European Union may, in the opinion of their board, order the erasure of a data set or of a model in certain cases. The day on which an objection becomes known therefore decides what it costs to honour it.

The team of §1 can remove the exercise page from its files on day 60. The author, however, also asked for its removal from the models.

### Weights are not files

Cooper and co-authors state the difference: an entry can be deleted from a database, whereas the parameters of a model offer no clean way to find, target, and remove one piece of information. [Cooper et al. 2024, Section 1 Introduction] Every training step changes all weights a little, and later steps build on the change. What remains is to train a new model [Cooper et al. 2024, Section 1 Introduction] on data without the document. Even this guarantees nothing about the outputs of the model [Cooper et al. 2024, Section 1 Introduction], because the same content may stand in other documents. Methods called *unlearning* adjust existing weights instead. How well they work is outside this lecture.

**To remember.** A document can be removed from a corpus, but not from a model that has read it. The reliable remedy is a new training run.

### The cost by day

Figure 3 shows for the example what a removal requires, depending on the day on which the objection arrives.

**Figure 3.** The later an objection arrives, the more models have read the page. On day 60 the page has to be removed from one remaining copy, and three models are concerned. *Try:* move the objection to day 0 and to day 10. The work on the files hardly changes, while the number of models to be trained again falls to none and to one. *Simplified:* invented example. The figure counts what a removal from the models would require and does not say whether it is owed.

Before day 1, the file is rewritten in both copies, which takes minutes. On day 60 runs M and N would have to be repeated, 192 GPU-hours or three hours of the whole cluster, and run F as well, because it continues from M. The saved checkpoints can be evaluated again without the 40 questions, which corrects the scores but not the weights.

> **Calculation.** Repetition of runs M and N: 2 runs × 96 GPU-hours = 192 GPU-hours; 192 ÷ 64 GPUs = 3 hours of the whole cluster

The training of the shared base of Olmo 3 32B, from pretraining to a first stage of fine-tuning, took 1,120,912 GPU-hours [Morrison et al. 2026, Table 2]. The most expensive filter in this lecture, StarCoder’s trained tagger, needed 800 GPU-hours for 815 GB [Li et al. 2023a, Section 4.3 PII detection model, ‘Compute resources’]. For the about six trillion pretraining tokens [Olmo Team 2025 (Olmo 3), Section 2.1 Base Model Training] of the Olmo model this would be about 24,000 GPU-hours, so training again costs nearly 50 times as much as the most expensive filter.

> **Calculation.** A filter against a new training run: 6 trillion tokens × 4 bytes = 24 TB; 24 TB ÷ 815 GB × 800 GPU-hours = 23,558 GPU-hours; 1,120,912 ÷ 23,558 = 48; The training includes the stages up to a first fine-tuning and ran on H100 GPUs, the filter on A100, so the ratio is a rough one

The cost of the new run does not depend on how much is removed. Two rules follow (our view). *Collect objections and apply them together* before the next model that is trained from scratch, with a last check immediately before the start, unless an authority or a court orders otherwise. And *keep the version of the corpus for every model*, including the model from which it was continued, so that it can be stated which models an objection concerns.

**To remember.** Check the final list of documents against all objections immediately before a long run. The check costs little then, whereas an objection that is overlooked can later be honoured in the weights only by a new run.

### What a data protection authority can order

For personal data in the European Union, the GDPR gives persons rights of their own. If somebody makes a request under it, for example for erasure, the controller, that is, the body that decides about the purposes and means of the processing, has to inform the person about the action taken “without undue delay and in any event within one month” [Regulation (EU) 2016/679, GDPR, ¶92], a period that can be extended by two months where necessary.

The EDPB addressed models in its Opinion 28/2024 of 17 December 2024. An opinion guides the national authorities, and it is neither a statute nor a judgment.

- **A model can itself contain personal data.** Models trained with personal data “cannot, in all cases, be considered anonymous” [EDPB Opinion 28/2024, Executive summary]. Whether one is anonymous is assessed case by case.
- **The measures can reach the model.** If an infringement has been found, the authorities may order measures. These may include “erasing part of the dataset that was processed unlawfully or, where this is not possible, depending on the facts at hand, having regard to the proportionality of the measure, ordering the erasure of the whole dataset used to develop the AI model and/or the AI model itself” [EDPB Opinion 28/2024, Section 3.4 On the possible impact of an unlawful processing in the development of an AI…].

The opinion also names a precaution. Among the measures that can count in a developer’s favour is the exclusion of websites, or parts of them, that clearly object to scraping and the reuse of their content for AI training data [EDPB Opinion 28/2024, 102. Measures that facilitate the exercise of individuals' rights], for example by respecting robots.txt. Guidelines of the same board on web scraping, adopted on 7 July 2026 in a version for public consultation, add that the absence or non-applicability of such a file “does not amount to consent within the meaning of the GDPR” [Guidelines 03/2026 on web scraping in the context of generat, Consent].

Whether the right to erasure in Article 17 GDPR extends to the weights of a trained model is, in the words of Cooper and co-authors, still very much up for debate [Cooper et al. 2024, Section 2 Background and motivations for machine unlearning]. The texts held here do not settle it.

**To remember.** A developer who can show which documents are affected and which models read them can answer a request precisely. Without a record, neither can be stated.

## 5. Copyright in court

**In short.** No single answer has emerged on training with copyrighted works. In the United States two judges of one court ruled for the developers on training in June 2025, on different grounds, and one of them did not accept a library of pirated copies as a fair use and ordered a trial, before the parties settled. A court of appeals held in September 2026 that training a competing search engine was not a fair use. In Munich a court of first instance held that models which had memorised song lyrics contained reproductions of them, and in London the Court of Appeal held that certain model weights were not an infringing copy. The Court of Justice of the European Union has not yet answered. The rulings depended on facts, several of which a pipeline can record, such as how a copy was obtained.

No decision held for this lecture says in general whether training on copyrighted data is allowed. Each concerns certain copies, a certain system, and one jurisdiction. This section reports them in the same form for every company: the dispute, what was decided, and what was not. Words in quotation marks are those of the court. The lecture was drafted with a model of Anthropic, which is a party in one of the cases described here and in one of the proceedings in the box.

| Case                             | Court                                | Dates of the texts read                     | State in these texts                                                                  |
|:---------------------------------|:-------------------------------------|:--------------------------------------------|:--------------------------------------------------------------------------------------|
| *Bartz v. Anthropic*             | N.D. California                      | 23 June 2025, 17 October 2025, 20 July 2026 | ruling of first instance without a trial, then a settlement, which the court approved |
| *Kadrey v. Meta*                 | N.D. California                      | 25 June 2025, 25 March 2026                 | ruling of first instance without a trial, two claims pending                          |
| *Thomson Reuters v. ROSS*        | Court of Appeals, Third Circuit      | 29 September 2026                           | ruling on appeal on two questions, before the end of the case                         |
| *Getty Images v. Stability AI*   | Court of Appeal, England and Wales   | 10 December 2026                            | ruling on appeal, appeal dismissed                                                    |
| *GEMA v. OpenAI*                 | Landgericht München I, Germany       | 11 November 2025                            | ruling of first instance, appeal lodged                                               |
| *Like Company v. Google Ireland* | Court of Justice of the EU, C-250/25 | 3 April 2025, 3 November 2026               | opinion of an Advocate General, not decided                                           |

### Three cases in the United States

**Bartz v. Anthropic.** *The dispute.* Three authors sued over copies of their books, later on behalf of a *class*, that is, of a defined group of rights holders. Anthropic had bought and scanned some books. By the account of the court, which at this stage took the authors’ version of the facts [Bartz v. Anthropic, order of 23 June 2025, CONCLUSION], it could have bought books from the start, but “preferred to steal them” [Bartz v. Anthropic, order of 23 June 2025, Case 3:24-cv-05417-WHA Document 231 Filed 06/23/25 Page 2 of 32] to avoid what its chief executive called “legal/practice/business slog”. It “downloaded over seven million pirated copies of books, paid nothing, and kept these pirated copies in its library even after deciding it would not use them to train its AI” [Bartz v. Anthropic, order of 23 June 2025, (ii) The Pirated Library Copies]. They came from collections on the internet named LibGen and PiLiMi, and smaller numbers from Books3. Parts of the three were used to train different language models [Bartz v. Anthropic, order of 23 June 2025, Case 3:24-cv-05417-WHA Document 231 Filed 06/23/25 Page 5 of 32].

*Decided.* On 23 June 2025 the judge ruled by summary judgment, a decision without a trial, on each use separately. The use of the books for training was “exceedingly transformative and was a fair use” [Bartz v. Anthropic, order of 23 June 2025, Case 3:24-cv-05417-WHA Document 231 Filed 06/23/25 Page 9 of 32]. The scanning of bought books was a fair use for another reason: the printed copy had been bought and was destroyed, and its digital successor was not passed on [Bartz v. Anthropic, order of 23 June 2025, 5. OVERALL ANALYSIS]. For the library of pirated copies he refused Anthropic summary judgment. These copies “were not justified by a fair use. Every factor points against fair use.” [Bartz v. Anthropic, order of 23 June 2025, 5. OVERALL ANALYSIS] He announced a trial [Bartz v. Anthropic, order of 23 June 2025, CONCLUSION] on them. A later opinion of the court, on the settlement, calls the authors’ case on the downloads strong, but their success at a trial not certain [Bartz v. Anthropic, opinion of 17 October 2025, (i) The Churchill Implied Factors], and describes the library as “not a fair use, at least not on the summary judgment record” [Bartz v. Anthropic, opinion of 17 October 2025, (i) The Churchill Implied Factors].

*Not decided.* Liability for the pirated library, and for copies made from library books but not used for training [Bartz v. Anthropic, order of 23 June 2025, 5. OVERALL ANALYSIS]. On these the judge found too little evidence and wrote that Anthropic “has dodged discovery” [Bartz v. Anthropic, order of 23 June 2025, 5. OVERALL ANALYSIS], the disclosure of evidence. Before the trial the parties settled, and on 20 July 2026 the court approved the settlement [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, SAN FRANCISCO DIVISION], with a fund of \$1.5 billion [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, 2. Rule 23(e)(2)], and dismissed the action [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, III. CONCLUSION]. The settlement is an agreement and not a finding. Anthropic has to destroy the files downloaded from LibGen and PiLiMi and all copies that derive from them [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, Case 4:24-cv-05417-AMO Document 680 Filed 07/20/26 Page 16 of 23], subject to duties to preserve them [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, Case 4:24-cv-05417-AMO Document 680 Filed 07/20/26 Page 16 of 23].

**Kadrey v. Meta.** *The dispute.* Thirteen authors sued Meta for downloading their books from “shadow libraries” such as LibGen and training its Llama models on them. By the account of the court, Meta had failed to acquire licences, and in spring 2023, after an escalation to its chief executive, “decided to just use the works acquired from LibGen as training data” [Kadrey v. Meta, order of 25 June 2025, B]. It then gave up seeking licences [Kadrey v. Meta, order of 25 June 2025, B] and in early 2024 also downloaded Anna’s Archive, a collection of several such libraries [Kadrey v. Meta, order of 25 June 2025, B].

*Decided.* On 25 June 2025 another judge of the same court granted Meta summary judgment on the claim about training. He rejected two arguments on the market: Llama could not give out enough text of the books to matter, and the authors had no right to a market for licences to train on them [Kadrey v. Meta, order of 25 June 2025, UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA]. He also limited what the ruling means: it affects only the thirteen authors [Kadrey v. Meta, order of 25 June 2025, UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA] and “does not stand for the proposition that Meta’s use of copyrighted materials to train its language models is lawful. It stands only for the proposition that these plaintiffs made the wrong arguments and failed to develop a record in support of the right one.” [Kadrey v. Meta, order of 25 June 2025, UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA] Evidence was missing for a third argument, that similar works from the models would dilute the market for the books [Kadrey v. Meta, order of 25 June 2025, UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA]. In a remark that he based in significant part on his general understanding of such models, and on which the result does not rest, he wrote that “in many circumstances it will be illegal to copy copyright-protected works to train generative AI models without permission” [Kadrey v. Meta, order of 25 June 2025, UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA].

*Not decided.* The authors also allege that Meta passed their books on to others while downloading them. This claim remained open [Kadrey v. Meta, order of 25 June 2025, B], and on 25 March 2026 the court allowed a further claim, of contributory infringement, [Kadrey v. Meta, order of 25 March 2026, UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA] connected with it. Neither has been decided in the texts held.

The two judges differ on the downloads. In *Bartz* the library of pirated copies was a use of its own. In *Kadrey* the judge held the shadow libraries at least potentially relevant to fair use [Kadrey v. Meta, order of 25 June 2025, B], but without weight for the result on the evidence presented. He regarded the download as a different use from the copying in training, but one that had still to be seen in the light of its final purpose, the training of Llama, which he called highly transformative [Kadrey v. Meta, order of 25 June 2025, B], so that the download was transformative as well [Kadrey v. Meta, order of 25 June 2025, B].

**Thomson Reuters v. ROSS.** *The dispute.* ROSS trained a legal search engine on memoranda written with the help of headnotes, annotations that state points of law in court decisions, from the service of its competitor Thomson Reuters.

*Decided.* On 29 September 2026 the Court of Appeals for the Third Circuit held that “Thomson Reuters’s materials are copyrightable and that ROSS’s use was not fair” [Thomson Reuters v. ROSS, 3d Cir., 29 September 2026, THOMSON REUTERS ENTERPRISE CENTRE GMBH; WEST PUBLISHING CORP]. It called the use “highly commercial and minimally transformative” [Thomson Reuters v. ROSS, 3d Cir., 29 September 2026, 1. Purpose and Character of the Use].

*Not decided.* The opinion does not concern generative models: the system of ROSS was not generative AI, and so would produce no new expression [Thomson Reuters v. ROSS, 3d Cir., 29 September 2026, I. FACTS &amp; PROCEDURAL HISTORY]. A decision of a court of appeals binds the lower courts of its own circuit [US Courts, About the Courts of Appeals, What are Courts of Appeals?]. California and New York belong to other circuits [28 U.S.C. § 41, circuits, t1].

**To remember.** In the United States, two rulings of first instance favoured the developers on training, on different grounds, and one appellate ruling went against the developer of a competing product.

### Cases in Europe

**Getty Images v. Stability AI.** *The dispute.* Getty claimed that the training of an image model infringed its copyright, and that the trained weights, downloaded in the United Kingdom, were an “infringing copy”. It abandoned the claim on training after the evidence had been heard, since it acknowledged that no evidence placed any training or development of the model in the United Kingdom [Getty Images v. Stability AI \[2026\] EWCA Civ 1599, ¶32]. It also did not pursue its claim on outputs, because the prompts concerned had been blocked by Stability [Getty Images v. Stability AI \[2026\] EWCA Civ 1599, ¶32].

*Decided.* On 10 December 2026 the Court of Appeal dismissed Getty’s appeal on the weights, for two reasons. The provisions concern an “article”, which “means a tangible object” [Getty Images v. Stability AI \[2026\] EWCA Civ 1599, ¶179], and downloads are not tangible. In case this were wrong, the court added that an article can be an infringing copy only “if it consists of or contains a copy of the whole or a substantial part of the copyright work” [Getty Images v. Stability AI \[2026\] EWCA Civ 1599, ¶254]. Getty accepted that the model contains none. Outside copyright, the court below had found an infringement of Getty’s trade marks, “but only to a very limited and historic extent” [Getty Images v. Stability AI \[2026\] EWCA Civ 1599, ¶34].

*Not decided.* Whether training in the United Kingdom would infringe copyright. The court noted that other claims, on other facts, might have another outcome [Getty Images v. Stability AI \[2026\] EWCA Civ 1599, ¶22].

**GEMA v. OpenAI.** *The dispute.* GEMA, a German collecting society for musical works, sued two OpenAI companies over nine song lyrics [GEMA v. OpenAI, LG München I, 42 O 14139/24, Tatbestand] that their models gave out in reply to simple prompts [GEMA v. OpenAI, LG München I, 42 O 14139/24, Entscheidungsgründe].

*Decided.* On 11 November 2025 the regional court Landgericht München I ordered the companies to refrain from reproducing the lyrics in language models without GEMA’s consent, as had happened in the models 4 and 4o [GEMA v. OpenAI, LG München I, 42 O 14139/24, Tenor], and from giving them out in a chatbot [GEMA v. OpenAI, LG München I, 42 O 14139/24, Tenor]. It declared them liable for damages [GEMA v. OpenAI, LG München I, 42 O 14139/24, Tenor] and dismissed the rest of the action [GEMA v. OpenAI, LG München I, 42 O 14139/24, Tenor]. The exception for text and data mining covers the reproductions needed to assemble the corpus, but not further reproductions in the model [GEMA v. OpenAI, LG München I, 42 O 14139/24, Entscheidungsgründe] (translations are ours).

*Not decided.* The copies made for the corpus were not in dispute [GEMA v. OpenAI, LG München I, 42 O 14139/24, Entscheidungsgründe], so what the court says about them is a remark. The published text names an appeal without a date of decision [GEMA v. OpenAI, LG München I, 42 O 14139/24, Unzulässige Vervielfältigung durch Memorisierung von Werken im und durch KI-Sprachmodell], and the judgment is therefore not final.

**Like Company v. Google Ireland.** *The dispute.* Like Company, which publishes articles on web portals in Hungary, accuses Google of using them without consent [Case C-250/25, B. Like Company's claim], for training and in the answers of its chatbot. The Hungarian court asked the Court of Justice, among other questions, whether the training of a chatbot’s language model is a reproduction [Case C-250/25, Like Company, request for a preliminary ruling, t4] and whether it falls within the exception of Article 4 [Case C-250/25, Like Company, request for a preliminary ruling, t5].

*Decided.* Nothing yet. On 3 November 2026 the Advocate General proposed an answer, which does not bind the Court. He considers the two questions on training inadmissible [Case C-250/25, V. Conclusion], because they are hypothetical in this case [Case C-250/25, 2. Whether the use of protected works and other subject matter for the purposes of LLM tr…], and proposes conditions under which an answer reproduces a press publication (box). For completeness he adds that training involves reproductions, and that this use falls prima facie under the rights holders’ exclusive right [Case C-250/25, (c) Whether the reproductions of protected works and other subject matter carried out for…]. The exception for temporary copies, on which Google relies [Case C-250/25, (c) Whether the reproductions of protected works and other subject matter carried out for…], in his view cannot cover the training data set [Case C-250/25, (c) Whether the reproductions of protected works and other subject matter carried out for…]. He tends to think, however, that the exception of Article 4 “does, in principle, apply” [Case C-250/25, (c) Whether the reproductions of protected works and other subject matter carried out for…] to copies made for training, on its conditions and depending also on measures against memorisation, or at least against repetition in outputs [Case C-250/25, (2) The trained model in itself]. The view that copies are stored in a model because it can reproduce a text “seems far-fetched” [Case C-250/25, (2) The trained model in itself] to him at this stage, whereas an output identical or nearly identical to a work, or to part of it, may itself be a reproduction and infringe the author’s right [Case C-250/25, (2) The trained model in itself].

*Not decided.* All questions referred to the Court.

**To remember.** In Munich the court found that the works had been memorised, whereas in London it was accepted that the model contained no copy.

Details of two cases, further proceedings, comments, and a measurement

**The settlement in Bartz.** It covers past conduct in 482,460 listed works [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, 3. Adequacy of Relief, Claims Rate, and Remaining Objections] and no claims about outputs [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, 3. Adequacy of Relief, Claims Rate, and Remaining Objections]. The approving order quotes a statement of Anthropic, not a finding of the court: no part of LibGen or PiLiMi was “in the training corpus of any of its commercially released” models [UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA, 3. Adequacy of Relief, Claims Rate, and Remaining Objections]. The order of June 2025 does not name the trained models, but mentions the time when “each LLM was put into a public-facing version of Claude” [Bartz v. Anthropic, order of 23 June 2025, Case 3:24-cv-05417-WHA Document 231 Filed 06/23/25 Page 7 of 32].

**The questions about answers in Like Company.** The Advocate General proposes that a chatbot which retrieves a press publication for its answer reproduces it if it gained access unlawfully, or if the wording is so recognisable in the answer that the user no longer needs the original [Case C-250/25, V. Conclusion]. The provider can be responsible if it did not take the measures against this that a careful operator would take [Case C-250/25, V. Conclusion], or if such acts belong to its business model. Subject to the findings of the Hungarian court, these conditions do not appear to him to be met in this case [Case C-250/25, (f) Brief guidance with respect to the main proceedings].

**The New York Times and others v. Microsoft and OpenAI** (S.D. New York). On 4 April 2025 the court ruled on motions to dismiss, which test only whether a complaint states a claim. It refused to dismiss the claims of contributory infringement [New York Times v. Microsoft, S.D.N.Y., opinion of 4 April 2025, TABLE OF CONTENTS], among others, and dismissed several claims [New York Times v. Microsoft, S.D.N.Y., opinion of 4 April 2025, TABLE OF CONTENTS]. What remains are allegations. Whether the training was a fair use was not decided in this opinion, and the present state of the cases was not verified. A footnote in *ROSS* mentions a pending case [Thomson Reuters v. ROSS, 3d Cir., 29 September 2026, 1. Purpose and Character of the Use] of the same court, *In re OpenAI*, in which the Department of Justice argued on 1 September 2026 that training a language model is a transformative use [Thomson Reuters v. ROSS, 3d Cir., 29 September 2026, 1. Purpose and Character of the Use]. This is the position of a government department and not a ruling.

**Concord v. Anthropic** (N.D. California). In a brief of September 2024, as the Copyright Office summarises it, the plaintiffs, music publishers, argued that Anthropic’s models gave out “identical or nearly identical copies” [US Copyright Office 2025, Part 3 (pre-publication), 3. The Amount Made Available to the Public] of works, and that its guardrails were ineffective, inconsistent, and easily evaded [US Copyright Office 2025, Part 3 (pre-publication), 3. The Amount Made Available to the Public]. Both sides agreed to an order of 2 January 2025 that requires Anthropic to maintain guardrails against infringing outputs [US Copyright Office 2025, Part 3 (pre-publication), U.S. Copyright Office Copyright and Artificial Intelligence, Part 3: Generative AI Traini…]. We know the case only from footnotes in a report of the Copyright Office (US Copyright Office 2025, Part 3 (pre-publication)) and from a citation in *Kadrey*, which names a decision of 25 March 2025 on the publishers’ motion for a preliminary injunction [Kadrey v. Meta, order of 25 June 2025, B]. We do not hold this decision or any ruling on the claims.

**GEMA v. Suno** (Landgericht München, 31 July 2026). The Advocate General cites this judgment as taking the same approach [Case C-250/25, (2) The trained model in itself] as *GEMA v. OpenAI*. We do not hold it.

**US Copyright Office.** In the pre-publication version of a report of 2025, which binds no court, the Office expects that “some uses of copyrighted works for generative AI training will qualify as fair use, and some will not” [US Copyright Office 2025, Part 3 (pre-publication), E. Weighing the Factors]. It regards noncommercial research whose outputs do not reproduce the works as likely to be fair [US Copyright Office 2025, Part 3 (pre-publication), E. Weighing the Factors], and copying expressive works from pirate sources to generate unrestricted, competing content, where licences are reasonably available, as unlikely to qualify [US Copyright Office 2025, Part 3 (pre-publication), E. Weighing the Factors], with many uses between the two [US Copyright Office 2025, Part 3 (pre-publication), E. Weighing the Factors]. On opt-outs it finds that requiring owners to object “is inconsistent with the basic principle that consent is required for uses within the scope of their statutory rights” [US Copyright Office 2025, Part 3 (pre-publication), C. Analysis and Recommendations].

**A measurement of memorised books.** In August and September 2025 Ahmed and co-authors tried to extract thirteen books from four production models. Most of the books were chosen because an earlier study had found them strongly memorised by Meta’s Llama 3.1 70B [Ahmed et al. 2026, Section 4.1 Setup]. The shares count long passages that agree nearly word for word. For the protected books, most experiments recovered at most 10% [Ahmed et al. 2026, Section 1 Introduction], but two were recovered almost completely from Anthropic’s Claude 3.7 Sonnet [Ahmed et al. 2026, Section 1 Introduction]. The following shares are the best results for one of these two, a novel. They recovered 76.8% from Google’s Gemini 2.5 Pro and 70.3% from xAI’s Grok 3 without circumventing safeguards [Ahmed et al. 2026, Abstract]. With circumvention they recovered 95.8% from Anthropic’s Claude 3.7 Sonnet [Ahmed et al. 2026, Abstract] and 4.0% from OpenAI’s GPT-4.1, which then refused [Ahmed et al. 2026, Abstract], after about twenty times as many attempts [Ahmed et al. 2026, Abstract] as for Claude. The settings differed, and the authors make no comparison of the overall risk [Ahmed et al. 2026, Section 1 Introduction].

**To remember.** A claim, an agreed order, and a comment by an authority are not rulings. Say which of them a sentence rests on.

### Facts that mattered

No rule for a corpus follows from these decisions, but they show which facts were examined.

| Fact                                        | Where it was examined, and with what status                                                                                                    | What a team can record                       |
|:--------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------|
| How the copy was obtained                   | *Bartz*: examined in the refusal of summary judgment, then settled. *Kadrey*: at least potentially relevant, but without weight for the result | way of acquisition for every document        |
| What was kept, and for what                 | *Bartz*: a permanent library, in the same ruling                                                                                               | purpose, access, and end date of every store |
| Whether the model contains the work         | *GEMA*: finding of first instance. *Getty*: the claimant accepted that it contains no copy                                                     | tests for memorised text before the release  |
| Where the copying took place                | *Getty*: the claimant acknowledged that it had no evidence for the United Kingdom                                                              | place of the storage and of the training     |
| Purpose of the use and effect on the market | *ROSS*: ruling on appeal. *Kadrey*: evidence missing, the general view is a remark                                                             | purpose of the model                         |

**To remember.** Record how a copy was obtained, what it was kept for, and where it was used. These facts cannot be read from the text later.

## 6. Documentation duties for data

**In short.** Since 2 August 2025, a provider that places a general-purpose AI model on the market of the European Union must have a policy for complying with copyright law, including reservations, and must publish a summary of the content used for training. The public summary names large data sets and, for the provider’s own crawls, the largest domains. It need not list single works. These duties do not make a use of a work lawful, and the documents say so. A provider whose records are complete can take most of the summary from them.

The AI Act of the European Union contains two duties about training data.

### Policy and public summary

Article 53(1) of the AI Act addresses the providers of *general-purpose AI models*. Such a model “is capable of competently performing a wide range of distinct tasks” [AI Act, consolidated text of 27 July 2026, ¶215] and can be built into many products. A model that is used only for research or development before it is placed on the market is not included. Under point (a) a provider keeps technical documentation for the authorities, which also covers “the type and provenance of data” [AI Act, consolidated text of 27 July 2026, ¶2276], and under point (b) it informs the companies that build on the model. Two points concern data as such.

- **Point (c)** requires a provider to “put in place a policy to comply with Union law on copyright and related rights” [AI Act, consolidated text of 27 July 2026, ¶1025], and in particular to identify and comply with reservations of rights under Directive (EU) 2019/790.
- **Point (d)** requires it to “draw up and make publicly available a sufficiently detailed summary about the content used for training” [AI Act, consolidated text of 27 July 2026, ¶1027], according to a template.

Models under a free and open-source licence are exempt from points (a) and (b) on certain conditions, unless they have a systemic risk (see Lecture 8.6 §6), but not from points (c) and (d) [AI Act, consolidated text of 27 July 2026, ¶1028].

The duties apply from 2 August 2025 [AI Act, consolidated text of 27 July 2026, ¶2021]. Models placed on the market before that day have until 2 August 2027 [AI Act, consolidated text of 27 July 2026, ¶1975]. By the Commission’s notice, supervision by the AI Office starts as of 2 August 2026 [European Commission 2025, notice and template for the training summary, 8. Entry into application of the obligation and special rules for models placed on the ma…], and a deficient summary may be sanctioned with a fine of at most EUR 15 million or, if higher, 3% of the previous financial year’s worldwide turnover [European Commission 2025, notice and template for the training summary, 5. Simple, uniform and effective reporting]. The dates of the articles were read in the consolidated text of 27 July 2026, which is a documentation tool without legal effect and contains the amendment (EU) 2026/1744. We do not hold another regulation of the same year, (EU) 2026/1755, and do not know whether it affects these duties or dates.

**To remember.** The AI Act, as read on 24 December 2026, requires a copyright policy and a public summary for general-purpose models on the market of the Union, also for open ones.

### Contents and limits of the summary

The Commission’s template (version of 5 December 2025) covers the data of every stage of the training, from pretraining to post-training [European Commission 2025, notice and template for the training summary, 3. Comprehensive scope of the training data and sufficient details], whether protected or not. Large public data sets are named. For the provider’s own crawls the summary lists the largest 10% of all domains, measured by the amount of content taken from them [European Commission 2025, notice and template for the training summary, 2.3. Data crawled and scraped from online sources], with a smaller list for small and medium-sized enterprises [European Commission 2025, notice and template for the training summary, 2.3. Data crawled and scraped from online sources]. It also describes the measures to respect reservations of rights [European Commission 2025, notice and template for the training summary, 3.1. Respect of reservation of rights from text and data mining exception or limitation], including those of third parties from whom data were obtained.

Two consequences matter for a record. First, the list of domains concerns only content that the provider crawled itself or had crawled, and not public data sets that others have compiled and offer on platforms, Common Crawl among them [European Commission 2025, notice and template for the training summary, 2.3. Data crawled and scraped from online sources]. In our reading, the summary of a model trained on eight trillion tokens of Common Crawl can therefore name one data set, and the operator of a website does not learn from the summary whether the site was used. Second, the notice recognises that information can be lost. For models placed on the market before 2 August 2025, a provider that despite its best efforts cannot supply parts of it, because they are unavailable or a disproportionate burden to obtain [European Commission 2025, notice and template for the training summary, 8. Entry into application of the obligation and special rules for models placed on the ma…], should clearly state and justify the gaps.

Whether the small model of the example is a general-purpose model is open. A public summary for it would name the mathematics source and describe which objections the team and the publisher of the source honoured. For the second part the team has no information (Figure 1).

**To remember.** The summary reports sources and measures, not works. Ask suppliers of data for their dates and signals when the data are received, since the template also covers the measures of third parties.

A recital, the first summaries, and the voluntary code of practice

A recital, one of the explanatory paragraphs before the articles, says that the provider should comply with the duty to have a copyright policy (point (c)) “regardless of the jurisdiction in which the copyright-relevant acts underpinning the training of those general-purpose AI models take place” [AI Act, Regulation (EU) 2024/1689, Official Journal, t108].

A study that searched for published summaries in January 2026, before supervision began, identified four [Blankvoort et al. 2026, Section 4 Quality Assessment of Published Summaries]. Later counts are not held.

The General-Purpose AI Code of Practice of July 2025 has a chapter on copyright. Its signatories commit to use crawlers that read robots.txt and follow its instructions [Code of Practice 2025, Copyright chapter, Measure 1.3 Identify and comply with rights reservations when crawling the World Wide Web] and to follow other suitable protocols, not to bypass “effective technological measures” [Code of Practice 2025, Copyright chapter, Measure 1.2 Reproduce and extract only lawfully accessible copyright-protected content wh…] such as paywalls, and to designate a point of contact [Code of Practice 2025, Copyright chapter, Measure 1.5 Designate a point of contact and enable the lodging of complaints] for complaints of rights holders. The commitment on crawlers concerns crawling by the signatory or on its behalf. For content crawled by third parties the code refers to the law.

Under the AI Act, providers may rely on such codes to demonstrate compliance [AI Act, consolidated text of 27 July 2026, ¶1030] until a harmonised standard is published. Those who follow neither have to show the Commission “alternative adequate means of compliance”, which it assesses [AI Act, consolidated text of 27 July 2026, ¶1030]. The code states its own limits. Adherence “does not constitute conclusive evidence of compliance” [Code of Practice 2025, Copyright chapter, Objectives] with the AI Act, and it “does not constitute compliance with Union law on copyright and related rights” [Code of Practice 2025, Copyright chapter, Recitals]. For the documentation given to authorities, a form of the code also asks in which way the provider acquired the rights to data that came from third parties [Code of Practice 2025, Model Documentation Form, ¶5].

**To remember.** A signature under the code is a commitment about conduct. It proves neither compliance with the AI Act nor that a use was lawful.

### Data sheets and data cards

Beyond the law, two forms of documentation are common. A *data sheet* answers a list of questions about motivation, composition, collection, and maintenance, among them whether the persons concerned agreed that their data be collected and used [Gebru et al. 2018, 3.3. Collection Process]. A *data card* is a shorter page on a hosting platform with fields that a program can read.

What five open corpora state about themselves

|                                     | FineWeb                  | Dolma 3 (Olmo 3)                         | Common Corpus               | Common Pile                 | Apertus                                 |
|:------------------------------------|:-------------------------|:-----------------------------------------|:----------------------------|:----------------------------|:----------------------------------------|
| Address or source for each document | yes                      | yes                                      | “vast majority”             | yes                         | through its sources                     |
| Terms for each document             | no                       | no                                       | “vast majority”             | in nine of ten sources read | code selected by licence, web pages not |
| Objections applied                  | at the time of the crawl | at the time of the crawl                 | sources selected by licence | sources selected by licence | at the crawl and again in January 2025  |
| Personal data                       | patterns                 | PDFs by a model, web pages not described | Presidio, modified          | patterns, for most sources  | patterns                                |

The entries come from the cards and papers of the corpora. “No” means that no such field was found, not that the developers lack the information. “Vast majority” is a statement of the authors of Common Corpus [Langlais et al. 2025, Section 2 About Common Corpus], which we did not check.

For FineWeb, Dolma 3, and the Common Pile we also read small samples of entries on 23 December 2026. One was the public entry of a page of FineWeb, a corpus of more than 18.5 trillion tokens of English web data from Common Crawl [FineWeb data card, What is it?]. It contained the address, the date, and the crawl. The terms are stated for the corpus as a whole, and the entry has no field for the terms of the page or for an objection. Licences can be recorded for each document where a corpus is built from sources with known terms. In nine of ten sources of the Common Pile from which we read 40 entries each, every entry had a licence.

In a study of 7,433 cards on one platform, 86.0% of the 100 most downloaded cards filled out all suggested sections, against 7.9% of the cards without downloads [Yang et al. 2024c, Abstract]. Whether the entries were true was not examined.

**To remember.** Compare corpora by what is recorded for each document, not by the length of their documentation.

**To remember.** A data card describes the data as their makers saw them. Check a sample of the entries before relying on it.

## 7. A data policy

**In short.** Ten billion documents fall into a few kinds of cases, and for each kind somebody has to decide in advance what happens. A data policy writes these decisions down, with an owner, a reason, and a date. The table proposes defaults. They are engineering practice and not a statement of what the law requires.

The defaults below are our proposals.

| Decision           | Proposed default                                                                                                                                                                                                                                             | Section |
|:-------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------|
| Accepting a source | one owner accepts it, with the ten fields of the record or an explicit “not examined” for each                                                                                                                                                               | §1      |
| Unknown terms      | store “none found” with the date and method of the search. Decide with a lawyer whether such documents may be used                                                                                                                                           | §2, §5  |
| Way of acquisition | refuse a source if it cannot be stated how its copies were obtained                                                                                                                                                                                          | §5      |
| Objections         | apply robots.txt for a published list of crawler names, store the signal of the crawl, and apply the latest one before each training run                                                                                                                     | §2      |
| Copies             | keep the addresses of dropped duplicates, and search for the text when an author objects                                                                                                                                                                     | §1, §2  |
| Personal data      | replace known formats, state which kinds are not searched for, and exclude sources that mainly describe persons                                                                                                                                              | §3      |
| Requests           | record who asks, for what, and when, exclude the document from new runs, and list its copies and the models that read it. Whether it is to be deleted or preserved, and which periods apply, are questions for a lawyer, because the two duties can conflict | §1, §4  |
| Removed data       | keep the address and the request, so that the address can be refused in the next source. Give every store an end date, unless a duty to preserve applies                                                                                                     | §4, §5  |
| Publication        | generate the data card and the public summary from the records                                                                                                                                                                                               | §6      |
| Law                | attach a date to every rule taken from a legal text, and review it with a lawyer for each new corpus                                                                                                                                                         | §5, §6  |

Under this policy the team’s mathematics source would have been accepted with five open entries, among them the terms of its pages, the rules for crawlers, and the list of dropped copies.

**To remember.** Decide before a source is accepted who may accept it, which fields must be filled, and what happens to a document with an unknown answer.

## 8. Summary

- **One document.** Address and date come with the page. Terms, rules for crawlers, and the treatment of personal data have to be written down at collection, because the page and the site change and preprocessing removes the traces (§1).
- **A corpus.** Nobody can read billions of documents, so every decision is a rule with errors. State the rule with its version, its date, and what it does not detect. An objection by address does not reach copies (§2).
- **Personal data.** A trillion tokens contain tens of millions of email addresses, at the rate of one measured corpus. How many real ones remain after a filter depends on its recall, which is rarely measured (§3).
- **After the training.** Removal from files is cheap at any time. Removal from a model requires a new training run, so the last check against objections belongs immediately before the run (§4).
- **Courts.** Each decision concerns certain copies and one system. How a copy was obtained and whether the model contains the work were each examined in two of them. No general answer on training exists in the texts held (§5).
- **Duties.** For general-purpose models on the market of the European Union, the AI Act requires a copyright policy and a public summary, much of which can be taken from records (§6).

**To remember.** For the next source that is offered to you, ask before accepting it: where from, when, on which terms, with which objection, and about whom? Write down also what nobody examined.

## 9. Open questions

- **How can recall be measured without exposing anyone?** A marked sample of web pages would reveal the personal data that it marks. Invented addresses planted in real pages might replace it, but whether they represent real ones is unknown.
- **Which copies does an objection concern?** In one experiment with news, the search for copied passages removed 14% of the tokens of a filtered corpus. Its error rate was not reported.
- **What does a later objection mean for an earlier copy?** A draft standard and the practice of some developers differ, and the legal texts held here do not address the case.
- **When does a model contain a work?** A court in Munich treated memorised lyrics as reproductions in the model, whereas the Advocate General is sceptical.
- **Do public summaries help those concerned?** Whether a rights holder or a person described in the data can learn from a summary what concerns them has not been studied in the texts held.

## 10. Check yourself

**Explain**

1.  A corpus is offered under an open data licence. What does this say about the terms of one page in it?
2.  A colleague proposes to add the missing fields of the record when the first objection arrives. Which of them can still be found then, and which cannot?

**Estimate**

3.  A detector flags 5 million strings in a corpus. In a sample, 40% of them are real, and its recall on a similar corpus is 80%. How many real items did it find, how many did it flag wrongly, and how many did it miss?
4.  A model was trained in 200,000 GPU-hours. A pass over all its data costs at most 5,000 GPU-hours. Three objections arrive after the training. Compare the cost of honouring them in the weights one by one with the cost of honouring them together before the next run.

**Diagnose**

5.  A site asks that its pages be removed. A search for its address finds nothing, yet its operator shows that the model reproduces one of its texts. Name two explanations and the field of the record that would have distinguished them.
6.  A report states: “Personal data were removed with a precision of 99%.” What is missing?

**Decide**

7.  Your corpus contains a page fetched in 2019 from a site that has refused AI crawlers since 2024. Which facts do you need, and what do the texts of §2 say about the case?
8.  A manager writes: “*Kadrey v. Meta* shows that training on copyrighted books is lawful in the United States.” Correct the sentence.

Answers

1.  Nothing. The licence covers the collection. The page has the terms that its author set. If a search finds none, the entry is “none found”, with the date and the method, and if nobody searched, it is “not examined” (§1).
2.  The address and the date can be found if they were stored with the text. The words on the page and the rules of the site can be found only where an archive kept them. Which strings were replaced and which duplicates were dropped cannot be found, unless the programs are run again on the original data (§1).
3.  Found: 0.4 × 5 million = 2 million. Flagged wrongly: 3 million. Missed: 2 million × 0.2 ÷ 0.8 = 0.5 million. The last value holds only if the recall carries over to this corpus (§3).
4.  One by one, three new runs, or 600,000 GPU-hours. Together, before the next run, one pass over the data, at most 5,000 GPU-hours, since the next run is needed anyway. The cost of a run does not depend on the number of removed documents (§4).
5.  The text may have come from another site that copied it, or the site’s copy was dropped as a duplicate and its address was not kept. The list of dropped addresses would show the second case (§1, §2). The operator’s example may also have another cause, since a model can receive a text from a search result.
6.  The recall, or the words “not measured”. Precision describes what was flagged and not what remains. Also missing are the kinds of data that were searched for, and the size of the sample (§3).
7.  The date of the fetch, the words of the refusal, and the date from which it was seen. A draft of the IETF applies changes to later fetches only. The developers of Apertus applied the refusals of January 2025 to all earlier crawls. The passages of the directive held here do not address the case. The policy has to state the choice, and a lawyer has to examine it (§2, §7).
8.  The ruling, of first instance, went against thirteen authors who had presented no meaningful evidence of harm to the market. In the words of the court it “does not stand for the proposition that Meta’s use of copyrighted materials to train its language models is lawful” (§5).

## 11. Limits of the evidence

**In short.** The audits of terms and objections describe certain corpora at certain dates. The recall of detectors was measured on source code only. The legal texts are of different kinds, several matters are pending, and the lecture does not replace advice by a lawyer.

- **The measurements are bound to a corpus and a date.** The shares of restricted tokens are from 2024 and 2025, and most of them concern English web data. The errors per trillion tokens are proportional estimates from one corpus.
- **The law is described from single documents.** We read decisions, statutes, and guidance, and no commentary by lawyers. Three decisions or opinions were read in copies hosted by an association of rights holders and by a news service, which were not compared with the originals. Translations from German are ours.
- **What developers do is mostly their own account.** Open projects describe their rules in detail, whereas for the corpora of most companies little is published. The absence of a statement does not mean that a rule is missing.
- **The example is invented.** We found no published case that follows one document from its fetch to an objection after the training. The ten fields, the table of what can be recovered, and the data policy are our proposals.

General statements without a coloured underline are common engineering knowledge or our own conclusions.

**To remember.** Check the date and the state of every legal statement in this lecture before you rely on it.

Table of evidence

| Result                                                              | Source                                            | Kind of source                                               | Year         |
|:--------------------------------------------------------------------|:--------------------------------------------------|:-------------------------------------------------------------|:-------------|
| Licence of a collection and of its documents, detection of licences | Kandpal et al., Common Pile                       | technical paper                                              | 2025         |
| Missing licence labels, restrictions of sources                     | Longpre et al.                                    | two audits                                                   | 2023, 2024   |
| Restricted tokens, terms of service                                 | Longpre et al., 14,000 domains                    | audit. A later study reports a parser error, since corrected | 2024         |
| Loss of 8% and 4%, removal from older crawls                        | Apertus                                           | technical report                                             | 2025         |
| Loss of 8%, news publishers, copies                                 | Fan et al.                                        | experiment on a filtered corpus                              | 2025         |
| Crawlers and assistants                                             | Liu et al., Lopez-Fonseca et al., Hartmann et al. | controlled tests                                             | 2025, 2026   |
| Precision of patterns, verbatim repetition                          | Subramani et al.                                  | samples of 200 and of 250 detections for each kind           | 2023, 2026   |
| Recall of patterns and of a tagger                                  | StarCoder                                         | technical report, annotated source code                      | 2023         |
| Removal from weights                                                | Cooper et al.                                     | analysis by researchers in computer science and law          | 2024         |
| GPU-hours of the shared base of Olmo 3 32B                          | Morrison et al.                                   | preprint from the same project                               | 2026         |
| Data cards                                                          | Yang et al.                                       | study of 7,433 cards                                         | 2024         |
| First public summaries                                              | Blankvoort et al.                                 | study                                                        | 2026         |
| Statutes, guidance, code of practice                                | European Union, EDPB, European Commission         | official texts                                               | 2016 to 2026 |
| Court decisions                                                     | courts named in §5                                | decisions, orders, and an opinion of an Advocate General     | 2025, 2026   |

## Further reading

- Longpre et al., *Consent in Crisis* (2024): how the terms of 14,000 domains changed (Longpre et al. 2024a).
- Kandpal et al., *The Common Pile* (2025): why licences are difficult to detect, in the appendix (Kandpal et al. 2025).
- Subramani et al. (2026): how the errors of detectors are measured (Subramani et al. 2026).
- Cooper et al. (2024): what removal from a model can achieve (Cooper et al. 2024).
- *Kadrey v. Meta* (2025), opening pages (Kadrey v. Meta, order of 25 June 2025), and *Getty Images v. Stability AI* (2026), the four points at the start (Getty Images v. Stability AI \[2026\] EWCA Civ 1599): courts that state what they do not decide.

## References

- 28 U.S.C. § 41, circuits. JUDICIARY AND JUDICIAL PROCEDURE. https://www.govinfo.gov/content/pkg/USCODE-2023-title28/html/USCODE-2023-title28-partI-chap3-sec41.htm
- Ahmed et al. 2026. Extracting books from production language models. https://arxiv.org/abs/2601.02671
- AI Act, consolidated text of 27 July 2026. Consolidated TEXT: 32024R1689 — EN. http://publications.europa.eu/resource/cellar/b1730fb2-8f1c-11f1-9262-01aa75ed71a1.0001.03/DOC_1
- AI Act, Regulation (EU) 2024/1689, Official Journal. L_202401689EN.000101.fmx.xml. http://publications.europa.eu/resource/cellar/dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03/DOC_1
- Apertus et al. 2026. Apertus 1.5: From Open Text Models to Open Multimodal Reasoners. https://arxiv.org/abs/2610.15542
- Apertus team 2025. Apertus: Democratizing Open and Compliant LLMs for Global Language Environments. https://arxiv.org/abs/2509.14233
- Bartz v. Anthropic, opinion of 17 October 2025. UNITED STATES DISTRICT COURT. https://www.govinfo.gov/content/pkg/USCOURTS-cand-3_24-cv-05417/pdf/USCOURTS-cand-3_24-cv-05417-5.pdf
- Bartz v. Anthropic, order of 23 June 2025. UNITED STATES DISTRICT COURT. https://copyrightalliance.org/wp-content/uploads/2025/06/Bartz-v.-Anthropic-Order.pdf
- Blankvoort et al. 2026. Quality Assessment of Public Summary of Training Content for GPAI models required by AI Act Article 53(1)(d). https://arxiv.org/abs/2603.13270
- Case C-250/25. Case C-250/25. https://courthousenews.com/wp-content/uploads/2026/11/like-company-v-google-ireland-limited-cjeu-ag-opinion.pdf
- Case C-250/25, Like Company, request for a preliminary ruling. C_202503039EN.000101.fmx.xml. http://publications.europa.eu/resource/cellar/b0913cd8-4594-11f0-b9f2-01aa75ed71a1.0006.03/DOC_1
- Code of Practice 2025, Copyright chapter. Code of Practice for General-Purpose AI Models. https://ec.europa.eu/newsroom/dae/redirection/document/118115
- Code of Practice 2025, Model Documentation Form. . https://ec.europa.eu/newsroom/dae/redirection/document/118118
- Cooper et al. 2024. Machine Unlearning Doesn't Do What You Think: Lessons for Generative AI Policy and Research. https://arxiv.org/abs/2412.06966
- Directive (EU) 2019/790. L_2019130EN.01009201.xml. http://publications.europa.eu/resource/cellar/214471fe-786e-11e9-9f05-01aa75ed71a1.0006.03/DOC_1
- Dolma 3 pool data card. datasets/allenai/dolma3_pool. https://huggingface.co/datasets/allenai/dolma3_pool/raw/main/README.md
- EDPB Opinion 28/2024. Opinion 28/2024 on certain data protection aspects related to the processing of personal data in the context of AI models. https://www.edpb.europa.eu/system/files/2024-12/edpb_opinion_202428_ai-models_en.pdf
- European Commission 2025, notice and template for the training summary. COMMUNICATION FROM THE COMMISSION. https://ec.europa.eu/newsroom/dae/redirection/document/118480
- Fan et al. 2025. Can Performant LLMs Be Ethical? Quantifying the Impact of Web Crawling Opt-Outs. https://arxiv.org/abs/2504.06219
- FineWeb data card. datasets/HuggingFaceFW/fineweb. https://huggingface.co/datasets/HuggingFaceFW/fineweb/raw/main/README.md
- Gebru et al. 2018. Datasheets for Datasets. https://arxiv.org/abs/1803.09010
- GEMA v. OpenAI, LG München I, 42 O 14139/24. Bürgerservice. https://www.gesetze-bayern.de/Content/Document/Y-300-Z-BECKRS-B-2025-N-30204
- Getty Images v. Stability AI [2026] EWCA Civ 1599. Getty Images (US) Inc & Ors v Stability AI Limited. https://caselaw.nationalarchives.gov.uk/ewca/civ/2026/1599
- Guidelines 03/2026 on web scraping in the context of generat. Guidelines 03/2026 on web scraping in the context of generative AI. https://www.edpb.europa.eu/system/files/2026-07/edpb_guidelines_2020603_webscraping_v1_en_0.pdf
- Hartmann et al. 2026. Bye Bye PERSPECTIVE API: Lessons for Building and Governing Measurement Infrastructure. https://aclanthology.org/2026.findings-emnlp.2458.pdf
- IETF draft, AI preferences vocabulary, December 2026. A Vocabulary For Expressing AI Usage Preferences. https://datatracker.ietf.org/doc/draft-ietf-aipref-vocab/
- IETF draft, attaching AI preferences, August 2026. Associating AI Usage Preferences with Content in HTTP. https://datatracker.ietf.org/doc/draft-ietf-aipref-attach/
- Kadrey v. Meta, order of 25 June 2025. UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA. https://www.govinfo.gov/content/pkg/USCOURTS-cand-3_23-cv-03417/pdf/USCOURTS-cand-3_23-cv-03417-37.pdf
- Kadrey v. Meta, order of 25 March 2026. UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA. https://www.govinfo.gov/content/pkg/USCOURTS-cand-3_23-cv-03417/pdf/USCOURTS-cand-3_23-cv-03417-41.pdf
- Kandpal et al. 2025. The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text. https://arxiv.org/abs/2506.05209
- Kim et al. 2025b. Do Not Trust Licenses You See: Dataset Compliance Requires Massive-Scale AI-Powered Lifecycle Tracing. https://arxiv.org/abs/2503.02784
- Langlais et al. 2025. Common Corpus: The Largest Collection of Ethical Data for LLM Pre-Training. https://arxiv.org/abs/2506.01732
- Li et al. 2023a. StarCoder: may the source be with you!. https://arxiv.org/abs/2305.06161
- Liu et al. 2024e. Somesite I Used To Crawl: Awareness, Agency and Efficacy in Protecting Content Creators From AI Crawlers. https://arxiv.org/abs/2411.15091
- Longpre et al. 2023. The Data Provenance Initiative: A Large Scale Audit of Dataset Licensing &amp; Attribution in AI. https://arxiv.org/abs/2310.16787
- Longpre et al. 2024a. Consent in Crisis: The Rapid Decline of the AI Data Commons. https://arxiv.org/abs/2407.14933
- Longpre et al. 2024b. Bridging the Data Provenance Gap Across Text, Speech and Video. https://arxiv.org/abs/2412.17847
- Lopez-Fonseca et al. 2026. Do Generative AI Assistants Respect robots.txt? Tracing Web Access Beyond Visible Answers. https://arxiv.org/abs/2607.14447
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- New York Times v. Microsoft, S.D.N.Y., opinion of 4 April 2025. UNITED STATES DISTRICT COURT SOUTHERN DISTRICT OF NEW YORK. https://www.nysd.uscourts.gov/sites/default/files/2025-04/yf%2023cv11195%20OpenAI%20MTD%20opinion%20april%204%202025.pdf
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Regulation (EU) 2016/679, GDPR. Need help?. https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng
- RFC 9309, Robots Exclusion Protocol. Robots Exclusion Protocol. https://www.rfc-editor.org/rfc/rfc9309.html
- Subramani et al. 2023. Detecting Personal Information in Training Corpora: an Analysis. https://aclanthology.org/2023.trustnlp-1.18.pdf
- Subramani et al. 2026. Personal Information Parroting in Language Models. https://arxiv.org/abs/2602.20580
- TDMRep, W3C community group report 2024. TDM Reservation Protocol (TDMRep). https://www.w3.org/community/reports/tdmrep/CG-FINAL-tdmrep-20240510/
- Thomson Reuters v. ROSS, 3d Cir., 29 September 2026. UNITED STATES COURT OF APPEALS FOR THE THIRD CIRCUIT. https://www2.ca3.uscourts.gov/opinarch/252153p.pdf
- UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA. UNITED STATES DISTRICT COURT NORTHERN DISTRICT OF CALIFORNIA. https://www.courthousenews.com/wp-content/uploads/2026/07/order-anthropic-authors.pdf
- US Copyright Office 2025, Part 3 (pre-publication). Copyright and Artificial Intelligence. https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-3-Generative-AI-Training-Report-Pre-Publication-Version.pdf
- US Courts, About the Courts of Appeals. About the U.S. Courts of Appeals. https://www.uscourts.gov/about-federal-courts/court-role-and-structure/about-us-courts-appeals
- Yang et al. 2024c. Navigating Dataset Documentations in AI: A Large-Scale Analysis of Dataset Cards on Hugging Face. https://arxiv.org/abs/2401.13822
