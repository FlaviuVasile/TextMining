# Automatic Keyphrase Extraction: A Comparative Study of Statistical, Graph-Based and Transformer-Based Methods

**Which phrases best describe a scientific abstract, and what prevents an extractor from finding them?** This CPU-based study separates three questions that a single benchmark score can obscure. Could the system propose the reference phrase? Did it rank the phrase highly? If the wording differed, did the prediction still convey a related concept?

On **500 held-out Inspec documents**, the MiniLM implementation of KeyBERT with diversity 0.30 achieved **0.2456 macro exact F1@10**. Its paired advantage over YAKE was 0.0489, with a 95% bootstrap interval of 0.0365 to 0.0605. Switching to MPNet yielded 0.2449 at substantially higher encoding cost. A separate **11-document development pilot** established that two-pass Attention-Seeker can run on a CPU. Its scores cannot be used to rank it against the test systems.

[Notebook](keyphrase_extraction.ipynb) · [Test scores](results/metrics/exact.csv) · [Statistical comparisons](results/tables/paired.csv) · [Pilot audit](sota_extension/PILOT_AUDIT.md) · [Distribution notes](PUBLICATION.md)

**Independent review.** Start with [PEER_REVIEW_GUIDE.md](PEER_REVIEW_GUIDE.md) and [the artifact map](FILE_MANIFEST.csv) to verify this distribution and recompute aggregate scores offline before running any experiments.

## Contents

1. [Research questions](#research-questions)
2. [Dataset](#dataset)
3. [Architecture](#architecture)
4. [Extraction methods](#extraction-methods)
5. [State of the art](#state-of-the-art)
6. [Experimental design](#experimental-design)
7. [Evaluation metrics](#evaluation-metrics)
8. [Held-out results](#held-out-results)
9. [Attention-Seeker development pilot](#attention-seeker-development-pilot)
10. [Installation and reproduction](#installation-and-reproduction)
11. [Interactive demonstration](#interactive-demonstration)
12. [Verification and scientific integrity](#verification-and-scientific-integrity)
13. [Limitations and future work](#limitations-and-future-work)
14. [References](#references)

## Research questions

Given a title and abstract $d$, return an ordered list of distinct phrases drawn from its text. A **keyphrase** may be a single technical term or a multiword expression. Extraction constrains the output to surface candidates. A generative system could additionally propose a concept expressed only implicitly. This distinction matters when professional indexers supply vocabulary absent from the source.

In scientific search, the first few terms may become visible tags, while a longer list supports indexing, query expansion, collection browsing or analyst review. A list of near-duplicates wastes limited display space. A concise term can also be too general to distinguish two papers. The design therefore evaluates early retrieval, overall coverage and redundancy together.

| Question | Controlled observation | Evidence |
| --- | --- | --- |
| Do local statistics, graph centrality and semantic relevance retrieve different terms? | Compare four development-selected systems on the same IDs | [Exact metrics](results/metrics/exact.csv) |
| What changes when the interface offers 5, 10 or 15 slots? | Truncate each existing ranking without refitting | [Retrieval figure](results/figures/retrieval.png) |
| Is the bottleneck eligibility or ordering? | Measure reachable gold, restrict phrase length and change boundary rules | [Coverage audit](CORRECTIONS_AUDIT.md) |
| Does diversification improve useful coverage? | Hold MiniLM and the candidate pool fixed, vary the diversity penalty | [Semantic and timing data](results/metrics/efficiency.csv) |
| How sensitive are conclusions to lexical equality? | Compare stemming, continuous assignment and thresholded one-to-one matching | [Sensitivity analysis](supplement/macro.csv) |
| Can a recent attention-based system run locally? | Verify two dynamic passes, controls and resource use on development inputs | [Pilot evidence](sota_extension/pilot_scores.csv) |

The main contributions are a common evaluator for heterogeneous rankers, controlled comparisons within the embedding pipeline, a separate semantic sensitivity analysis, paired uncertainty estimates and a CPU reconstruction of a published attention method. No new pretrained architecture or global performance record is claimed.

## Dataset

### Provenance and split policy

The only experimental corpus is the **Inspec benchmark** associated with [Hulth (2003)](https://aclanthology.org/W03-1028/). This project uses the [taln-ls2n/inspec distribution](https://huggingface.co/datasets/taln-ls2n/inspec) at [revision dd723264101153ba5ddf3451e65446346000f496](https://huggingface.co/datasets/taln-ls2n/inspec/tree/dd723264101153ba5ddf3451e65446346000f496). The historical publication describes the research setting. The revision and byte hashes identify the precise files used here.

| Split | Documents | Role | Mean tokens | Mean references | Raw references | Present | Absent | Present % | Duplicate entries¹ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1,000 | TF-IDF vocabulary and document frequencies | 131.981 | 9.805 | 9,805 | 7,715 | 2,090 | 78.68 | 39 |
| Development | 500 | Model selection, subgroup boundaries and pilot | 123.324 | 9.158 | 4,579 | 3,590 | 989 | 78.40 | 8 |
| Test | 500 | Frozen baseline comparisons | 125.508 | 9.842 | 4,921 | 3,929 | 992 | 79.84 | 19 |

¹ Entries beyond the first normalized occurrence within each document. Counts in this table precede deduplication. The test scorer has 4,902 distinct document–reference pairs. Corpus length uses lowercased word-character runs in title plus abstract. These counts differ from WordPiece lengths and candidate-token counts.

Sources: [split summary](results/tables/summary.csv), [document measurements](results/tables/documents.csv) and [quality checks](results/tables/quality.csv). Split vocabularies contained 10,924, 7,200 and 7,516 word types, respectively. No duplicate IDs or identical lowercased word sequences were found within splits or against earlier splits. Near-duplicate abstracts and topic overlap remain possible.

### Record fields and recoverability

| JSONL field | Meaning and treatment |
| --- | --- |
| `id` | Original string identifier used to align predictions and paired observations |
| `title`, `abstract` | Joined in that order with one newline. The candidate generator treats the newline as a boundary |
| `keyphrases` | Original reference strings. The scorer removes duplicate normalized forms without editing the dataset |
| `tok_text` | Supplied token representation. The experiment tokenizes the joined text independently |
| `ordered_present_kp`, `prmu` | Supplied annotation views retained in the source files. The experiment computes presence using its own scoring normalization |

A reference is **present** when its normalized token sequence occurs contiguously, with token boundaries, in the normalized input. Otherwise it is **absent**. Presence can survive changes in case, inflection or punctuation. It does not guarantee extractability. A four-word term can be present yet unavailable to a three-token generator. Conversely, normalization may bridge a punctuation boundary that generation respects.

Of 19,305 raw annotations, 2,456 have one normalized token, 8,934 have two, 5,284 have three and 2,631 have at least four. The [technical audit](AUDIT.md) records these counts. Document length and reference count have a test Pearson correlation of about 0.559. This association cautions against interpreting length subgroups as isolated causal effects.

![Distributions of document length and annotations, frequent phrases and the association between length and reference count](results/figures/corpus.png)

Inspec remains useful because short technical texts admit inexpensive paired experiments, and recent work including Attention-Seeker still reports Inspec results. The small English scientific sample limits transfer to other domains, languages, eras and long documents. Indexer judgments are finite and may omit acceptable alternatives. The [dataset card](https://huggingface.co/datasets/taln-ls2n/inspec) lists an unknown license. Raw records, full annotations and executed notebook outputs are withheld. See [distribution policy](PUBLICATION.md).

## Architecture

### Repository map

```text
.
├── keyphrase_extraction.ipynb       baseline workflow and demonstration
├── requirements.txt                 baseline dependency pins
├── supplement.py                    threshold matching and error-case selection
├── AUDIT.md                         methodology, evidence and execution history
├── CORRECTIONS_AUDIT.md             reference ordering, coverage and sensitivity
├── INDEPENDENT_RECHECK.md           original workspace verification procedure
├── MANUAL_VERIFICATION.md           supplementary manual guide in Romanian
├── PUBLICATION.md                   distribution boundaries and dependency rights
├── archive/                         historical graph and replay notebooks
├── results/
│   ├── metrics/                     per-document scores, aggregates and timings
│   ├── tables/                      split checks, selection, intervals and tests
│   └── figures/                     six saved PNG figures
├── supplement/                      per-document matches and macro averages
└── sota_extension/
    ├── setup_env.py, assets.py      isolated packages and pinned inputs
    ├── guard.py, Tag.java           process supervision and POS tagging
    ├── phrases.py, attention.py     span alignment and attention equations
    ├── pilot.py, score.py           extraction and separate semantic judging
    ├── metrics.py, summarize.py     independent metrics and reporting
    ├── independent.py               FP64 verification on development documents
    ├── baseline_check.py            replay of archived baseline arithmetic
    ├── test_pilot.py                automated checks
    └── proposed_freeze.json         proposed settings for a future comparison
```

The notebook is the primary entry point. The [graph check](archive/graph_check.ipynb) and [replay notebook](archive/replay.ipynb) record earlier work. The entry notebooks keep source cells without outputs. [Historical copies](archive/executed/) retain safe outputs with private records and path warnings removed. Some archived verification paths require the complete original workspace.

### Data flow

```mermaid
flowchart TD
    A["Pinned Inspec JSONL"] --> B["Title and abstract"]
    B --> C["Lexical spans"]
    B --> D["YAKE candidates"]
    C --> E["TF-IDF or weighted PageRank"]
    C --> F["MiniLM or MPNet embeddings"]
    F <--> G["Local vector and timing cache"]
    F --> H["Cosine or greedy MMR"]
    D --> I["Normalized distinct ranking"]
    E --> I
    H --> I
    I --> J["Exact retrieval at 5, 10 and 15"]
    I --> K["Independent phrase encoder at 10"]
    L["Reference annotations"] --> J
    L --> K
    K --> M["Assignment and redundancy"]
    J --> N["Document-level tables and paired analysis"]
    M --> N
```

The model loader reads pinned Hub metadata, checks the revision identifier, downloads the required configuration, tokenizer, pooling and safetensors files, then opens the local directory on CPU. The baseline uses normalized Sentence Transformer vectors. Dot products therefore give cosine similarities.

| Role | Model and immutable snapshot | Configured sequence limit |
| --- | --- | ---: |
| Primary ranker | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | 256 |
| Encoder comparison | [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130) | 384 |
| Semantic judge | [paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/tree/4ca70771034acceecb2e72475f72050fcdde4ddc) | 128 |
| Development extension | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) | 512 including special tokens |

For ranking, the document is encoded separately from the short phrases to avoid padding every candidate to document length. The notebook batches up to 64 strings. It embeds the full case-preserving pool through length three before applying narrower ranker settings. This permits reuse across settings and explains why restricting ranking to unigrams barely changes the reported embedding cost.

Cache filenames derive from SHA-256 of a JSON serialization of the strategy marker `separate-document`, pinned revision and ordered strings. Each local `.npy` has an associated `.time` file. Changing spelling or order changes the cache key even when evaluation stems agree. Stable first-occurrence deduplication is used for new work. The historical scoring path preserves its original reference ordering to recover the existing vector pools. See [the correction rationale](CORRECTIONS_AUDIT.md).

## Extraction methods

### Candidate generation and matching keys

The shared generator scans alphanumeric runs, preserving internal hyphens and slashes and suffixes such as `++` and `#`. Punctuation and newlines end runs. It emits contiguous spans of one through $n$ tokens containing at least one alphabetic character. By default neither endpoint may be in scikit-learn's English stopword set. Internal stopwords are allowed. TF-IDF and TextRank lowercase their candidate strings. KeyBERT preserves surface case before scoring. YAKE and native Attention-Seeker have their own proposal mechanisms.

For evaluation, the notebook case-folds, extracts word tokens with optional technical suffixes, applies the NLTK Porter stemmer to each token and rejoins with spaces. Empty keys are ignored. Two phrases match exactly when these keys agree. First-ranked representatives survive normalized deduplication. Reversing word order generally changes the key. A contained subphrase receives no partial exact credit.

### TF-IDF

The corpus baseline asks whether a phrase is frequent locally and rare across training documents. For a lowercased feature $c$, let $f(c,d)$ be its count, $N=1000$ the training size and $\mathrm{df}(c)$ its training document frequency. With the callable analyzer, smoothed IDF, raw counts and no vector normalization, the score is

$$
w(c,d)=f(c,d)\left[1+\ln\frac{1+N}{1+\mathrm{df}(c)}\right].
$$

1. Generate spans on training text and retain features meeting the selected minimum document frequency.
2. Transform each evaluation document with the fitted vocabulary and rank nonzero features by decreasing weight.
3. Collapse normalized duplicates and return up to 15 phrases.

The frozen choice is $n=3$ and minimum frequency one. The **Keep stopwords** variant refits on training data with endpoint filtering disabled. Both versions use a closed vocabulary. A highly diagnostic new test phrase has no column and cannot receive a score. This is a material disadvantage relative to document-local systems. The advantages are interpretable feature contributions, low extraction cost and no neural model requirement. See Salton and Buckley [2] for the broader weighting framework.

### YAKE

YAKE [5] computes statistical salience from one document. The notebook calls `yake.KeywordExtractor` 0.4.8 with English, maximum phrase length three, `dedupLim=0.7` and `top=30`. The package uses its default context window of one and sequence-matching deduplication. The project then applies its own normalized top-15 cleanup.

The word score combines position, contextual relatedness, casing, frequency and sentence spread. Using the library's feature names in shortened form,

$$
H(w)=\frac{W_{\mathrm{pos}}W_{\mathrm{rel}}}
{W_{\mathrm{case}}+W_{\mathrm{freq}}/W_{\mathrm{rel}}+W_{\mathrm{spread}}/W_{\mathrm{rel}}}.
$$

For a candidate with ordinary content words, the phrase cost has the form

$$
H(c)=\frac{\prod_{w\in c}H(w)}
{f(c,d)\left(1+\sum_{w\in c}H(w)\right)}.
$$

The installed implementation adjusts the product and sum for internal stopwords. The equation describes the content-word case. The pipeline delegates token eligibility and those corrections to YAKE. **Lower costs rank first.** A smaller duplicate threshold removes similar strings more aggressively. Capitalization and early occurrence can highlight terminology without training data, but repeated boilerplate and formatting can also receive favorable scores.

### TextRank

This is a weighted word-graph adaptation of Mihalcea and Tarau [3]. Within each run, lowercase non-stopwords become nodes. Distinct words with positional distance strictly less than the window parameter receive an undirected edge. Each additional co-occurrence increments its weight. A window of five examines up to four following positions. Skipped stopwords still occupy positions.

For graph $V$, edge weights $w_{uv}$ and damping $\alpha$, PageRank distributes centrality according to

$$
R(v)=\frac{1-\alpha}{\lvert V\rvert}+
\alpha\sum_{u\in N(v)}R(u)\frac{w_{uv}}{\sum_z w_{uz}}.
$$

NetworkX handles dangling mass under the default uniform personalization. The selected damping is 0.75 with at most 500 iterations. The phrase ranker scores each unique lowercased candidate using

$$
s(c)=\frac{\sum_{w\in c}R(w)}{\sqrt{\lvert c\rvert}}.
$$

Missing graph words contribute zero. Square-root scaling moderates the advantage of long phrases without taking a full mean. This phrase-construction rule differs from joining adjacent top-ranked words in classical TextRank. Connectivity rewards terms tied to many contexts, while generic hubs and nested variants can dominate. The graph below shows the 16 highest-ranked nodes for the first test document. Node size encodes centrality and edge width increases with co-occurrence count.

![Weighted TextRank subgraph for the first test record](results/figures/graph.png)

### KeyBERT with MiniLM and MPNet

The notebook independently implements the document–candidate ranking idea associated with [KeyBERT](https://github.com/MaartenGr/KeyBERT) [10]. It uses Sentence Transformers [7] directly. No KeyBERT package defaults are assumed.

For encoder $E$ and unit-length embeddings $u_d,u_c$,

$$
u_x=\frac{E(x)}{\lVert E(x)\rVert_2},\qquad
r(c,d)=u_c^\top u_d.
$$

The system first removes identical surface candidates while retaining distinct capitalization variants. It encodes the input and each candidate, applies the maximum phrase length, then performs greedy selection. It skips a candidate when its normalized form has already been selected.

- **MiniLM** [8] uses a compact distilled Transformer backbone. The 384-dimensional sentence representation makes repeated CPU encoding practical. Its 256-token limit can omit late evidence.
- **MPNet** [9] uses a backbone developed with masked and permuted pretraining. The 768-dimensional sentence model has a longer configured input limit. It uses the same candidate rules and diversity setting in this comparison. The checkpoint swap also changes tokenization, training and truncation behavior.
- **Cosine** retains only $r(c,d)$. Similar phrases often cluster because each can align well with the same topic.
- **Unigrams** restricts the ranked pool to one-token candidates while retaining diversity 0.30. It isolates the effect of output eligibility within the existing caching strategy.

The phrase embedding is computed in isolation. Contextual word senses, document truncation and the difference between short phrases and long inputs can all affect cosine ranking. None of these models writes a phrase outside its candidate pool.

### Maximal Marginal Relevance

MMR [4] makes the next rank depend on what the user has already seen. The first selection maximizes document similarity alone. Given selected phrases $S$ and diversity $b$, subsequent selections maximize

$$
(1-b)r(c,d)-b\max_{s\in S}u_c^\top u_s.
$$

The notebook maintains the running maximum similarity to selected candidates. Larger $b$ increases the penalty. This parameter is the diversity weight, so a formulation with a relevance weight $\lambda$ corresponds to $\lambda=1-b$. At $b=0.30$, document relevance receives weight 0.70. Ties follow candidate order through the first maximum. Scores after the first step depend on selection history and can be negative.

**KeyBERT and MMR30 are the same frozen MiniLM run.** Identical settings are evaluated once and reused under both labels. Treating them as independent replications would double-count the evidence.

### Attention-Seeker BERT

The extension reconstructs the short-document mechanism in Lopez Zapata, Tang and Shimada [13], equations 2–5. It targets the smaller BERT [23] condition in their Table 6. The inspected main repository notebook uses Llama 3. Checkpoint identity and exact preprocessing parity with the authors' BERT run remain unconfirmed.

1. [Tag.java](sota_extension/Tag.java) runs CoreNLP tokenization, sentence splitting and English POS tagging. [phrases.py](sota_extension/phrases.py) lowercases words, marks tokens shorter than three characters ineligible and extracts maximal sequences of nouns or adjectives ending in a noun. It filters first-word stopwords and suppresses matching unigram occurrences nested in longer native phrases.
2. A fast WordPiece tokenizer returns half-open character offsets. Only complete candidate spans survive alignment. The input can contain 510 content tokens plus CLS and SEP. Special tokens do not become candidate positions. Each batch contains one unpadded document.
3. [attention.py](sota_extension/attention.py) reads actual layer and head dimensions. Let $A_{\ell h}$ be a post-softmax attention matrix with queries as rows. Let $m$ be one on the union of candidate spans and zero elsewhere. Initialize $H^{(0)}=m$.
4. For passes $t=1,2$ compute query relevance, head relevance and the masked next hypothesis.

$$
s_{\ell h}^{(t)}=m\odot(A_{\ell h}H^{(t-1)}),\qquad
r_{\ell h}^{(t)}=\frac{1}{n}\sum_i s_{\ell h,i}^{(t)}.
$$

$$
H^{(t)}=m\odot\sum_{\ell,h} r_{\ell h}^{(t)}
A_{\ell h}^{\top}s_{\ell h}^{(t)}.
$$

The mean includes zeroed positions. There is no extra division by the sum of head weights. The second pass uses the first pass's evidence on the same maps. A head receives more influence when candidate queries direct attention toward relevant candidate keys. This mechanism can distinguish contextual occurrences that share a surface form.

For each occurrence sum final token scores over its span. Sum occurrence scores for multiword phrases and average them for repeated unigrams. Sort descending with stable span order and collapse normalized duplicates. Empty pools return empty rankings. The **single-pass** control stops after the first update. The **uniform** control averages incoming mass over layers and heads, excluding special queries and keys. Both are separate diagnostics.

The method needs one encoder pass, but retaining $L$ layers and $h$ heads at length $n$ costs approximately $4Lhn^2$ bytes for FP32 attention alone. Maps are released after each document. The algorithm is sensitive to POS errors, boundary decisions and mask density. See the [equation map](sota_extension/EQUATION_IMPLEMENTATION_MAP.md) for all local departures, including whole-word alignment in place of permissive prefix matching.

## State of the art

### From word statistics to contextual evidence

**Frequency and graphs.** TF-IDF measures corpus specificity. YAKE replaces corpus statistics with evidence such as position and dispersion within one text. TextRank asks whether important words reinforce one another. PositionRank [6] introduces a nonuniform teleportation prior from reciprocal occurrence positions, allowing repeated early mentions to influence the walk. Its KDD, WWW and Nguyen evaluations concern different collections. The project uses uniform teleportation and does not implement PositionRank.

**Representation and prompt methods.** KeyBERT compares vectors of unequal-length texts. MDERank [11] instead ranks by the change in a document embedding after masking a candidate's occurrences. Its signal can reflect disruption from masking, and each variant of the document costs another encoding. PromptRank [12] evaluates candidate token log likelihood under a prompted encoder–decoder model, with length normalization and position weighting. Prompt choice and the number of candidate decodes affect its behavior. Both papers include Inspec in six-benchmark evaluations. Neither ranker was run here.

**Attention methods.** SAMRank [14] combines global incoming attention with proportional redistribution in a selected attention head. The best head can vary by corpus. Selection on the evaluation set would compromise a controlled replication. Attention-Seeker instead derives relevance dynamically from candidate positions and refines the weights. The uniform control in this project is distinct from a tuned SAMRank system.

**Multi-granular context.** The [SIGIR 2026 MUDY paper](https://doi.org/10.1145/3805712.3809682) [15] combines candidate-aware decoder cross-attention with global and sentence-window attention. A widening Gaussian emphasizes an occurrence and a mixture adds related candidate positions. This addresses documents where a locally important subtopic has low document-wide similarity. The [full text](https://arxiv.org/html/2605.00597v1) reports other datasets, with no Inspec row. The [literature review](sota_extension/SOTA_LITERATURE_REVIEW.md) records a difference between the published and released score denominators. Implementation, numerical reconciliation and an Inspec evaluation remain pending.

### Published results only

The following values are **percent F1 from the cited papers**, in contrast to local tables reporting fractions. A shared dataset name and matching cutoff cannot establish equivalent bytes, title handling, reference scope, stemming, candidate generation, head selection or treatment of short lists. No published value enters a local statistical test.

| Published condition | F1@5 | F1@10 | F1@15 | Primary evidence |
| --- | ---: | ---: | ---: | --- |
| MDERank, BERT | 26.17 | 33.81 | 36.17 | [Findings of ACL 2022](https://aclanthology.org/2022.findings-acl.34.pdf) |
| PromptRank, T5-base | 31.73 | 37.88 | 38.17 | [ACL 2023, Table 2](https://aclanthology.org/2023.acl-long.545.pdf) |
| SAMRank, BERT | 33.96 | 39.35 | 39.73 | [EMNLP 2023, Table 3](https://aclanthology.org/2023.emnlp-main.630.pdf) |
| SAMRank, GPT-2 | 33.92 | 39.44 | 39.72 | [EMNLP 2023, Table 3](https://aclanthology.org/2023.emnlp-main.630.pdf) |
| Attention-Seeker, Llama 3 8B | 35.49 | 40.14 | 39.22 | [COLING 2025, Table 2](https://aclanthology.org/2025.coling-main.335.pdf) |
| Attention-Seeker, BERT | 34.54 | 40.31 | 40.15 | [COLING 2025, Table 6](https://aclanthology.org/2025.coling-main.335.pdf) |

The pilot tests whether dynamic scoring can be reconstructed and verified on local hardware. Demonstrating a comparable gain would require a common held-out evaluation. See [method comparison and inspected commits](sota_extension/SOTA_METHOD_COMPARISON.csv).

## Experimental design

### Selection before test scoring

```mermaid
flowchart LR
    T["1,000 train"] --> V["Fit TF-IDF only"]
    D["500 development"] --> S["Evaluate 18 settings"]
    V --> S
    S --> F["Freeze highest macro F1 at 10"]
    F --> E["500 test documents"]
    E --> A["Primary comparisons and ablations"]
    A --> P["Paired inference and error analysis"]
    D --> R["First 10 plus longest"]
    R --> B["BERT pilot and controls"]
    B --> C["Approval checkpoint"]
```

The notebook runs a smoke check on the first 40 development documents and evaluates every grid entry on all 500. It selects the highest mean all-reference exact F1@10 independently per primary method. The first grid entry wins a tie. TF-IDF learns corpus statistics exclusively on train. No encoder is fine-tuned. Development labels do influence hyperparameter choice, so the overall evaluation includes supervised selection of unsupervised extractors.

| Primary method | Search space in notebook order | Chosen pair | Development F1@10 |
| --- | --- | --- | ---: |
| TF-IDF | Maximum length {2, 3} × minimum DF {1, 2} | 3, 1 | 0.06662 |
| YAKE | Maximum length {2, 3} × duplicate limit {0.7, 0.9} | 3, 0.7 | 0.20394 |
| TextRank | Window {2, 5} × damping {0.75, 0.85} | 5, 0.75 | 0.17635 |
| KeyBERT | Maximum length {2, 3} × diversity {0, 0.3, 0.6} | 3, 0.3 | 0.25055 |

[All 18 validation scores](results/tables/validation.csv) · [Frozen choices](results/tables/frozen.json)

![Validation F1 at ten for all four selection grids](results/figures/validation.png)

### Completed experiments

The notebook groups its comparison figures under A–G. The following descriptions identify each analysis by its intervention and saved evidence, so it can be inspected without relying on panel lettering.

| Analysis | What was varied or measured | What remained fixed |
| --- | --- | --- |
| Corpus inspection | Length, vocabulary, reference counts, absence and overlap | Original split membership and text construction |
| Primary retrieval | TF-IDF, YAKE, TextRank and MiniLM KeyBERT | Same documents, rank budget, normalized scoring and selection objective |
| Cutoff sensitivity | First 5, 10 and 15 distinct predictions | One ranking per document and method |
| Reference scope | All references or only present references | Predictions, including unmatched slots |
| Encoder comparison | MiniLM versus MPNet | Candidate generator, maximum length three and diversity 0.30 |
| Diversification | Pure cosine versus MMR30 | MiniLM vectors and candidate order |
| Phrase granularity | Unigrams versus spans through three tokens | MiniLM and selected diversity |
| Boundary filtering | TF-IDF with and without endpoint stopword removal | Training split, length limit and DF cutoff |
| Meaning and overlap | Continuous alignment, three thresholds and redundancy | Independent judge, ten slots and one-to-one assignment for matching |
| Efficiency | Cached extraction wall and original encoding cost | Existing outputs and recorded timings |
| Heterogeneity | Length, annotation count, phrase length and absent fraction | Development medians and frozen test rankings |
| Reliability | Six paired contrasts and pointwise intervals | Four primary systems, all-reference F1@10 |
| Error inspection | First two documents plus deterministic extrema | Saved predictions and stated selection rules |

Methods have equal evaluation budgets but different information sources. YAKE proposes its own phrases, TF-IDF requires training support, graph ranking uses local neighborhoods and neural encoders import pretraining. The primary comparison measures complete systems. Ablations isolate narrower design choices. The MPNet checkpoint was evaluated under MiniLM's selected settings without a separate grid search.

## Evaluation metrics

### Exact retrieval and ranking quality

For a document let $G$ be the set of nonempty normalized references, $g=\lvert G\rvert$, and $y_i$ indicate whether the $i$-th distinct prediction belongs to $G$. Set $y_i=0$ for an unfilled slot. Let $h_k=\sum_{i=1}^{k}y_i$. Predictions are deduplicated **before** applying the cutoff.

$$
P@k=\frac{h_k}{k},\qquad R@k=\frac{h_k}{\max(g,1)},\qquad F_1@k=\frac{2h_k}{k+g}.
$$

Precision measures the fraction of display slots containing correct terms. Recall measures the fraction of targets retrieved. F1 gives both equal weight. Each metric is calculated per document and then averaged. Macro F1 generally differs from the harmonic mean of macro precision and recall.

$$
AP@k=\frac{\sum_{i=1}^k y_i P@i}{\max(g,1)},\qquad
RR@k=\begin{cases}1/j & j=\min\{i\le k:y_i=1\}\\0&\text{no hit}\end{cases}
$$

AP rewards finding several targets early. Its denominator is the full reference count, even when $g>k$. **MAP** is the arithmetic mean of AP. **MRR** averages reciprocal ranks and depends only on the first hit. A system can lead on MRR while missing many other references.

$$
DCG@k=\sum_{i=1}^{k}\frac{y_i}{\log_2(i+1)},\qquad
nDCG@k=\frac{DCG@k}{\sum_{i=1}^{\min(g,k)}1/\log_2(i+1)}.
$$

This binary-gain version of discounted retrieval [17] rewards earlier hits relative to an ideal ordering. The implementation substitutes one for a zero ideal denominator. In the **present-only** scope the targets are filtered, the predictions are untouched and documents with no present target are excluded. There are 500 all-reference and 497 present-only test documents.

**Worked metric check.** The notebook's lexical unit check ranks `noise`, `Networks`, `network`, `data` against `network` and `data`. The middle variants collapse to one key. Hits occur at ranks two and three. At five slots precision is $2/5$, recall is one, F1 is $4/7$, AP is $(1/2+2/3)/2$ and RR is $1/2$. This is a unit check outside the experimental corpus.

### Semantic alignment and redundancy

Encode each of the first $m\le10$ distinct predictions and all $g$ distinct references using the independent phrase judge. Let $S_{ij}$ be their cosine similarity. Solve a rectangular linear assignment with at most one edge incident to any prediction or reference. The continuous version uses exactly $\min(m,g)$ assignments.

$$
A@10=\frac{1}{10}\max_{M:\,\lvert M\rvert=\min(m,g)}\sum_{(i,j)\in M}S_{ij}.
$$

This is the maximum-weight one-to-one assignment problem often associated with the Hungarian method [16]. The code calls SciPy's `linear_sum_assignment`. Repeating a synonym cannot claim credit for the same target twice. Unfilled slots contribute zero. Weak or even negative assigned cosines remain in the sum. A document with three references has an upper bound of 0.3. The score therefore depends on annotation count and is neither precision nor recall.

For top predictions with normalized embeddings $u_i$, redundancy is

$$
D@10=\frac{2}{m(m-1)}\sum_{i<j}u_i^\top u_j.
$$

Use zero when fewer than two predictions exist. Lower values indicate less semantic overlap, which can reflect good coverage or unrelated selections. Redundancy must be considered alongside retrieval quality.

### Thresholded one-to-one matching

The [supplement](supplement.py) evaluates $\tau\in\{0.60,0.70,0.80\}$ as predefined sensitivity settings. They are exploratory choices without universal calibration. No test threshold is selected as optimal.

$$
W_{ij}=\mathbf{1}[S_{ij}\ge\tau]\left(1+\min(m,g)+S_{ij}\right).
$$

Maximize the sum of $W$, then discard zero-weight edges. The bonus exceeds the largest possible improvement in the eligible cosine sum from sacrificing one match. This gives maximum eligible cardinality first and maximum summed similarity among ties. With $h_\tau$ retained edges,

$$
P_\tau@10=\frac{h_\tau}{10},\qquad R_\tau@10=\frac{h_\tau}{\max(g,1)},\qquad
F_{1,\tau}@10=\frac{2h_\tau}{10+g}.
$$

Missing predictions and unmatched predictions consume slots. Unmatched references remain in the recall denominator. For the matrix below and an inclusive cutoff of 0.70, unconstrained matching chooses the diagonal with total 1.60, retaining only one valid pair after filtering. The off-diagonal yields two valid pairs. This is why the threshold belongs inside the optimization.

$$
S=\begin{pmatrix}1.00&0.70\\0.70&0.60\end{pmatrix}.
$$

### Candidate coverage and oracle performance

Let $C$ be the set of normalized eligible candidates and $a=\lvert C\cap G\rvert$. Then

$$
\mathrm{coverage}=\frac{a}{\max(g,1)},\qquad F_{1,\mathrm{oracle}}@k=\frac{2\min(k,a)}{k+g}.
$$

The oracle ranks every available reference before every distractor. It cannot retrieve a missing candidate. The gap between oracle and observed F1 quantifies room for ranking improvement under that pool. Pooled counts in the coverage audit weight documents by their reference counts. Pilot coverage averages document ratios equally.

### Paired uncertainty and multiple comparisons

The primary comparison family contains the six unordered pairs of four selected systems. Use all-reference F1@10, align by string ID, and define $d_i=F_{1,i}^{(A)}-F_{1,i}^{(B)}$, rounded to 12 decimals before paired analysis.

1. **Bootstrap [18].** With NumPy seed 42 draw 5,000 resamples of 500 document indices with replacement. Reuse indices across systems. Take the 2.5th and 97.5th percentiles of resampled means or paired mean differences. These are pointwise intervals.
2. **Wilcoxon signed ranks [19].** Drop zeros, rank absolute differences with average ranks for ties and sum ranks separately by sign. The two-sided statistic uses the smaller signed-group rank sum. SciPy supplies the approximate two-sided p-value. If all differences vanish the code returns one. A location interpretation assumes independent documents and approximately symmetric differences.
3. **Holm adjustment [20].** Sort $m=6$ raw probabilities. For ordered position $i$, use $\min(1,\max_{j\le i}(m-j+1)p_{(j)})$. Compare adjusted values to 0.05. This controls family-wise error for these tests. It does not convert the bootstrap intervals into simultaneous intervals.
4. **Matched rank-biserial effect [21].** With positive and negative rank sums $W^+,W^-$, compute $(W^+-W^-)/(W^++W^-)$. A positive value favors the first system. Return zero if no nonzero pairs remain. The effect measures dominance in signed ranks, while the mean difference remains on the F1 scale.

## Held-out results

The following tables are computed from the distributed CSVs. Local scores are fractions rounded to four decimal places. Scientific notation is used for p-values. The nine labels include diagnostic settings and a repeated configuration. Only four systems enter the original six paired tests.

### All references

[Exact scores for every cutoff](results/metrics/exact.csv) · [Per-document evidence](results/metrics/documents.csv)

| Method | P@10 | R@10 | F1@10 | MAP@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.0550 | 0.0665 | 0.0569 | 0.0234 | 0.1401 | 0.0661 |
| YAKE | 0.1882 | 0.2359 | 0.1967 | 0.1346 | 0.5687 | 0.2756 |
| TextRank | 0.1700 | 0.2132 | 0.1775 | 0.1118 | 0.5077 | 0.2413 |
| KeyBERT | 0.2386 | 0.2896 | 0.2456 | 0.1672 | 0.5636 | 0.3241 |
| MPNet | 0.2360 | 0.2900 | 0.2449 | 0.1643 | 0.5515 | 0.3181 |
| Cosine | 0.2024 | 0.2576 | 0.2133 | 0.1376 | 0.5508 | 0.2831 |
| MMR30 | 0.2386 | 0.2896 | 0.2456 | 0.1672 | 0.5636 | 0.3241 |
| Unigrams | 0.0668 | 0.0793 | 0.0679 | 0.0364 | 0.2047 | 0.0899 |
| Keep stopwords | 0.0376 | 0.0443 | 0.0387 | 0.0164 | 0.1138 | 0.0473 |

**MiniLM with MMR leads on F1, MAP and nDCG at ten.** YAKE has slightly higher MRR than MiniLM (0.5687 versus 0.5636). Finding one useful term near the top and retrieving many terms throughout the list are different objectives. MPNet has marginally higher recall than MiniLM at ten, but lower precision. The data do not establish an encoder advantage for MPNet.

| Method | P@5 | R@5 | F1@5 | P@15 | R@15 | F1@15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.0588 | 0.0359 | 0.0424 | 0.0513 | 0.0918 | 0.0625 |
| YAKE | 0.2444 | 0.1587 | 0.1807 | 0.1628 | 0.3013 | 0.1997 |
| TextRank | 0.2040 | 0.1326 | 0.1502 | 0.1537 | 0.2815 | 0.1879 |
| KeyBERT | 0.2996 | 0.1887 | 0.2173 | 0.2057 | 0.3679 | 0.2493 |
| MPNet | 0.2940 | 0.1901 | 0.2170 | 0.2040 | 0.3658 | 0.2474 |
| Cosine | 0.2456 | 0.1628 | 0.1838 | 0.1804 | 0.3365 | 0.2221 |
| MMR30 | 0.2996 | 0.1887 | 0.2173 | 0.2057 | 0.3679 | 0.2493 |
| Unigrams | 0.0888 | 0.0566 | 0.0651 | 0.0541 | 0.0927 | 0.0643 |
| Keep stopwords | 0.0436 | 0.0254 | 0.0304 | 0.0308 | 0.0553 | 0.0376 |

For MiniLM, extending five slots to fifteen increases recall from 0.1887 to 0.3679 and lowers precision from 0.2996 to 0.2057. F1 rises from 0.2173 to 0.2493. The smaller gain between ten and fifteen illustrates why the available display budget matters. The primary metric remains F1@10.

![Precision, recall and F1 across the primary methods and three retrieval cutoffs](results/figures/retrieval.png)

### Present references only

| Method | P@10 | R@10 | F1@10 | MAP@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.0553 | 0.0840 | 0.0628 | 0.0301 | 0.1410 | 0.0746 |
| YAKE | 0.1885 | 0.2924 | 0.2146 | 0.1652 | 0.5714 | 0.3058 |
| TextRank | 0.1710 | 0.2685 | 0.1946 | 0.1391 | 0.5108 | 0.2693 |
| KeyBERT | 0.2400 | 0.3641 | 0.2696 | 0.2080 | 0.5670 | 0.3614 |
| MPNet | 0.2374 | 0.3646 | 0.2688 | 0.2040 | 0.5548 | 0.3553 |
| Cosine | 0.2036 | 0.3249 | 0.2339 | 0.1720 | 0.5541 | 0.3178 |
| MMR30 | 0.2400 | 0.3641 | 0.2696 | 0.2080 | 0.5670 | 0.3614 |
| Unigrams | 0.0672 | 0.0991 | 0.0747 | 0.0455 | 0.2060 | 0.1001 |
| Keep stopwords | 0.0378 | 0.0567 | 0.0428 | 0.0213 | 0.1145 | 0.0537 |

| Method | P@5 | R@5 | F1@5 | P@15 | R@15 | F1@15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.0592 | 0.0467 | 0.0489 | 0.0516 | 0.1153 | 0.0676 |
| YAKE | 0.2451 | 0.1960 | 0.2025 | 0.1632 | 0.3715 | 0.2141 |
| TextRank | 0.2052 | 0.1660 | 0.1699 | 0.1547 | 0.3529 | 0.2025 |
| KeyBERT | 0.3014 | 0.2389 | 0.2465 | 0.2070 | 0.4609 | 0.2689 |
| MPNet | 0.2958 | 0.2408 | 0.2463 | 0.2052 | 0.4603 | 0.2671 |
| Cosine | 0.2471 | 0.2047 | 0.2075 | 0.1815 | 0.4224 | 0.2392 |
| MMR30 | 0.3014 | 0.2389 | 0.2465 | 0.2070 | 0.4609 | 0.2689 |
| Unigrams | 0.0893 | 0.0702 | 0.0738 | 0.0545 | 0.1154 | 0.0696 |
| Keep stopwords | 0.0439 | 0.0321 | 0.0347 | 0.0310 | 0.0699 | 0.0407 |

MiniLM recall@10 rises from 0.2896 to 0.3641 under the restricted target set. Precision changes little because the ranked output is unchanged and most exact hits already correspond to present references. Three excluded documents also change the macro population. This comparison measures recoverability under a different evaluation scope.

### Encoder and ablation findings

| Contrast | Change in all-reference F1@10 | Interpretation |
| --- | ---: | --- |
| MPNet minus MiniLM | −0.0007 | The larger encoder did not improve mean F1 under the shared settings |
| MMR30 minus cosine | +0.0323 | Diversification improved exact retrieval while reducing average pair similarity by 0.1169 |
| Unigrams minus MiniLM | −0.1776 | Excluding multiword expressions removed many available targets |
| Keep stopwords minus TF-IDF | −0.0182 | Relaxing endpoint restrictions introduced additional competitors under the fitted vocabulary |

These are descriptive differences from unrounded means. The original significance family did not include these four contrasts. The MMR result is especially informative because it changes the selection rule while reusing the same representations.

### Semantic quality and extraction cost

[Efficiency summary](results/metrics/efficiency.csv) · [Document-level semantic and wall measurements](results/metrics/semantic.csv)

| Method | Alignment | Redundancy | Seconds/doc¹ | Total s¹ | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.4289 | 0.2560 | 0.0015 | 0.7250 | 0.7250 |
| YAKE | 0.4774 | 0.3276 | 0.2093 | 104.6327 | 104.6327 |
| TextRank | 0.4492 | 0.4355 | 0.0051 | 2.5718 | 2.5718 |
| KeyBERT | 0.5567 | 0.3426 | 0.2893 | 144.6727 | 1.7687 |
| MPNet | 0.5507 | 0.3479 | 1.8589 | 929.4636 | 14.9267 |
| Cosine | 0.4776 | 0.4595 | 0.2891 | 144.5667 | 1.5714 |
| MMR30 | 0.5567 | 0.3426 | 0.2893 | 144.6727 | 1.7687 |
| Unigrams | 0.5045 | 0.2319 | 0.2894 | 144.6775 | 1.7689 |
| Keep stopwords | 0.3935 | 0.2984 | 0.0034 | 1.7005 | 1.7005 |

¹ The notebook measures the extraction call after loading the encoder or preparing TF-IDF features. For neural ranking, the reported cost replaces the elapsed vector lookup call with the original recorded encoding duration. Specifically,

$$
t_{\mathrm{estimate}}=t_{\mathrm{wall}}-t_{\mathrm{vector\ call}}+t_{\mathrm{stored\ encoding}}.
$$

**Wall s** is the measured sum of extraction calls including cache reads. **Total s** reconstructs extraction cost with stored encoding time. For non-neural rankers these columns coincide. Neither includes the entire workflow, model acquisition, initial fitting, validation grid, semantic evaluation or plotting. Do not sum the rows to estimate experiment duration because some share computations.

MiniLM's reconstructed total was 144.67 s versus 929.46 s for MPNet. MiniLM also had slightly higher continuous alignment. TextRank took 2.57 s in measured extraction calls and offers a lower-cost document-local option. TF-IDF was the fastest after fitting and had the lowest primary exact F1. YAKE's 104.63 s is a measured extraction total on this implementation. Different machines or implementations may change the ordering.

![Encoder comparison, estimated extraction time, phrase granularity, boundary filtering and diversity controls](results/figures/tradeoffs.png)

### Semantic threshold sensitivity

[Macro sensitivity table](supplement/macro.csv) · [13,500 document–method–threshold observations](supplement/matches.csv)

| Method | P .60 | R .60 | F1 .60 | P .70 | R .70 | F1 .70 | P .80 | R .80 | F1 .80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.3612 | 0.4129 | 0.3620 | 0.2582 | 0.2958 | 0.2595 | 0.1494 | 0.1716 | 0.1504 |
| YAKE | 0.4024 | 0.4714 | 0.4071 | 0.3464 | 0.4132 | 0.3533 | 0.2940 | 0.3567 | 0.3019 |
| TextRank | 0.3542 | 0.4160 | 0.3586 | 0.3052 | 0.3643 | 0.3113 | 0.2652 | 0.3222 | 0.2724 |
| KeyBERT | 0.5182 | 0.6025 | 0.5239 | 0.4658 | 0.5462 | 0.4723 | 0.4054 | 0.4795 | 0.4121 |
| MPNet | 0.5048 | 0.5886 | 0.5111 | 0.4586 | 0.5389 | 0.4657 | 0.4032 | 0.4774 | 0.4109 |
| Cosine | 0.3860 | 0.4625 | 0.3951 | 0.3402 | 0.4128 | 0.3497 | 0.3018 | 0.3684 | 0.3109 |
| MMR30 | 0.5182 | 0.6025 | 0.5239 | 0.4658 | 0.5462 | 0.4723 | 0.4054 | 0.4795 | 0.4121 |
| Unigrams | 0.5060 | 0.5835 | 0.5101 | 0.3756 | 0.4335 | 0.3782 | 0.2206 | 0.2512 | 0.2205 |
| Keep stopwords | 0.3048 | 0.3474 | 0.3048 | 0.2098 | 0.2387 | 0.2101 | 0.1162 | 0.1326 | 0.1164 |

MiniLM has the highest thresholded F1 among distinct test configurations at each of the three cutoffs. The unigram variant is close at 0.60 and substantially weaker at 0.80. A single related word may have a useful embedding while omitting a technically decisive modifier. The result illustrates sensitivity to the judge and threshold. It does not certify paraphrase equivalence.

### Uncertainty and effect sizes

Pointwise 95% bootstrap intervals for the four primary system means from [intervals.csv](results/tables/intervals.csv).

| Method | Mean | Lower | Upper |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.0569 | 0.0502 | 0.0639 |
| YAKE | 0.1967 | 0.1861 | 0.2072 |
| TextRank | 0.1775 | 0.1669 | 0.1881 |
| KeyBERT | 0.2456 | 0.2333 | 0.2583 |

Paired differences are **first minus second**. Lower and upper bounds refer to the mean difference. Source: [paired.csv](results/tables/paired.csv).

| First − second | Nonzero | Δ | Lower | Upper | Rank-biserial | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF − KeyBERT | 438 | -0.1887 | -0.2022 | -0.1749 | -0.9496 | 1.781e-66 | 1.068e-65 |
| TF-IDF − YAKE | 396 | -0.1398 | -0.1513 | -0.1283 | -0.9339 | 2.292e-58 | 1.146e-57 |
| TF-IDF − TextRank | 398 | -0.1206 | -0.1326 | -0.1086 | -0.8491 | 8.417e-49 | 3.367e-48 |
| TextRank − KeyBERT | 343 | -0.0681 | -0.0794 | -0.0565 | -0.6301 | 4.732e-24 | 1.420e-23 |
| YAKE − KeyBERT | 349 | -0.0489 | -0.0605 | -0.0365 | -0.4585 | 1.125e-13 | 2.250e-13 |
| YAKE − TextRank | 307 | 0.0192 | 0.0087 | 0.0295 | 0.2197 | 8.463e-4 | 8.463e-4 |

All six adjusted p-values fall below 0.05. The sign of the YAKE–KeyBERT contrast is negative, so MiniLM's average advantage is about 4.89 percentage points. The YAKE–TextRank contrast is smaller at 1.92 points. Ties are common, as shown by nonzero counts. The paired test uses ranks, while the intervals estimate mean differences. Neither statistic alone determines which latency or accuracy tradeoff is preferable.

### Document characteristics

Each threshold is the corresponding development median. The scores below are mean all-reference F1@10 on the resulting test groups. `mean_length` is reference length in normalized tokens, and `absent` is the document's raw absent-reference fraction. See [groups.csv](results/tables/groups.csv).

| Feature | Group | n | TF-IDF | YAKE | TextRank | KeyBERT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tokens | ≤ 118 | 233 | 0.0657 | 0.2122 | 0.2068 | 0.2705 |
| tokens | > 118 | 267 | 0.0492 | 0.1831 | 0.1518 | 0.2238 |
| refs | ≤ 9 | 273 | 0.0617 | 0.2147 | 0.1961 | 0.2629 |
| refs | > 9 | 227 | 0.0511 | 0.1750 | 0.1550 | 0.2246 |
| mean_length | ≤ 2.417 | 245 | 0.0833 | 0.2150 | 0.1908 | 0.2604 |
| mean_length | > 2.417 | 255 | 0.0315 | 0.1790 | 0.1646 | 0.2313 |
| absent | ≤ 0.1962 | 279 | 0.0610 | 0.2243 | 0.2027 | 0.2844 |
| absent | > 0.1962 | 221 | 0.0517 | 0.1617 | 0.1455 | 0.1965 |

All four methods have lower means in the longer-document group and in the group with a higher absent fraction. MiniLM drops from 0.2844 to 0.1965 across the absence boundary. Higher annotation counts, greater length and lower recoverability can occur together. These are exploratory marginal comparisons with no adjustment for correlated predictors.

![Document subgroup F1 and signed paired differences with bootstrap intervals](results/figures/comparisons.png)

### Candidate ceilings and failure cases

The [coverage analysis](CORRECTIONS_AUDIT.md) counts distinct features within each document. Of 52,461 local document–candidate pairs, 24,879 were present in the training vocabulary. The local span generator could realize 3,452 of 4,902 normalized document–reference pairs. Requiring a training feature before evaluation normalization left only 687. This explains why TF-IDF's ranking quality cannot be isolated by comparing its final F1 with an open document-local method.

The qualitative analysis keeps the first two test records for inspection and adds 11 deterministic selections. Each extremum uses the first tied document in file order. The following summaries refer to IDs and measured behavior. Full abstracts and reference lists stay local.

| Selection | Document IDs | Observation |
| --- | --- | --- |
| Shortest and longest abstract | 220, 2092 | 18 and 322 whitespace words. KeyBERT F1@10 was 0.143 and 0.129 |
| Lowest and highest KeyBERT F1 | 308, 2142 | YAKE and KeyBERT both scored zero on 308. KeyBERT reached 0.842 on 2142 |
| Largest opposing method gaps | 408, 410 | YAKE won 0.462 to 0.154 on 408. KeyBERT won 0.778 to 0.222 on 410 |
| Most absent targets | 2186 | Fourteen absent references constrained recall |
| Highest within-list similarity | 2032 | A longer phrase added a trailing word to an already selected expression |
| Highest disjoint-token similarity | 388 | A related medical expression omitted a qualifier. It remained an exact miss |
| Most partial overlaps | 306 | Shared tokens occurred despite zero KeyBERT exact F1 |
| Most blocked present references | 404 | A four-word target exceeded the phrase limit |

Inspect the [case selection code](supplement.py) for the precise filters. Semantic neighbors are hypotheses for human review. They do not replace exact hits in the evaluation.

## Attention-Seeker development pilot

**Development evidence only.** The first safety run used ID 1833. The expanded run included the first ten development documents in file order and the first longest abstract by whitespace word count, ID 1604 with 277 words. Document 1833 appears once in the expanded means. The sample deliberately includes a length stress case and is too small for a benchmark claim.

### Quality and controls

The six configurations share the same BERT forward pass per document. Native noun phrases and the shared lexical pool produce different masks. Both are evaluated with two-pass dynamic scoring, a single pass and uniform incoming attention. The following means use all-reference rows at ten from [pilot_scores.csv](sota_extension/pilot_scores.csv). All 396 rows, including both scopes and all three cutoffs, remain available.

| Pool / variant | P | R | F1 | MAP | MRR | nDCG | Alignment | Redundancy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native / dynamic | 0.3727 | 0.4201 | 0.3596 | 0.2480 | 0.6848 | 0.4669 | 0.6149 | 0.1954 |
| native / single | 0.3636 | 0.4153 | 0.3534 | 0.2272 | 0.6242 | 0.4396 | 0.6121 | 0.1971 |
| native / uniform | 0.3727 | 0.4157 | 0.3561 | 0.2179 | 0.5788 | 0.4285 | 0.6134 | 0.1901 |
| shared / dynamic | 0.1455 | 0.1789 | 0.1517 | 0.0618 | 0.3364 | 0.1704 | 0.4928 | 0.2966 |
| shared / single | 0.1455 | 0.1729 | 0.1480 | 0.0535 | 0.3237 | 0.1627 | 0.4850 | 0.2922 |
| shared / uniform | 0.1182 | 0.1343 | 0.1188 | 0.0401 | 0.2902 | 0.1327 | 0.4882 | 0.2476 |

| Pool / variant | Coverage | Oracle F1 | F1 .60 | F1 .70 | F1 .80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| native / dynamic | 0.5330 | 0.4837 | 0.5563 | 0.5094 | 0.4559 |
| native / single | 0.5330 | 0.4837 | 0.5477 | 0.5094 | 0.4496 |
| native / uniform | 0.5330 | 0.4837 | 0.5394 | 0.5044 | 0.4502 |
| shared / dynamic | 0.6717 | 0.5680 | 0.4131 | 0.3557 | 0.3168 |
| shared / single | 0.6717 | 0.5680 | 0.3949 | 0.3438 | 0.3048 |
| shared / uniform | 0.6717 | 0.5680 | 0.4184 | 0.3412 | 0.2752 |

Native dynamic F1@10 exceeded native uniform by about 0.0035. The shared pool raised average reachable coverage from 0.5330 to 0.6717, yet dynamic F1 fell from 0.3596 to 0.1517. Adding overlapping spans changes which queries and keys receive attention. A larger pool can make ranking more difficult even with a higher oracle ceiling. This pilot cannot establish why the difference arose or predict its magnitude on unseen documents.

### CPU feasibility and numerical checks

| Stage | One document wall s | Eleven documents wall s | Eleven peak working set GiB | Eleven maximum sampled private GiB | Eleven minimum free GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CoreNLP POS](sota_extension/pos_pilot.json) | 2.919 | 2.324 | 0.301 | 0.435 | 3.985 |
| [BERT and verification](sota_extension/bert_pilot.json) | 32.147 | 21.621 | 1.112 | 1.319 | 3.198 |
| [Semantic evaluation](sota_extension/score_pilot.json) | 16.007 | 17.678 | 0.449 | 0.520 | 3.865 |

The summed stage walls were 51.07 s for one document and 41.62 s for eleven. Separate launches had different import and startup costs. The expanded BERT process spent 13.42 s on startup and imports, 0.577 s on checksum and loading, and 4.128 s on cumulative model inference. Stage walls already include nested timers. The [pilot audit](sota_extension/PILOT_AUDIT.md) gives the measurement boundaries. No full-test runtime has been measured for this method.

The pilot retained 423 native and 1,596 shared occurrences, suppressing 71 nested unigram occurrences. Sequence lengths ranged from 73 to 344 including special tokens. The model returned 12 layers and 12 heads per layer. None of these documents exceeded the token limit. A clipped development offset list tested truncation handling separately.

The loop and vectorized paths produced identical normalized rank lists in 66 document–condition combinations. The independent FP64 calculation reproduced both dynamic passes with maximum relative token error about $4.24\times10^{-7}$. Agreement supports the local equations and implementation. It does not establish exact replication of the authors' preprocessing or empirical results.

## Installation and reproduction

See the [dependency audit](DEPENDENCY_AUDIT.md) for a Python launcher fallback, explicit kernel selection, observed package versions and resource checks.

### Choose the appropriate workflow

The published CSVs and figures can be inspected without downloading anything. **Use a disposable clone for execution.** The notebook writes the results directories and recomputes development selection. The pilot also refreshes reports. Keep a pristine copy for comparison. No modern held-out runner is supplied.

| Goal | Minimum inputs | Entry point |
| --- | --- | --- |
| Review recorded numbers | Published files alone | `Import-Csv` or a spreadsheet |
| Recreate baseline test scores | Network access, Python environment, curl | [Main notebook](keyphrase_extraction.ipynb) |
| Recreate threshold and qualitative tables | Completed baseline predictions and judge vector cache | [supplement.py](supplement.py) |
| Recreate development pilot | Local dev data, judge snapshot, isolated Python environment and Java | [guard.py](sota_extension/guard.py) |
| Recheck pilot independently | Locally regenerated tags, predictions and pilot summary | [independent.py](sota_extension/independent.py) |

### Windows environment

The recorded platform used 64-bit CPython 3.11.9, an AMD Ryzen 7 5800H with 16 logical processors and about 15.41 GiB visible RAM. This describes the observed system, not a measured minimum. The baseline uses CPU inference, five Torch threads and limited BLAS parallelism. The pilot uses two Torch threads, one interop thread, zero loader workers and FP32 evaluation with gradients disabled. No paid inference API or GPU is needed.

Start PowerShell at the root of the disposable checkout after cloning. Choose a directory whose **parent** has no unrelated `.venv`. The scripts use a sibling environment. Keep several GB free for packages, downloads and thousands of cached arrays. Model acquisition requires HTTPS access to Hugging Face. The pilot also retrieves public files from Maven Central and GitHub.

```powershell
Get-Command py, curl.exe
py -3.11 -V
if (Test-Path ..\.venv) { throw 'Use a fresh parent directory for this setup.' }
py -3.11 -m venv ..\.venv
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
& $py -m pip install -r .\requirements.txt
if ($LASTEXITCODE) { throw 'Baseline installation failed' }
& $py -m pip check
if ($LASTEXITCODE) { throw 'Resolve dependency conflicts before continuing' }
```

[requirements.txt](requirements.txt) pins NumPy 1.26.4, SciPy 1.14.1, pandas 2.2.3, Matplotlib 3.9.4, scikit-learn 1.6.1, NetworkX 3.4.2, YAKE 0.4.8, NLTK 3.9.1, Sentence Transformers 3.4.1, Transformers 4.48.3, Torch 2.6.0, Notebook 7.3.3 and tabulate 0.9.0. These are direct requirements. A resolver can select different transitive dependencies on a later machine.

### Baseline notebook

Pick **one** execution route. From the repository root in an interactive session, open the notebook, select the environment's Python kernel, run the setup cell and check dataset hashes before continuing in order.

```powershell
& ..\.venv\Scripts\python.exe -m notebook .\keyphrase_extraction.ipynb
```

For an unattended rerun, write the executed notebook into the local cache to avoid replacing the distributed notebook. Results tables and figures are still regenerated. Run only on an authorized working copy.

```powershell
New-Item -ItemType Directory -Force -Path .\cache | Out-Null
& ..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output executed.ipynb --output-dir .\cache .\keyphrase_extraction.ipynb
if ($LASTEXITCODE) { throw 'Notebook execution failed' }
```

The setup cell creates local folders and downloads the three JSONL files when absent. Checkpoint downloads are lazy, triggered by their first use. Existing files are reused, so independently verifying an old cache matters. A small curl download can fail even when Python packages are already installed.

### Running individual analyses

Notebook indices below are **zero-based**, counting Markdown cells. The workflow is stateful. A later cell requires its predecessors' variables even if a CSV already exists. There is no separate training CLI.

| Cell | Purpose | Dependency or output |
| ---: | --- | --- |
| 1 | Environment, download functions, data loading and seeds | `cache/`, `results/` |
| 3 | Candidate generator, normalization, exact metrics and assignment checks | Calls unit assertions in memory |
| 5 | Rankers, embedding cache, search space and smoke checks | First 40 development documents |
| 7 | Development grid search | `results/tables/validation.csv` and `frozen.json` |
| 9 | Frozen test rankings, MPNet and ablations | Local `results/predictions/test.jsonl` |
| 11 | Corpus audit, graph and TF-IDF reconstruction | Tables and figures |
| 13 | All cutoffs, semantic assignment, redundancy and timing summaries | `results/metrics/` |
| 15 | Paired resampling, signed ranks and subgroups | `results/tables/` |
| 17 | Retrieval, selection, tradeoffs and comparison plots | `results/figures/` |
| 19 | Detailed inspection of two examples | Local `results/predictions/examples.json` |
| 21 | Interactive display | Requires the extraction functions and `best` |

To inspect individual experiments **without inference**, use the published tables directly.

```powershell
Import-Csv .\results\metrics\exact.csv |
    Where-Object { $_.scope -eq 'all' -and $_.k -eq '10' } |
    Select-Object method,P,R,F1,MAP,MRR,nDCG
Import-Csv .\results\tables\paired.csv |
    Select-Object first,second,delta,low,high,Holm
Import-Csv .\supplement\macro.csv |
    Where-Object { $_.method -eq 'KeyBERT' }
```

After the baseline notebook has produced local rankings and semantic arrays, the following command rebuilds supplementary tables. The script executes the notebook's metric definitions and its own synthetic metric checks. It does not generate missing embeddings.

```powershell
foreach ($inputFile in 'cache/train.jsonl','cache/test.jsonl','results/predictions/test.jsonl','cache/paraphrase-MiniLM-L3-v2') {
    if (!(Test-Path -LiteralPath $inputFile)) { throw "Missing baseline input $inputFile" }
}
& ..\.venv\Scripts\python.exe -B .\supplement.py
if ($LASTEXITCODE) { throw 'Supplementary evaluation failed' }
```

Expect `supplement/matches.csv`, `supplement/macro.csv` and local `supplement/cases.csv`. The last contains reference material and must stay outside the publication copy.

### Optional development pilot

Use Java 21 and the completed baseline cache. The development file and local MiniLM judge must already exist. The [pilot dependency list](sota_extension/requirements-pilot.txt) supplies additional package pins. Its environment builder copies installed distributions by name. Install those pins only in the dedicated reproduction environment. The original verified research environment should remain untouched.

```powershell
java --version
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
& $py -m pip install -r .\sota_extension\requirements-pilot.txt
if ($LASTEXITCODE) { throw 'Pilot dependencies unavailable' }
& $py -m pip check
if ($LASTEXITCODE) { throw 'Resolve conflicts before continuing' }
Push-Location .\sota_extension
try {
    & $py -B .\setup_env.py
    if ($LASTEXITCODE) { throw 'Environment setup failed' }
    $pilot = (Resolve-Path .\env\Scripts\python.exe).Path
    & $pilot -B .\assets.py
    if ($LASTEXITCODE) { throw 'Asset verification failed' }
    foreach ($mode in 'one','pilot') {
        foreach ($stage in 'pos','bert','score') {
            & $pilot -B .\guard.py $stage $mode
            if ($LASTEXITCODE) { throw "Stage failed $stage $mode" }
        }
    }
    & $pilot -B .\summarize.py
    if ($LASTEXITCODE) { throw 'Pilot summary failed' }
    & $pilot -B .\guard.py test_pilot pilot
    if ($LASTEXITCODE) { throw 'Pilot checks failed' }
} finally {
    Pop-Location
}
```

The launch checks require approximately 2.65 GiB available for POS, 3.35 GiB for BERT and 2.6 GiB for judging. The expanded run checks the first BERT trial's status and requires a recorded minimum of at least 1.8 GiB. During execution, the monitor samples at roughly 40 ms and stops the supervised child below 1.5 GiB free or beyond stage memory caps. The caps are 1.45, 2.1 and 1.65 GiB respectively. Leave other processes running unless you choose to close them yourself. These checks reduce risk without guaranteeing zero paging.

The scripts create `sota_extension/env/`, `bert/`, Java assets, local text inputs, logs, timing JSON, `pilot_predictions.json`, `pilot_scores.csv` and `PILOT_RESULTS.csv`. The public copy contains selected numerical outputs. Full text and prediction files are omitted.

### Runtime expectations and troubleshooting

The [execution record](AUDIT.md) reports **1,729.42 s** for the first complete Python pass through error inspection. A later fresh Jupyter kernel run with existing vectors took **603.81 s** including startup and shutdown, with **575.98 s** measured internally through error inspection. These are different measurement scopes. The cached run did not test a new machine or repeat model downloads. The pilot measurements above cover development only.

| Symptom | Check or remedy |
| --- | --- |
| A kernel cannot import a library | Check `sys.executable` in the kernel and run pip check with the same interpreter |
| A download appears incomplete | Confirm curl availability, network access, revision and disk space. Verify the affected file before reusing a cache |
| A cached semantic array is missing | Regenerate the baseline in a separate workspace with the original pool ordering. Do not silently substitute another model |
| The pilot reports insufficient memory | Stop and retry when the required free RAM is available. Preserve precision and the two attention passes |
| Java or POS loading fails | Check Java 21 on PATH and that both CoreNLP JARs were acquired by `assets.py` |
| A historical audit command reports missing files | Check [PUBLICATION.md](PUBLICATION.md). The public tree differs from the original audit workspace. Use the [new guide](PEER_REVIEW_GUIDE.md) for restored evidence |
| Rerunning changes many files | Keep the pristine checkout for comparison. Execution regenerates timing fields, outputs and some tracked evidence |

## Interactive demonstration

After cells 1, 3, 5 and 7 have supplied the functions and selected configurations, run the final notebook cell. It defines `demo` and automatically shows index zero. Each column displays up to ten phrases with four-decimal scores. A dataset index prints the input and references locally. A paragraph supplied directly has no gold annotations.

```python
demo(index=0)
```

An example of the TF-IDF column for this input, taken from [the saved feature calculation](results/tables/weights.csv), is shown below. The underlying document and annotations are withheld. These are recorded predictions.

| Rank | Extracted phrase | Count | IDF | Displayed score |
| ---: | --- | ---: | ---: | ---: |
| 1 | finite element | 4 | 5.51086 | 22.0434 |
| 2 | element model | 3 | 7.21561 | 21.6468 |
| 3 | finite element model | 3 | 7.21561 | 21.6468 |

The first result follows from four occurrences times the smoothed IDF. The next two tie despite different lengths. Nested expressions can occupy several ranks even when each normalized string is distinct.

To examine a single ranker in the same live kernel, use the notebook's existing `extract` function. The string must be one of the four keys in `best`. The encoder comparison uses the KeyBERT parameters and the separate `name` argument.

```python
method = "YAKE"
text = test[0]["text"]
pairs, encoding_times = extract(text, method, *best[method])
for rank, (phrase, score) in enumerate(pairs[:10], start=1):
    print(rank, phrase, round(score, 4))
```

```python
pairs, _ = extract(text, "KeyBERT", *best["KeyBERT"], name=mpnet)
print(pairs[:5])
```

For input without reference display, use `demo(paragraph=dev[0]["text"])`. The same interface accepts a string you have permission to process. Keep private text outside shared notebook outputs and caches. The development pilot has a separate interface. Passing an arbitrary method name to `extract` can enter the fallback KeyBERT branch.

Compare **ranks within a method**. YAKE minimizes a cost, TF-IDF multiplies counts and IDF, TextRank aggregates centrality, cosine measures normalized similarity, MMR penalizes redundancy, and attention scores sum contextual contributions. A score of 0.5 has no common probabilistic interpretation across these systems.

## Verification and scientific integrity

### Dataset integrity

The three hashes below identify the files used for the reported runs. Run this read-only check at the repository root after notebook acquisition. It verifies file bytes, line counts and unique ID counts independently of the extractor.

```powershell
$expected = @{
    train = 'edd9ce5f147bc7a5f8f2d285acbcd3458ce1d8a5cc1251db2b2cd621dad66d36'
    dev   = 'c2d1eea6f2ed5db76d6977787a390b2529fd15e8448317451a00105c2013e6eb'
    test  = '71f67443d6b71970b21f3adbb3464b31829c863c90e6f5fa9e42fa5b81505bae'
}
foreach ($split in 'train','dev','test') {
    $file = ".\cache\$split.jsonl"
    $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ($hash -ne $expected[$split]) { throw "SHA256 mismatch for $split" }
    $ids = @(Get-Content -LiteralPath $file -Encoding UTF8 |
        ForEach-Object { ($_ | ConvertFrom-Json).id })
    $count = if ($split -eq 'train') { 1000 } else { 500 }
    if ($ids.Count -ne $count -or @($ids | Sort-Object -Unique).Count -ne $count) {
        throw "ID or count mismatch for $split"
    }
    "PASS $split $count $hash"
}
```

The notebook sets Python, NumPy and Torch seeds to 42. The paired bootstrap uses a separate NumPy generator initialized with 42. Seeds do not guarantee bitwise equality across processors, library versions, tokenizers or ties. Preserve document ordering, checkpoint files and normalization when investigating a discrepancy.

### What has been checked

| Evidence | Completed check | Scope and interpretation |
| --- | --- | --- |
| [Technical audit](AUDIT.md) | Dataset splitting, representative TF-IDF reconstruction, graph checks, repeated execution and recorded timing | Historical notebook workflow |
| [Corrections audit](CORRECTIONS_AUDIT.md) | Stable reference order, unchanged representatives, original metric replay and independent graph matching for 13,500 threshold conditions | The older order can change cache keys even when exact target sets agree |
| [Supplementary code](supplement.py) | Perfect and invalid matches, duplicate predictions, competition, unequal sets, empty inputs and threshold counterexample | Numerical tests do not introduce experimental documents |
| [Pilot baseline check](sota_extension/baseline_check.py) | 26,919 exact rows, 4,500 alignment and redundancy rows, 13,500 threshold rows, four intervals and six paired comparisons reproduced | Uses saved rankings and vectors without original extractor inference |
| [Pilot tests](sota_extension/test_pilot.py) | Six tests passed, including repeated candidates, empty inputs, clipped offsets and all-zero paired differences | Development-only validation |
| [Independent pilot program](sota_extension/independent.py) | Fresh BERT attention, independent NLTK chunk sets, FP64 reductions, rank equality and 396 F1 checks | Uses development data and a separate numerical implementation |
| [Pilot audit](sota_extension/PILOT_AUDIT.md) | All 4,165 protected original files retained their hashes during the extension work | Historical workspace scope, distinct from this smaller publication tree |

The baseline replay uses absolute tolerances of $10^{-12}$ for exact, thresholded and paired values and $2\times10^{-6}$ for alignment and redundancy. Attention checks use absolute and relative tolerances of $2\times10^{-5}$ with exact normalized ranking equality. Distinguish reproducibility from correctness. Two runs of one program can agree while sharing an error. The independent graph matching and FP64 reduction checks address different parts of that risk.

### Recheck a regenerated workspace

After the baseline, supplement and both pilot stages have generated local evidence, run the following from the repository root. The independent attention check performs a new development-only forward pass. The baseline gate reads predictions and cached vectors. It checks consistency with the local CSVs, so retain an untouched checkout for comparison with the published results.

```powershell
Push-Location .\sota_extension
try {
    $pilot = (Resolve-Path .\env\Scripts\python.exe).Path
    & $pilot -B .\guard.py baseline_check pilot
    if ($LASTEXITCODE) { throw 'Baseline arithmetic mismatch' }
    Get-Content .\baseline_check_pilot.log
    & $pilot -B -c "import guard,sys; guard.run('review',[sys.executable,'-B','independent.py'],3.35,2.1)"
    if ($LASTEXITCODE) { throw 'Independent pilot replay failed' }
    Get-Content .\review.log
} finally {
    Pop-Location
}
```

The [original recheck](INDEPENDENT_RECHECK.md) and [pilot recheck](sota_extension/INDEPENDENT_PILOT_RECHECK.md) also describe checks against historical backups. Full manifest verification requires the original research workspace. This copy deliberately omits those personal paths, full-text records, large caches and unrestricted copies of executed notebooks. The [pilot artifact digests](sota_extension/PILOT_ARTIFACTS.json) identify files from the recorded environment, including external resources that must be reacquired separately.

## Limitations and future work

### Limits on interpretation

- **Corpus and labels.** A compact English scientific corpus cannot establish effectiveness for patents, clinical records, news or multilingual text. Absent references and incomplete annotation can penalize useful predictions.
- **Eligibility.** Phrase length, stopword boundaries, the training vocabulary and POS decisions impose different upper bounds. The present-only scope does not remove all of these constraints.
- **Representation.** Truncation can hide late topics from a document embedding even when lexical generation sees the whole input. A phrase encoded in isolation can also lose its intended sense. Pretraining overlap has not been ruled out.
- **Evaluation.** Porter normalization [22] can conflate distinct forms or miss domain-specific variants. A second MiniLM checkpoint is independent of the extraction weights but belongs to a related model family. Its similarities may favor particular representations. Semantic thresholds have no human calibration here.
- **Statistics.** The paired comparisons concern one corpus and one primary endpoint. Repeated topics can weaken the independence assumption. No original family-wise claim extends to ablations, multiple cutoffs or the modern pilot.
- **Deployment.** Extraction-only costs omit installation, model loading and some preprocessing. Cache access differs from first-use inference. Attention tensors grow quadratically with input length. The memory monitor samples process behavior and cannot exclude every transient allocation.
- **Distribution.** The original annotation and artifact licenses must be reviewed before redistribution. No new project or dataset license is asserted. Keep text, tokens, credentials and generated notebook outputs out of shared revisions.

### Proposed experiments awaiting approval

The [implementation plan](sota_extension/SOTA_IMPLEMENTATION_PLAN.md) describes the broader research program. The [proposed freeze](sota_extension/proposed_freeze.json) records the current BERT-only design. The four experiments below have **no completed modern test results**.

| Experiment | Planned test | Evidence needed |
| --- | --- | --- |
| H · Modern comparison | Native two-pass BERT against TF-IDF, YAKE, TextRank, MiniLM and MPNet on the same 500 IDs | Five prespecified paired comparisons, separate Holm family and confidence intervals |
| I · Candidate control | Compare native and shared pools with the same ranking module | Coverage, oracle gap, excluded spans and observed retrieval |
| J · Component analysis | Compare two passes with one pass and uniform incoming attention | Per-document changes with common inputs and maps |
| K · Efficiency | Separate loading, POS, tokenization, model inference, ranking, serialization and cached replay | Repeated wall measurements and peak process memory |

Before evaluation, finalize all model and tokenizer revisions, ranking direction, tie handling, candidate rules, statistical family and failure policy. Keep test outcomes out of tuning. MUDY remains a separate conditional proposal. PromptRank and MDERank are alternatives discussed in the literature. None has a local result in this study.

## References

The numbered list separates the KeyBERT software citation [10] from scholarly publications. Links to model artifacts and dataset revisions appear in the architecture and dataset sections.

1. Anette Hulth (2003). [Improved Automatic Keyword Extraction Given More Linguistic Knowledge](https://aclanthology.org/W03-1028/). *Proceedings of EMNLP*, 216–223.
2. Gerard Salton and Christopher Buckley (1988). [Term-weighting approaches in automatic text retrieval](https://doi.org/10.1016/0306-4573%2888%2990021-0). *Information Processing & Management*, 24(5), 513–523.
3. Rada Mihalcea and Paul Tarau (2004). [TextRank: Bringing Order into Text](https://aclanthology.org/W04-3252/). *Proceedings of EMNLP*, 404–411.
4. Jaime Carbonell and Jade Goldstein (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025). *Proceedings of ACM SIGIR*, 335–336.
5. Ricardo Campos, Vítor Mangaravite, Arian Pasquali, Alípio Jorge, Célia Nunes and Adam Jatowt (2020). [YAKE! Keyword extraction from single documents using multiple local features](https://doi.org/10.1016/j.ins.2019.09.013). *Information Sciences*, 509, 257–289. [Official implementation](https://github.com/INESCTEC/yake).
6. Corina Florescu and Cornelia Caragea (2017). [PositionRank: An Unsupervised Approach to Keyphrase Extraction from Scholarly Documents](https://aclanthology.org/P17-1102/). *Proceedings of ACL*.
7. Nils Reimers and Iryna Gurevych (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). *Proceedings of EMNLP-IJCNLP*, 3982–3992. [Sentence Transformers](https://github.com/huggingface/sentence-transformers).
8. Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang and Ming Zhou (2020). [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). *Advances in Neural Information Processing Systems*, 33. [arXiv:2002.10957](https://arxiv.org/abs/2002.10957) · [Code](https://github.com/microsoft/unilm/tree/master/minilm).
9. Kaitao Song, Xu Tan, Tao Qin, Jianfeng Lu and Tie-Yan Liu (2020). [MPNet: Masked and Permuted Pre-training for Language Understanding](https://proceedings.neurips.cc/paper/2020/hash/c3a690be93aa602ee2dc0ccab5b7b67e-Abstract.html). *Advances in Neural Information Processing Systems*, 33. [arXiv:2004.09297](https://arxiv.org/abs/2004.09297) · [Code](https://github.com/microsoft/MPNet).
10. Maarten Grootendorst (2020). [KeyBERT: Minimal keyword extraction with BERT](https://doi.org/10.5281/zenodo.4461265). *Software, Zenodo*. [Official repository](https://github.com/MaartenGr/KeyBERT).
11. Linhan Zhang, Qian Chen, Wen Wang, Chong Deng, ShiLiang Zhang, Bing Li, Wei Wang and Xin Cao (2022). [MDERank: A Masked Document Embedding Rank Approach for Unsupervised Keyphrase Extraction](https://aclanthology.org/2022.findings-acl.34/). *Findings of ACL*, 396–409. [Code](https://github.com/LinhanZ/mderank).
12. Aobo Kong, Shiwan Zhao, Hao Chen, Qicheng Li, Yong Qin, Ruiqi Sun and Xiaoyan Bai (2023). [PromptRank: Unsupervised Keyphrase Extraction Using Prompt](https://aclanthology.org/2023.acl-long.545/). *Proceedings of ACL*, 9788–9801. [Code](https://github.com/HLT-NLP/PromptRank).
13. Erwin Daniel Lopez Zapata, Cheng Tang and Atsushi Shimada (2025). [Attention-Seeker: Dynamic Self-Attention Scoring for Unsupervised Keyphrase Extraction](https://aclanthology.org/2025.coling-main.335/). *Proceedings of COLING*. [Code](https://github.com/EruM16/Attention-Seeker).
14. Byungha Kang and Youhyun Shin (2023). [SAMRank: Unsupervised Keyphrase Extraction using Self-Attention Map in BERT and GPT-2](https://aclanthology.org/2023.emnlp-main.630/). *Proceedings of EMNLP*. [Code](https://github.com/kangnlp/SAMRank).
15. Hyeongu Kang and Susik Yoon (2026). [MUDY: Multi-Granular Dynamic Candidate Contextualization for Unsupervised Keyphrase Extraction](https://doi.org/10.1145/3805712.3809682). *Proceedings of the 49th International ACM SIGIR Conference on Research and Development in Information Retrieval*. [arXiv:2605.00597](https://arxiv.org/abs/2605.00597) · [Code](https://github.com/HgKang1/MUDY).
16. Harold W. Kuhn (1955). [The Hungarian method for the assignment problem](https://doi.org/10.1002/nav.3800020109). *Naval Research Logistics Quarterly*, 2(1–2), 83–97.
17. Kalervo Järvelin and Jaana Kekäläinen (2002). [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418). *ACM Transactions on Information Systems*, 20(4), 422–446.
18. Bradley Efron (1979). [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552). *The Annals of Statistics*, 7(1), 1–26.
19. Frank Wilcoxon (1945). [Individual Comparisons by Ranking Methods](https://doi.org/10.2307/3001968). *Biometrics Bulletin*, 1(6), 80–83.
20. Sture Holm (1979). [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). *Scandinavian Journal of Statistics*, 6(2), 65–70.
21. Dave S. Kerby (2014). [The Simple Difference Formula: An Approach to Teaching Nonparametric Correlation](https://doi.org/10.2466/11.IT.3.1). *Innovative Teaching*, 3.
22. Martin F. Porter (1980). [An algorithm for suffix stripping](https://doi.org/10.1108/eb046814). *Program*, 14(3), 130–137.
23. Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/). *Proceedings of NAACL-HLT*, 4171–4186. [Code](https://github.com/google-research/bert).
