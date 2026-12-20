# Technical audit · Automatic Keyphrase Extraction

## Scope and evidence map

Can local statistics or word centrality compete with semantic ranking? Does diversity reduce repetition at a cost in exact retrieval? Do longer, more densely annotated or less extractable documents change performance? This experiment studies English scientific titles and abstracts. It makes no claim about full papers or other domains.

The project root contains keyphrase_extraction.ipynb, requirements.txt, README.md, this audit and cache/ (raw files, checkpoint directories, hashed vectors and timing sidecars). Under results/ the four directories are tables/, metrics/, predictions/ and figures/. All paths below are relative to results/. The notebook is self-contained. Cell numbers count Markdown and code from one.

|Cells|Purpose and verification|
|---|---|
|1, 2|Research questions and setup. Seed Python, NumPy and Torch with 42. Download pinned JSONL, assert required fields, define encoder and split lists.|
|3, 4|Separate tokenization and candidate policy from Porter matching. Verify exact metrics, duplicates, punctuation, empty lists and one-to-one assignment with assertions.|
|5, 6|Define fit, graph, vectors, keybert and extract. Validate nonempty, finite, unique rankings on the first 40 development documents per method.|
|7, 8|Cross two parameters per method, evaluate 500 validation documents per configuration and write tables/validation.csv and tables/frozen.json.|
|9, 10|Apply frozen settings and controls to 500 test documents. Save IDs, raw and present references, ordered phrases and scores in predictions/test.jsonl. Identical configurations reuse records.|
|11, 12|Audit splits and vocabulary, count references, plot distributions and graph, verify count × IDF. See tables/documents.csv, quality.csv, summary.csv and weights.csv.|
|13, 14|Calculate metrics/documents.csv and metrics/semantic.csv, then macro-average into metrics/exact.csv and metrics/efficiency.csv.|
|15, 16|Pair by ID, estimate intervals and effects and stratify documents. See tables/paired.csv, intervals.csv and groups.csv.|
|17, 18|Render retrieval, validation, tradeoffs and comparisons panels.|
|19, 20|Inspect test indices 0 and 1 without picking favorable cases. See predictions/examples.json for exact strings and matched near misses.|
|21, 22|Run demo with either a zero-based index or user text. Display ten ranks per method and references when available.|

### Provenance and representation

[Inspec](https://huggingface.co/datasets/taln-ls2n/inspec), revision dd723264101153ba5ddf3451e65446346000f496, license unknown. Files train.jsonl, dev.jsonl and test.jsonl contain 1,000, 500 and 500 documents respectively. The original keyphrases array is preserved. No augmentation or substitute annotations. Three records per split have an empty ordered_present_kp list. We recompute presence by contiguous normalized token sequence, ignoring the supplied PRMU categories. This measures lexical recoverability under our scorer. An absent sequence cannot be copied verbatim, though normalization can turn variants into matches. Annotations can also be present but outside the candidate length or vocabulary. Text overlap checks use case-folded word sequences, and cannot detect paraphrases. Prior counts compare to earlier splits in training, validation, test order.

Corpus token counts use word characters. Candidate runs preserve scientific compounds and break at punctuation and title boundaries. Stopwords may connect terms but cannot normally begin or end a phrase. Pure numbers are excluded. Lowercasing reduces statistical sparsity. Original text preserves signals for YAKE and transformers. Evaluation splits most punctuation, case-folds and Porter-stems, retaining C++ and C# forms. This may conflate distinct terms. Duplicate normalized references count once for scores and raw counts remain visible for EDA.

### Models and parameters

1. **TF-IDF** tests corpus specificity. Generate contiguous phrases up to a words and retain training document frequency df ≥ b. scikit-learn computes count(t,d) × [1 + ln((1+1000)/(1+df(t)))]. Sort sparse nonzero features descending. No vector length normalization. The weight table below reconstructs real scores. Cheap and interpretable, but new test terminology cannot enter the fitted vocabulary and nested terms compete.
2. **YAKE** tests document-local salience. The official package segments original text, builds lexical statistics and scores phrases up to a words. In version 0.4.8 word cost H = position × relatedness / [case + (frequency + spread)/relatedness]. Position uses the log of the log of three plus the median sentence index. Frequency scales by the document mean plus standard deviation, spread counts the fraction of sentences containing the word, case rewards capitals and context statistics use left and right neighbor diversity. Phrase cost combines the product of term factors divided by (1 + their sum) times phrase frequency in the denominator, with special connector handling. Lower costs rank first. The similarity limit b suppresses near duplicates. Formatting and brief abstracts can distort these signals. YAKE uses its own candidate rules.
3. **TextRank** tests whether well-connected words indicate subject matter. Each non-stopword is a node. Add one weight for each distinct-word pair less than a token positions apart in a run. With damping b, PageRank iterates rᵢ = (1−b)/N + b Σⱼ rⱼ wⱼᵢ / Σₖ wⱼₖ, with uniform dangling redistribution. A random reader follows weighted links or jumps uniformly. Score each 1–3 word phrase by Σ rᵢ / √length, giving connectors zero. This explicit variant favors multiple central words, but hubs can be generic and edges do not encode syntax.
4. **KeyBERT** tests meaning beyond frequency. A direct implementation uses Sentence Transformer checkpoints, whose transformer contextualizes subword tokens, then pools contextual states into a single vector. Encode the original document and each distinct candidate. L2-normalize so cosine x·y/(‖x‖‖y‖) becomes a dot product. Rank by document similarity, or initialize with its maximum and greedily maximize (1−b)cos(p,d) − b maxₛ cos(p,s) over selected s. Thus larger b penalizes repetition. Filter the shared 1–3 gram pool to maximum a before ranking. Short phrases are ambiguous, truncation can discard late evidence, and relatedness need not imply annotation relevance. MiniLM is primary. MPNet changes only the checkpoint at frozen settings, with no separate tuning. Both run locally without fine-tuning. The n-gram controls share encoding work, so their times cannot estimate savings from encoding fewer candidates.

### Protocol and uncertainty

Choose maximum macro validation F1@10 on all references with first-grid tie breaking. Only TF-IDF learns corpus statistics. The test set contributes neither vocabulary nor parameter selection. Report the first k distinct normalized predictions for k ∈ {5,10,15}. For h hits and g unique references, P=h/k, R=h/g and F1=2h/(k+g). Missing predictions cost precision. For present-only evaluation change the targets and retain the same predictions. Exclude empty present sets. AP@k sums precision at hit ranks divided by g, RR@k is inverse first hit rank or zero, and binary nDCG divides Σ hitᵢ/log₂(i+1) by the ideal sum through min(g,k). Average each document metric with equal weight. MAP and MRR are means of AP and RR.

Independent paraphrase-MiniLM-L3-v2 embeddings score top-ten predictions against all distinct references. SciPy maximizes summed cosine under one-to-one assignment. Divide by ten, counting unfilled positions as zero. No threshold, semantic classification or human equivalence claim. Forced matches may be weak or negative, and small gold sets cap the score. Mean pairwise prediction cosine measures redundancy (zero for fewer than two predictions). Shared model families may favor neural systems.

Wilcoxon signed ranks use paired F1@10 because every method sees the same documents. Drop zeros and use approximate two-sided p-values with tied ranks. A location interpretation assumes independent documents and symmetric paired differences. Bounded scores, repeated topics and ties warrant caution. Matched rank-biserial effect = signed rank sum / absolute rank sum. Positive favors the first method. Holm controls six comparisons at .05. Paired 5,000-resample percentile intervals are pointwise, without familywise adjustment. Judge practical importance by absolute F1 changes, coverage and time. Subgroup comparisons are descriptive and correlated, without causal attribution.

## Defense and literature

Be prepared to reconstruct one weight and one graph edge, explain the random jump and length adjustment, contrast document and phrase vectors, trace a greedy MMR choice, compute a short-list AP example, justify matching without a threshold, and explain dependence, paired uncertainty, effect size and leakage. A professor could challenge the different candidate spaces, incomplete references, lack of human semantic judgments, modest grid, uncontrolled CPU load, truncation and reliance on one historical benchmark. These are comparisons of systems. They do not isolate architecture effects.

- Hulth (2003), [Improved Automatic Keyword Extraction Given More Linguistic Knowledge](https://aclanthology.org/W03-1028/), EMNLP, 216–223. Inspec benchmark context.
- Salton and Buckley (1988), [Term-weighting approaches in automatic text retrieval](https://www.sciencedirect.com/science/article/pii/0306457388900210). Classical weighting background. The smoothing here follows scikit-learn.
- Mihalcea and Tarau (2004), [TextRank](https://aclanthology.org/W04-3252/). Graph ranking background.
- Campos et al. (2020), [YAKE! Keyword extraction from single documents using multiple local features](https://www.sciencedirect.com/science/article/pii/S0020025519308588). Feature-based baseline.
- Reimers and Gurevych (2019), [Sentence-BERT](https://aclanthology.org/D19-1410/). Sentence representation and similarity.
- Grootendorst, [KeyBERT software](https://github.com/MaartenGr/KeyBERT). Algorithmic reference for the direct implementation.
- Kong et al. (ACL 2023), [PromptRank](https://aclanthology.org/2023.acl-long.545/). This work scores candidate generation with an encoder-decoder prompt and reports improvements over strong unsupervised baselines under its protocol. That historical comparison does not establish a current leader for this protocol. KeyBERT is a modern baseline here. An optional inexpensive test inspired by position-aware ranking would rerank cached similarities using first occurrence, tuning the position weight on dev. That would be an ablation, not a replication of PromptRank.

