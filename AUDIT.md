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



## Results and figure guide

### Corpus · figures/corpus.png

| split   |   docs |   vocabulary |   duplicate_text |   duplicate_id |   prior_text |   prior_id |
|:--------|-------:|-------------:|-----------------:|---------------:|-------------:|-----------:|
| train   |   1000 |        10924 |                0 |              0 |            0 |          0 |
| dev     |    500 |         7200 |                0 |              0 |            0 |          0 |
| test    |    500 |         7516 |                0 |              0 |            0 |          0 |

| split   |   tokens |   refs |   total |   present |   duplicates |   present_pct |   correlation |
|:--------|---------:|-------:|--------:|----------:|-------------:|--------------:|--------------:|
| dev     |   123.32 |  9.158 |    4579 |      3590 |            8 |        78.401 |       0.58694 |
| test    |   125.51 |  9.842 |    4921 |      3929 |           19 |        79.841 |       0.55914 |
| train   |   131.98 |  9.805 |    9805 |      7715 |           39 |        78.684 |       0.5529  |

Across 2,000 documents the median length was 124 tokens, with an interquartile range of 84.75 to 165. The median annotation count was 9. Document length and annotation count had Pearson r = 0.562. 21.09% of annotations were absent under the scoring rule. The normalized duplicate column counts extra references within documents.

### Selection · figures/validation.png

| method   |   a |    b |       F1 |
|:---------|----:|-----:|---------:|
| TF-IDF   |   2 | 1    | 0.064201 |
| TF-IDF   |   2 | 2    | 0.046815 |
| TF-IDF   |   3 | 1    | 0.066615 |
| TF-IDF   |   3 | 2    | 0.047297 |
| YAKE     |   2 | 0.7  | 0.16246  |
| YAKE     |   2 | 0.9  | 0.16431  |
| YAKE     |   3 | 0.7  | 0.20394  |
| YAKE     |   3 | 0.9  | 0.20348  |
| TextRank |   2 | 0.75 | 0.17135  |
| TextRank |   2 | 0.85 | 0.16703  |
| TextRank |   5 | 0.75 | 0.17635  |
| TextRank |   5 | 0.85 | 0.17367  |
| KeyBERT  |   2 | 0    | 0.21676  |
| KeyBERT  |   2 | 0.3  | 0.24548  |
| KeyBERT  |   2 | 0.6  | 0.19304  |
| KeyBERT  |   3 | 0    | 0.21614  |
| KeyBERT  |   3 | 0.3  | 0.25055  |
| KeyBERT  |   3 | 0.6  | 0.17432  |

Frozen settings (a, b) in the order defined above

{   "TF-IDF": [     3,     1   ],   "YAKE": [     3,     0.7   ],   "TextRank": [     5,     0.75   ],   "KeyBERT": [     3,     0.3   ] }

### Worked example · figures/graph.png

| phrase               |   count |    idf |   score |
|:---------------------|--------:|-------:|--------:|
| finite element       |       4 | 5.5109 |  22.043 |
| element model        |       3 | 7.2156 |  21.647 |
| finite element model |       3 | 7.2156 |  21.647 |
| element              |       4 | 4.6129 |  18.452 |
| finite               |       4 | 4.1711 |  16.684 |

### Retrieval · figures/retrieval.png

| method         | scope   |   k |        P |        R |       F1 |      MAP |      MRR |     nDCG |
|:---------------|:--------|----:|---------:|---------:|---------:|---------:|---------:|---------:|
| Cosine         | all     |   5 | 0.2456   | 0.16275  | 0.18385  | 0.10719  | 0.5365   | 0.27889  |
| Cosine         | all     |  10 | 0.2024   | 0.25755  | 0.21325  | 0.1376   | 0.55081  | 0.28313  |
| Cosine         | all     |  15 | 0.1804   | 0.33653  | 0.22207  | 0.15715  | 0.55396  | 0.31184  |
| Cosine         | present |   5 | 0.24708  | 0.20474  | 0.20748  | 0.13445  | 0.53974  | 0.29348  |
| Cosine         | present |  10 | 0.20362  | 0.32495  | 0.23393  | 0.17201  | 0.55413  | 0.31777  |
| Cosine         | present |  15 | 0.18149  | 0.42243  | 0.23922  | 0.19564  | 0.5573   | 0.35731  |
| Keep stopwords | all     |   5 | 0.0436   | 0.02543  | 0.030425 | 0.013369 | 0.099567 | 0.045429 |
| Keep stopwords | all     |  10 | 0.0376   | 0.044338 | 0.038674 | 0.016417 | 0.11381  | 0.047326 |
| Keep stopwords | all     |  15 | 0.0308   | 0.05526  | 0.037599 | 0.017618 | 0.11852  | 0.05058  |
| Keep stopwords | present |   5 | 0.043863 | 0.032088 | 0.034736 | 0.017387 | 0.10017  | 0.047335 |
| Keep stopwords | present |  10 | 0.037827 | 0.056714 | 0.042753 | 0.021272 | 0.1145   | 0.053666 |
| Keep stopwords | present |  15 | 0.030986 | 0.069927 | 0.040693 | 0.02274  | 0.11923  | 0.058399 |
| KeyBERT        | all     |   5 | 0.2996   | 0.18874  | 0.21733  | 0.13021  | 0.55067  | 0.32733  |
| KeyBERT        | all     |  10 | 0.2386   | 0.28965  | 0.24555  | 0.16715  | 0.56362  | 0.32406  |
| KeyBERT        | all     |  15 | 0.20573  | 0.36787  | 0.24926  | 0.18906  | 0.56649  | 0.34854  |
| KeyBERT        | present |   5 | 0.30141  | 0.23892  | 0.24652  | 0.16341  | 0.55399  | 0.34301  |
| KeyBERT        | present |  10 | 0.24004  | 0.36409  | 0.26958  | 0.20802  | 0.56702  | 0.36137  |
| KeyBERT        | present |  15 | 0.20698  | 0.46092  | 0.2689   | 0.2345   | 0.56991  | 0.3985   |
| MMR30          | all     |   5 | 0.2996   | 0.18874  | 0.21733  | 0.13021  | 0.55067  | 0.32733  |
| MMR30          | all     |  10 | 0.2386   | 0.28965  | 0.24555  | 0.16715  | 0.56362  | 0.32406  |
| MMR30          | all     |  15 | 0.20573  | 0.36787  | 0.24926  | 0.18906  | 0.56649  | 0.34854  |
| MMR30          | present |   5 | 0.30141  | 0.23892  | 0.24652  | 0.16341  | 0.55399  | 0.34301  |
| MMR30          | present |  10 | 0.24004  | 0.36409  | 0.26958  | 0.20802  | 0.56702  | 0.36137  |
| MMR30          | present |  15 | 0.20698  | 0.46092  | 0.2689   | 0.2345   | 0.56991  | 0.3985   |
| MPNet          | all     |   5 | 0.294    | 0.19014  | 0.217    | 0.12831  | 0.537    | 0.31931  |
| MPNet          | all     |  10 | 0.236    | 0.29003  | 0.2449   | 0.16428  | 0.55151  | 0.31809  |
| MPNet          | all     |  15 | 0.204    | 0.36581  | 0.24745  | 0.18517  | 0.55446  | 0.34323  |
| MPNet          | present |   5 | 0.29577  | 0.2408   | 0.24634  | 0.16085  | 0.54024  | 0.33493  |
| MPNet          | present |  10 | 0.23742  | 0.36456  | 0.26884  | 0.20398  | 0.55484  | 0.35526  |
| MPNet          | present |  15 | 0.20523  | 0.46029  | 0.26707  | 0.22965  | 0.5578   | 0.39279  |
| TF-IDF         | all     |   5 | 0.0588   | 0.035859 | 0.042374 | 0.017803 | 0.11783  | 0.058426 |
| TF-IDF         | all     |  10 | 0.055    | 0.066524 | 0.056876 | 0.0234   | 0.14012  | 0.06611  |
| TF-IDF         | all     |  15 | 0.051333 | 0.091796 | 0.062461 | 0.026704 | 0.14912  | 0.076578 |
| TF-IDF         | present |   5 | 0.059155 | 0.046682 | 0.048926 | 0.023305 | 0.11854  | 0.061369 |
| TF-IDF         | present |  10 | 0.055332 | 0.084021 | 0.062799 | 0.030116 | 0.14096  | 0.074643 |
| TF-IDF         | present |  15 | 0.051643 | 0.11526  | 0.067607 | 0.034124 | 0.15002  | 0.088083 |
| TextRank       | all     |   5 | 0.204    | 0.13256  | 0.15016  | 0.08838  | 0.4893   | 0.2396   |
| TextRank       | all     |  10 | 0.17     | 0.21321  | 0.17745  | 0.11185  | 0.50772  | 0.24134  |
| TextRank       | all     |  15 | 0.15373  | 0.28151  | 0.18786  | 0.12671  | 0.51289  | 0.26587  |
| TextRank       | present |   5 | 0.20523  | 0.16598  | 0.16993  | 0.1099   | 0.49225  | 0.25012  |
| TextRank       | present |  10 | 0.17103  | 0.26855  | 0.19465  | 0.13905  | 0.51079  | 0.2693   |
| TextRank       | present |  15 | 0.15466  | 0.35288  | 0.20252  | 0.15685  | 0.51599  | 0.30358  |
| Unigrams       | all     |   5 | 0.0888   | 0.056619 | 0.065116 | 0.031516 | 0.1896   | 0.093694 |
| Unigrams       | all     |  10 | 0.0668   | 0.079305 | 0.067902 | 0.036428 | 0.20474  | 0.089942 |
| Unigrams       | all     |  15 | 0.054133 | 0.092703 | 0.064332 | 0.03844  | 0.20812  | 0.09286  |
| Unigrams       | present |   5 | 0.089336 | 0.070156 | 0.073834 | 0.039515 | 0.19074  | 0.097134 |
| Unigrams       | present |  10 | 0.067203 | 0.099099 | 0.07466  | 0.045487 | 0.20598  | 0.10009  |
| Unigrams       | present |  15 | 0.05446  | 0.11541  | 0.069571 | 0.047952 | 0.20937  | 0.10571  |
| YAKE           | all     |   5 | 0.2444   | 0.15871  | 0.18072  | 0.11172  | 0.55163  | 0.28625  |
| YAKE           | all     |  10 | 0.1882   | 0.23588  | 0.19666  | 0.13463  | 0.56866  | 0.27561  |
| YAKE           | all     |  15 | 0.1628   | 0.30126  | 0.19975  | 0.14982  | 0.57297  | 0.29686  |
| YAKE           | present |   5 | 0.24507  | 0.19599  | 0.20247  | 0.13734  | 0.55429  | 0.29804  |
| YAKE           | present |  10 | 0.18853  | 0.29241  | 0.21461  | 0.16515  | 0.57142  | 0.30577  |
| YAKE           | present |  15 | 0.16325  | 0.37153  | 0.21407  | 0.18296  | 0.57594  | 0.33651  |

### Cost and ablations · figures/tradeoffs.png

| method         |       F1 |   similarity |   redundancy |   seconds |     total |   wall_total |
|:---------------|---------:|-------------:|-------------:|----------:|----------:|-------------:|
| Cosine         | 0.21325  |      0.47763 |      0.4595  | 0.28913   | 144.57    |      1.5714  |
| Keep stopwords | 0.038674 |      0.39352 |      0.29844 | 0.0034009 |   1.7005  |      1.7005  |
| KeyBERT        | 0.24555  |      0.55673 |      0.34261 | 0.28935   | 144.67    |      1.7687  |
| MMR30          | 0.24555  |      0.55673 |      0.34261 | 0.28935   | 144.67    |      1.7687  |
| MPNet          | 0.2449   |      0.55066 |      0.34789 | 1.8589    | 929.46    |     14.927   |
| TF-IDF         | 0.056876 |      0.42894 |      0.25596 | 0.0014501 |   0.72504 |      0.72504 |
| TextRank       | 0.17745  |      0.44922 |      0.43552 | 0.0051436 |   2.5718  |      2.5718  |
| Unigrams       | 0.067902 |      0.50447 |      0.23187 | 0.28936   | 144.68    |      1.7689  |
| YAKE           | 0.19666  |      0.47744 |      0.32763 | 0.20927   | 104.63    |    104.63    |

Seconds is mean extraction time per document, total is seconds for 500 documents and wall_total is actual extraction time in the final run including cache reads. Encoding cost comes from the original measurement for each vector array, excluding file I/O. Model initialization, fitting and evaluation are excluded from extraction time. These estimates are sensitive to background load. Repeated settings share results.

MPNet minus KeyBERT changed F1@10 by -0.0007, redundancy by +0.0053 and estimated mean extraction time by +1.5696 seconds.

MMR30 minus Cosine changed F1@10 by +0.0323, redundancy by -0.1169 and estimated mean extraction time by +0.0002 seconds.

Unigrams minus KeyBERT changed F1@10 by -0.1776, redundancy by -0.1107 and estimated mean extraction time by +0.0000 seconds.

Keep stopwords minus TF-IDF changed F1@10 by -0.0182, redundancy by +0.0425 and estimated mean extraction time by +0.0020 seconds.

### Paired inference and groups · figures/comparisons.png

| method   |     mean |      low |     high |
|:---------|---------:|---------:|---------:|
| TF-IDF   | 0.056876 | 0.050232 | 0.063919 |
| YAKE     | 0.19666  | 0.18608  | 0.20719  |
| TextRank | 0.17745  | 0.16687  | 0.1881   |
| KeyBERT  | 0.24555  | 0.23333  | 0.25833  |

| first    | second   |   nonzero |     delta |        low |      high |   rank_biserial |          p |       Holm |
|:---------|:---------|----------:|----------:|-----------:|----------:|----------------:|-----------:|-----------:|
| TF-IDF   | KeyBERT  |       438 | -0.18868  | -0.2022    | -0.17493  |        -0.94964 | 1.7805e-66 | 1.0683e-65 |
| TF-IDF   | YAKE     |       396 | -0.13978  | -0.15128   | -0.1283   |        -0.93389 | 2.2917e-58 | 1.1459e-57 |
| TF-IDF   | TextRank |       398 | -0.12057  | -0.13256   | -0.10859  |        -0.84912 | 8.4172e-49 | 3.3669e-48 |
| TextRank | KeyBERT  |       343 | -0.068101 | -0.079432  | -0.056535 |        -0.63006 | 4.7319e-24 | 1.4196e-23 |
| YAKE     | KeyBERT  |       349 | -0.048897 | -0.060523  | -0.036536 |        -0.45853 | 1.1249e-13 | 2.2498e-13 |
| YAKE     | TextRank |       307 |  0.019204 |  0.0086997 |  0.029518 |         0.21968 | 0.00084629 | 0.00084629 |

| feature     | group     |   count |   TF-IDF |    YAKE |   TextRank |   KeyBERT |
|:------------|:----------|--------:|---------:|--------:|-----------:|----------:|
| tokens      | <= 118    |     233 | 0.065707 | 0.2122  |    0.20683 |   0.27046 |
| tokens      | > 118     |     267 | 0.04917  | 0.18309 |    0.15181 |   0.22382 |
| refs        | <= 9      |     273 | 0.061683 | 0.21465 |    0.1961  |   0.26293 |
| refs        | > 9       |     227 | 0.051095 | 0.17501 |    0.15502 |   0.22465 |
| mean_length | <= 2.417  |     245 | 0.083296 | 0.21501 |    0.1908  |   0.2604  |
| mean_length | > 2.417   |     255 | 0.031493 | 0.17902 |    0.16463 |   0.23128 |
| absent      | <= 0.1962 |     279 | 0.060963 | 0.22434 |    0.20272 |   0.28441 |
| absent      | > 0.1962  |     221 | 0.051717 | 0.1617  |    0.14555 |   0.19649 |

For absent, upper minus lower group F1@10 ranged from -0.0879 to -0.0092 across systems.

For mean_length, upper minus lower group F1@10 ranged from -0.0518 to -0.0262 across systems.

For refs, upper minus lower group F1@10 ranged from -0.0411 to -0.0106 across systems.

For tokens, upper minus lower group F1@10 ranged from -0.0550 to -0.0165 across systems.

### Qualitative evidence

The two records and their annotations are withheld from this distribution. Notebook cell 19 (zero-based) regenerates them locally.

### Runtime environment

Python 3.11.9 on Windows, CPU only. NumPy and pandas handle arrays and tables, SciPy handles inference and matching, NetworkX ranks nodes, scikit-learn fits features, NLTK stems, YAKE extracts, Torch and Transformers run sentence encoders, Matplotlib draws figures, Jupyter executes cells and tabulate formats audit tables.

- numpy==1.26.4
- scipy==1.14.1
- pandas==2.2.3
- matplotlib==3.9.4
- scikit-learn==1.6.1
- networkx==3.4.2
- yake==0.4.8
- nltk==3.9.1
- sentence-transformers==3.4.1
- transformers==4.48.3
- torch==2.6.0
- notebook==7.3.3
- tabulate==0.9.0

## Reading the results

**Corpus and graph (cells 11–12).** In the 19,305 original annotations, 2,456 are unigrams, 8,934 bigrams, 5,284 trigrams and 2,631 four or more tokens. The last category includes split hyphenated terms, so it is not a hard candidate ceiling. “Internet” appears 67 times, well ahead of “women” (22) and “simulation” (21). The distribution has a long right tail. Training counts are taller in part because training has twice as many documents. Test presence is 79.84%. Three test documents have no present references, leaving 497 for present-only metrics. In the kidney abstract (2007), the local links among finite, element and model help explain multiple nested predictions. Node area encodes full-graph PageRank and line width increases with co-occurrence count. A node isolated in the top-16 view can have neighbors outside it. TF-IDF assigns “finite element” 4 × 5.51086 = 22.04344, above “finite element model” at 3 × 7.21561 = 21.64683. None conveys the full high-fidelity qualifier.

**Selection and test retrieval (cells 7–10, 13–18).** Minimum training frequency two hurt TF-IDF at both phrase lengths. YAKE gained much more from allowing trigrams than from changing deduplication. The larger graph window helped at both damping values. MMR 0.3 won at both lengths, while 0.6 sacrificed relevance. On the held-out test set KeyBERT led the four systems at all three F1 cutoffs. Its precision fell from 0.300 to 0.206 as recall rose from 0.189 to 0.368. F1 gained just 0.0037 from ten to fifteen. Its present-only F1@10 rose to 0.270. YAKE had a slightly higher MRR@10 than KeyBERT, so first-hit quality and list quality give different rankings.

**Tradeoffs (cells 13–18).** The primary KeyBERT setting and MMR30 are the same run. Relative to cosine, diversification reduced redundancy by 0.117 and raised F1 by 0.032. A unigram limit removed most annotated expressions from consideration. Keeping boundary stopwords reduced TF-IDF F1 by 0.018. MiniLM achieved the highest aligned cosine as well as exact F1. MPNet's F1 differed by less than 0.001 despite roughly 6.4 times the measured embedding-based extraction cost in the first run. This small difference does not establish equivalence. TextRank is a useful time-sensitive option on this machine. Both transformer checkpoints can truncate long input (256 MiniLM and 384 MPNet subword positions), which also confounds the comparison.

**Paired and subgroup evidence (cells 15–18).** All six primary contrasts survived Holm correction. KeyBERT exceeded YAKE by 0.0489 F1, with a paired 95% interval of 0.0365 to 0.0605. YAKE's 0.0192 advantage over TextRank is smaller and comes with higher CPU cost. Every method scored lower in the upper group for each characteristic. KeyBERT fell from 0.284 to 0.196 when the absent fraction exceeded the development median. The fixed ten-slot budget and unavailable targets constrain recall, and the groups also differ in other ways.

**Error analysis (cells 19-20).** Record 2007 illustrates nested predictions, an incomplete phrase scoring 0.897 against a related annotation and a missing target. Record 2042 has all references present. A prediction with cosine 0.943 still omits the head noun. Recreate examples locally with authorized inputs.



### First measured test pass

| method         |   similarity |   redundancy |   seconds |     total |   wall_total |
|:---------------|-------------:|-------------:|----------:|----------:|-------------:|
| Cosine         |      0.47763 |      0.4595  | 0.28902   | 144.51    |     13.822   |
| Keep stopwords |      0.39352 |      0.29844 | 0.0021966 |   1.0983  |      1.0983  |
| KeyBERT        |      0.55673 |      0.34261 | 0.28987   | 144.94    |    147.43    |
| MMR30          |      0.55673 |      0.34261 | 0.28987   | 144.94    |    147.43    |
| MPNet          |      0.55066 |      0.34789 | 1.86      | 930.02    |    932.88    |
| TF-IDF         |      0.42894 |      0.25596 | 0.0012323 |   0.61615 |      0.61615 |
| TextRank       |      0.44922 |      0.43552 | 0.004299  |   2.1495  |      2.1495  |
| Unigrams       |      0.50447 |      0.23187 | 0.2893    | 144.65    |      1.6642  |
| YAKE           |      0.47744 |      0.32763 | 0.18613   |  93.067   |     93.067   |

## Execution record and independent checks

Experiments A through G completed on the official splits. No core or secondary experiment was skipped. The optional PromptRank-inspired extension was not run. The first complete Python pass took 1,729.42 seconds through error inspection. A fresh Jupyter kernel ran cells 1 through 22 in order in 603.81 seconds including startup and shutdown, with 575.98 seconds measured inside the workflow through error inspection. The second pass reused vectors and recomputed selection and rankings. It does not test fresh model downloads or cross-hardware bitwise determinism.

SHA-256 comparisons were identical for all 13 non-timing CSV/JSON/JSONL artifacts (nine tables, two prediction files and two exact metric files). The semantic file also matched exactly on ID, method, similarity and redundancy. Wall times vary and were excluded. All 4,500 saved method-document rankings passed length, finite-score and applicable cosine range checks. Six PNG displays were embedded. After the replay, cell 12 was separately re-executed with a circular layout to avoid label overlap and its output was refreshed. Explanatory Markdown was expanded. No ranking or evaluation logic changed. Notebook schema and code syntax passed final checks.

Initial network access required approval. Python 3.11.9 was already installed. An early notebook serialization error dropped lines and was corrected before measurement. An import attempted before installation finished failed. After installation pip check reported no broken requirements. The smoke test exposed an overwritten first cosine score, corrected by copying the first-step score vector before masking and asserting score bounds. Separate abstract and candidate batches eliminated avoidable padding, with a new cache key. The headless Python pass warned about interactive display, while the notebook rendered all plots. Windows emitted event-loop and local kernel warnings, and tqdm lacked its optional progress widget. PowerShell treated warning output as a nonzero wrapper status. The completed notebook has 11 executed code cells with no error outputs, and the replay reached the final hash comparison. Keep Jupyter local.

Checkpoints from https://huggingface.co/sentence-transformers/ are pinned in cell 2. MiniLM-L6 uses 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, MPNet uses e8c3b32edf5434bc2275fc9bab85f82640a19130 and paraphrase-MiniLM-L3 uses 4ca70771034acceecb2e72475f72050fcdde4ddc. The direct dependencies are pinned. Transitive versions and CPU scheduling can still change across installations.
