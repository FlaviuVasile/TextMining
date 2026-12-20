# Corrections audit

## Preservation and scope

Before editing, I copied keyphrase_extraction.ipynb and the whole results tree to regression_baseline/ and hashed the notebook and every file in cache/ and results/. Before (local only, `regression_baseline/before.json`) and after (local only, `regression_baseline/after.json`) give per-file SHA256 values including model snapshots, revision metadata, split files, embeddings, predictions, metrics, tables and figures. The second manifest also covers supplement.py and its three CSVs. The notebook changed from `3c0af4dba724f5bb348bb6a3ec5edab888d2c79fbc3b572118109fa83827e9d3` to `9f8279e8aa47ea76742df35f23d6fa37e606785fdd854bdfe37bc64ed2591c55`. The two new Markdown files are this report and [the verification procedure](INDEPENDENT_RECHECK.md).

Only notebook sources at zero-based indices 3, 12, 13 and 19 changed. Cell 12 links this supplement. Cell 3 corrects the sole confirmed implementation bug. Reversing the dictionary values ordered normalized classes by last occurrence while retaining their first spelling. A,B,A yielded B,A. Forward insertion with setdefault gives A,B. The change affects 19/1000 train, 4/500 dev and 9/500 test lists. No representative changed. Cell 11 uses only counts. Exact scores use sets. Column permutation preserves the semantic optimum in exact arithmetic but can change tie choices, floating point summation and the ordered pool hash. Cells 13 and 19 explicitly call the original algorithm as baseline_order for scoring and example compatibility. The supplement reconstructs those same pools and looks up vectors in stable order. No model calls or cache writes.

## Semantic sensitivity

The original maximum cosine sum divided by ten admits weak matches and fewer than ten references limit its attainable value. It remains a continuous alignment measure. [Document results](supplement/matches.csv) and [macro means](supplement/macro.csv) add a separate retrieval interpretation for all nine labels. Before scoring I fixed inclusive cosine cutoffs 0.60, 0.70 and 0.80 as exploratory sensitivity settings. None is a standard or a test-selected operating point.

For the first ten distinct normalized predictions and g distinct all-scope references, give each eligible edge weight 1 + min(rows, columns) + cosine and other edges zero. The bonus exceeds the largest possible difference in eligible cosine totals for unit vectors. Hungarian maximization therefore prioritizes count and then similarity. Discard zero edges. For h retained pairs, semantic Precision@10 = h/10, Recall@10 = h/g (zero for g=0), F1@10 = 2h/(10+g). Unmatched and unfilled slots earn zero, every unmatched reference remains in g. Average each measure over 500 documents separately. KeyBERT macro F1 falls from 0.5239 through 0.4723 to 0.4121. Similarity alone cannot certify equivalence.

## Coverage and timing

Frozen TF-IDF uses lowercased one to three word candidates with endpoint stop filtering and minimum training document frequency one. Across test documents, 24,879 of 52,461 distinct document-candidate pairs occur in training. Local generation reaches 3,452 of 4,902 document-reference pairs after normalization (70.42%). Requiring an available lowercase training feature before normalization leaves 687 (14.01%). These pooled ceilings precede ranking. Document-local methods can propose unseen terms, so the comparison combines availability and ranking quality. The existing split vocabulary counts in results/tables/quality.csv measure a different quantity. No additional TF-IDF variant was introduced.

Cells 5, 9 and 13 distinguish measured per-call wall time (wall, summed as wall_total) from seconds (mean in efficiency.csv, summed as total). Wall includes cache reads on hits and computation on misses. For neural extraction, seconds subtracts the timed vectors call and adds the original stored batch encoding duration, including array assembly. This estimates uncached extraction. For other methods seconds equals wall. Identical configurations reuse records. For example Cosine has 1.57 s summed wall and 144.57 s estimated extraction. Neither measures the whole notebook. Encoder loading and TF-IDF fitting and feature lookup preparation happen before timing. Validation, semantic judging and reporting are outside extraction. No separate loading or fitting benchmarks were run.

## Error inspection

Cases (local only, `supplement/cases.csv`) uses the first test row at each extremum, with abstract whitespace length, all-reference exact F1@10 and KeyBERT minus YAKE gap. Other maxima use unique absent references, highest pair cosine within KeyBERT, highest wrong/missed cosine with disjoint normalized token sets, number of wrong/missed pairs sharing tokens and unique present references outside the candidate pool. Hits are normalized exact KeyBERT hits. All other pair examples are diagnostic only.

* Document 220 (18 words) and 2092 (322) have KeyBERT F1 of 0.143 and 0.129. Boundary filtering excludes a present phrase in 220.
* Both methods score zero on 308 with eight absent references. KeyBERT reaches 0.842 on 2142. On 2186 fourteen absent references constrain extractive recall.
* YAKE wins 0.462 to 0.154 on 408. KeyBERT wins 0.778 to 0.222 on 410. Neither case establishes typical performance.
* Documents 2032, 306, 388 and 404 illustrate redundancy, partial token overlap, a missing qualifier and a four-word target outside the length limit, respectively.

## State of the art

The experiment compares selected baselines. It cannot establish current leadership. These primary papers illustrate how unsupervised ranking has evolved. None supplies a directly comparable score. The first uses other corpora. For the others, shared cutoff names and Inspec do not establish identical split bytes, candidate constraints, reference scopes, normalization and missing-slot conventions.

* Corina Florescu and Cornelia Caragea, ACL 2017, [PositionRank: An Unsupervised Approach to Keyphrase Extraction from Scholarly Documents](https://aclanthology.org/P17-1102.pdf). Position-biased PageRank uses all word occurrences. KDD, WWW and Nguyen, ranked precision, recall and F1 at multiple cutoffs.
* Linhan Zhang, Qian Chen, Wen Wang, Chong Deng, ShiLiang Zhang, Bing Li, Wei Wang and Xin Cao, Findings of ACL 2022, [MDERank: A Masked Document Embedding Rank Approach for Unsupervised Keyphrase Extraction](https://aclanthology.org/2022.findings-acl.34.pdf). Ranks by embedding change after masking occurrences, also studying contrastive pretraining. Inspec, SemEval 2010 and 2017, DUC2001, Krapivin and NUS, F1 at 5, 10 and 15.
* Aobo Kong, Shiwan Zhao, Hao Chen, Qicheng Li, Yong Qin, Ruiqi Sun and Xiaoyan Bai, ACL 2023, [PromptRank: Unsupervised Keyphrase Extraction Using Prompt](https://aclanthology.org/2023.acl-long.545.pdf). Scores prompted candidate generation likelihood with an encoder-decoder Transformer on the same six benchmark names and F1 cutoffs as MDERank.
* Erwin Daniel Lopez Zapata, Cheng Tang and Atsushi Shimada, COLING 2025, [Attention-Seeker: Dynamic Self-Attention Scoring for Unsupervised Keyphrase Extraction](https://aclanthology.org/2025.coling-main.335.pdf). Dynamically weights self-attention evidence for phrase importance. Inspec, SemEval 2010 and 2017 and Krapivin, F1 at 5, 10 and 15.

Pending approval, add a CPU MDERank adaptation with frozen MiniLM, masking each candidate throughout the document and ranking by decreasing cosine distance from the unmasked embedding. Batch masked texts, pilot cost on dev, keep candidate rules and scoring fixed and label the adapted encoder explicitly. It requires roughly one extra document encoding per candidate. No implementation or pilot was run.

## Verification

PASS for all original cache and result bytes, including frozen settings, exact and semantic scores, redundancy, intervals and paired tests. Notebook schema, code compilation, unchanged outputs and all untouched cells passed. This checks retained artifacts without rerunning training, significance tests or the entire notebook. Synthetic tests passed for perfect, invalid, duplicate, competing, unequal, empty and adversarial matches and stable ordering. With [[1,.7],[.7,.6]] at .7, unconstrained matching retains one versus two. Independent graph optimization passed all 13,500 rows, all 4,500 original semantic and redundancy rows passed numerical replay and all supplementary CSVs matched in-memory regeneration. No existing results changed.
