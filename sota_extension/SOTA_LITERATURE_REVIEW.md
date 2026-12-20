# Modern unsupervised extraction on Inspec

Review cutoff 20 December 2026. Targeted searches of ACL Anthology, arXiv, ACM and IEEE covered the named systems and newer unsupervised Inspec work. Crossref confirms the [SIGIR record](https://api.crossref.org/works/10.1145/3805712.3809682) and [BDEE record](https://api.crossref.org/works/10.23919/BDEECPS00013.2026.00026). This is a focused review, with no claim of exhaustive coverage or of a best system. Supervised expert training such as [SEKE](https://aclanthology.org/2025.findings-emnlp.764/) falls outside the unsupervised comparison.

## Published evidence only

F1 percentages in cutoff order 5 / 10 / 15. The [comparison table](SOTA_METHOD_COMPARISON.csv) records the source revisions and resource estimates. No local modern scores exist. I could not verify separate Inspec precision and recall triples in these main comparisons. They cannot be recovered from macro F1. A count of 500 does not establish identical split IDs, title concatenation, absent references, stemming, candidate deduplication, short-list denominators or averaging. Never subtract these scores from local metrics.

### Attention-Seeker

[Attention-Seeker: Dynamic Self-Attention Scoring for Unsupervised Keyphrase Extraction](https://aclanthology.org/2025.coling-main.335.pdf). Erwin Daniel Lopez Zapata, Cheng Tang, Atsushi Shimada. COLING 2025. [Official source at inspected revision](https://github.com/EruM16/Attention-Seeker/tree/e12063652d7ce8af7fddd2dae8e72f8aa2468aa8).

Tables 1, 2 and 6 give 500 Inspec abstracts, Porter stemming and duplicate removal. Llama 3 8B yields 35.49 / 40.14 / 39.22, BERT 34.54 / 40.31 / 40.15 and GPT-2 34.14 / 39.46 / 38.89. BERT is a published smaller-model condition. Its 40.31 versus 38.26 for the paper's BERT uniform baseline motivates a paired local test. There is no evidence here of a significant local gain.

For the short-document algorithm (equations 2–5), let m mark subwords in POS candidates. Start H=m. For every layer and head with attention A, compute s=m ⊙ (A H), r=mean(s), and sum r Aᵀs across maps to obtain B. Mask B back to candidates and repeat once on the same maps. Exclude special tokens. The short notebook sums token scores over occurrences and averages repeated unigrams. Unlike KeyBERT's isolated candidate cosine and MMR, this uses interactions within the document. Dense masks weaken discrimination and POS omissions affect both eligibility and weights. Attention is evidence for ranking, with no guarantee of semantic equivalence.

### MUDY

[MUDY: Multi-Granular Dynamic Candidate Contextualization for Unsupervised Keyphrase Extraction](https://doi.org/10.1145/3805712.3809682). Hyeongu Kang, Susik Yoon. SIGIR 2026. [Official source at inspected revision](https://github.com/HgKang1/MUDY/tree/11e0710d35e5d74e792fe37568dbe493556b747e).

[Full text](https://arxiv.org/html/2605.00597v1), sections 4–5. **No Inspec score.** Table 1 covers DUC2001, WikiHow, NUS and SemEval2017. Table 6 adds KPTimes, StackExchange and KP20k. The paper reports stemmed F1 at 5/10/15 including absent keys. An Inspec study would test transfer to short technical abstracts where local topic shifts may be weak.

For each noun-phrase occurrence, adjust decoder cross-attention with a widening Gaussian over its position and a mixture over three semantically similar candidates, retaining high-alignment token evidence. Score the candidate tokens by length-normalized conditional log likelihood with positional weighting. Multiply global incoming attention G by normalized local sentence-window attention L. Equation 12 gives p / (1 + log(1 + λGL)). The released T5 inference instead divides the signed score by 1 + λ log(1 + min(GL,2.5)). These differ even for identical inputs. Report both explicitly. A generic T5 likelihood reranker misses the candidate-dependent cross-attention and local evidence.

### PromptRank

[PromptRank: Unsupervised Keyphrase Extraction Using Prompt](https://aclanthology.org/2023.acl-long.545.pdf). Aobo Kong, Shiwan Zhao, Hao Chen, Qicheng Li, Yong Qin, Ruiqi Sun, Xiaoyan Bai. ACL 2023. [Official source at inspected revision](https://github.com/HLT-NLP/PromptRank/tree/69809394dc2fd7e93f570c66b7f536ffb59ce8dc).

Tables 1–2 report 500 Inspec documents and 4,912 references, stemmed and deduplicated top-k evaluation, 31.73 / 37.88 / 38.17. Score the teacher-forced candidate token log probabilities after the decoder prompt, summed and divided by token length^0.6. Multiply by position/document length + 1.2×10⁸/document length³. Unlike document-to-phrase cosine, this evaluates conditional generation without free-form decoding. Prompt wording, length and early positions can bias ranks.

### SAMRank

[SAMRank: Unsupervised Keyphrase Extraction using Self-Attention Map in BERT and GPT-2](https://aclanthology.org/2023.emnlp-main.630.pdf). Byungha Kang, Youhyun Shin. EMNLP 2023. [Official source at inspected revision](https://github.com/kangnlp/SAMRank/tree/6d03dfae3b5be053b38b392a648c12f927967239).

Tables 2–3 cover 500 Inspec documents. BERT gives 33.96 / 39.35 / 39.73 and GPT-2 33.92 / 39.44 / 39.72. For a selected head, add incoming attention mass and proportional attention from redistributing attention according to global importance, then aggregate token scores over candidate spans. The paper identifies different best heads by corpus (Inspec BERT layer 3 head 11). Head search can introduce selection bias. Never select a head on the local test split. Uniform pooling is a distinct control.

### MDERank

[MDERank: A Masked Document Embedding Rank Approach for Unsupervised Keyphrase Extraction](https://aclanthology.org/2022.findings-acl.34.pdf). Linhan Zhang, Qian Chen, Wen Wang, Chong Deng, ShiLiang Zhang, Bing Li, Wei Wang, Xin Cao. Findings of ACL 2022. [Official source at inspected revision](https://github.com/LinhanZ/mderank/tree/60d01f7951c8a959af8dd89789fbc050989c9c85).

The six-corpus F1 table gives BERT 26.17 / 33.81 / 36.17 on Inspec. The precise split identity is unconfirmed. Compare like-length representations by ranking on 1 − cosine(E(document), E(document masked at candidate occurrences)). This avoids a short phrase versus long document comparison but repeated masking is costly and favors disruptive spans. Keep the separately trained KPEBERT rows distinct. No external training data are proposed.

### FUSERank

[FUSERank: Large Language Model Fusion-Based Unsupervised Keyphrase Extraction with Embedding Ranking](https://doi.org/10.23919/BDEECPS00013.2026.00026). Yanyan Wang, Yuekui Li, Haixia Liu, Fei Li, Long Zhao, Kuang Xu. BDEE 2026. [IEEE abstract](https://ieeexplore.ieee.org/abstract/document/11716037).

The abstract describes fusing multiple language models' candidates then ranking and filtering by embedding similarity. It mentions Inspec and a relative comparison without enough protocol detail to assign an absolute metric here. Full equations, checkpoint sizes, split, precision, recall, F1, dependency stack, memory, official code and licensing remain unverified. Cost includes the sum of generation costs plus embedding ranking. Exclude until reproducibility and CPU-only operation can be established.

## Provenance and comparability

GitHub returned null repository license metadata for the five linked implementations. No general reuse grant was verified. MUDY's README separately identifies modified Transformers files as Apache 2.0 derivatives. Use independently written implementations from the papers and document any separately licensed dependencies. Code availability does not establish Windows compatibility.

Pretraining sources include web text for [T5](https://huggingface.co/google-t5/t5-base), books and Wikipedia for [BERT](https://huggingface.co/google-bert/bert-base-uncased), web material for [GPT-2](https://huggingface.co/openai-community/gpt2) and public online data for [Llama 3](https://huggingface.co/meta-llama/Meta-Llama-3-8B). Abstracts or related material could have appeared in pretraining. Neither a frozen checkpoint nor lack of supervised fine-tuning establishes decontamination. The proposed revisions pin today's available artifacts, not proven author snapshots. Use only the approved local Inspec files for any experiment.
