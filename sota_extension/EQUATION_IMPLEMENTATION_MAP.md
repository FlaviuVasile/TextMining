# Attention-Seeker BERT reconstruction

Source: [Lopez Zapata, Tang and Shimada, COLING 2025](https://aclanthology.org/2025.coling-main.335.pdf), short-document section 3.4, PDF page 5, equations 2–5 and small-model Table 6. The [pinned code](https://github.com/EruM16/Attention-Seeker/tree/e12063652d7ce8af7fddd2dae8e72f8aa2468aa8) supplies implementation details. This is a reconstruction of the BERT condition. The released main notebook uses Llama.

| Operation | Independent implementation |
|---|---|
| Input and candidates | Tag.java and phrases.native use CoreNLP tokenize/ssplit/pos, lowercase, minimum token length three, maximal noun chunks ending in a noun preceded by nouns or JJ, UGIR first-word filter. Retain all whole-word occurrences. phrases.suppress_nested removes unigram occurrences covered by matching multiword candidates in native mode. |
| Attention input | pilot.process requests eager, post-softmax, dropout-disabled FP32 maps. Dimensions come from outputs. No padding. CLS and SEP are never candidate positions. They participate in the pretrained model's internal attention and remain zeroed in score vectors. |
| Eq. 2 | phrases.align maps exact half-open character boundaries to WordPiece indices. attention.compute marks the union of spans as m. Start H=m. |
| Eq. 3 | For each map A calculate s=m⊙(A H), zeroing noncandidate query rows. This equals masking rows of A before the dot product. |
| Eq. 4 | r=mean(s) over sequence positions, including zeroed entries as in the repository. |
| Eq. 5 | Add r times A-transpose times s over heads and layers. Vectorized per layer via batched matrix multiply. No division by a sum of weights. The loop reference processes each head separately. |
| Refinement | Keep first B masked by m for single-pass control. Feed it back as H for exactly one further pass on unchanged maps. No new BERT inference or attention pruning. |
| Phrase scoring | attention.aggregate sums token scores per occurrence. phrases.rank sums occurrence scores and divides repeated unigram totals by count. Rank descending with stable span order. Retain first distinct normalized representative. |
| Uniform control | Average incoming mass across all heads and layers with special queries and keys excluded. No relevance weighting. This diagnostic is distinct from optimized SAMRank. |

## Departures and scope

The published BERT checkpoint and CoreNLP build are not pinned in the inspected Llama path. Java runs locally with raw source spans in place of server-returned normalized words. Whitespace-flexible case-insensitive whole-word matching and exact offset ends avoid the notebook's permissive prefix matches. This can change hyphen and punctuation behavior. The maximum is 510 content pieces plus two special tokens. All clipped or unmatched spans are recorded. For the shared candidate control the original case-sensitive generator supplies spans directly, with no native nested suppression. Overlapping spans are allowed. The project Porter deduplication and deterministic ties replace unordered set iteration. Shared candidates change attention weights as well as availability.

No natural development example in this pilot exceeded the limit. The automated test cuts an actual offset list early to exercise the exclusion path. This tests the boundary rule without synthesizing a document. Scores in the JSON are retained at token, occurrence and normalized ranking levels. Raw attention maps are released after each document.
