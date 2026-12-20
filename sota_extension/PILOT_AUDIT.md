# Attention-Seeker BERT development pilot

**Decision: CPU feasibility demonstrated for this development sample. Await approval for any full evaluation.** The 2025 BERT condition was reconstructed using the published two-pass equations. Neither MUDY implementation nor inference was part of this revised BERT-only phase. The prior literature discrepancy remains outside this pilot. No replacement method ran.

Only the first ten development IDs in file order (1833, 1876, 1605, 1640, 151, 1504, 1541, 1680, 1539, 1913) plus 1604, the longest by whitespace-delimited abstract length (277 words), were used for new inference. Inputs were title, newline and abstract. The safety trial used 1833 alone. The following tables describe the subsequent 11-document run, counting 1833 once. No modern test inference, test tuning, or new significance claims.

## Measured resources

Windows CPU FP32, batch 1, two Torch threads, one interop thread, no workers, evaluation and inference modes. Separate sequential Java, BERT and semantic judge processes. The guard checks system headroom before launching each process, before model loading and per document or judge string. Every 40 ms it samples available physical memory and process private bytes and reads the Windows working set high-water mark. Abort below 1.5 GiB free or beyond process caps (Java 1.45, BERT 2.1, judge 1.65 GiB). BERT entry minimum 3.35 GiB, Java 2.65 and judge 2.6. No memory abort occurred. Sampling cannot rule out every transient pressure event or OS page fault. Peaks exclude the small supervising process.

|Run and process|Wall seconds|Peak working set GiB|Max sampled private GiB|Minimum free GiB|
|---|---:|---:|---:|---:|
|One POS|2.919|0.278|0.438|3.523|
|One BERT|32.147|1.082|1.301|3.035|
|One semantic|16.007|0.447|0.486|3.832|
|Eleven POS|2.324|0.301|0.435|3.985|
|Eleven BERT|21.621|1.112|1.319|3.198|
|Eleven semantic|17.678|0.449|0.520|3.865|

Summed measured stage walls including imports, verification and output writes were 51.07 s for one and 41.62 s for eleven. Separate launches had different startup costs. The latter includes 13.42 s of BERT-process imports and startup and 0.577 s for tokenizer, weight checksum and model loading. Cumulative annotation took 0.432 s, candidate construction 0.053 s, tokenization 0.017 s, BERT inference 4.128 s and alignment plus vectorized ranking 0.153 s native and 0.196 s shared. Stage timers overlap their parent process walls. They must not be added twice. Independent checks and setup are separate. No saved neural attention maps were used for inference.

**Runtime scenario for H–K.** Native and shared pools, both controls and the dynamic method share one BERT pass per document. Repeating the measured entire 11-document workflow in 46 blocks for 500 documents would take about 32 minutes including repeated starts and semantic judging. Reserve roughly 35–45 minutes with reporting and a cached replay allowance. This is a scheduling estimate, not a measured 500-document benchmark. One persistent process per stage may be much faster. Separate cold launches, memory pressure or longer token sequences may cost more. The estimate excludes MUDY and baseline re-extraction. Full cache comparisons remain pending.

## Development evidence

Macro all-reference @10. Semantic P, R, F1 and hits for each threshold, all exact cutoffs, present scope and predictions are in PILOT_RESULTS.csv (local only, `PILOT_RESULTS.csv`). AP and RR are per document. Their means give MAP and MRR. Threshold columns such as F10.7 denote F1 at 0.70. Semantic columns appear once per method and document on all-reference k=10 rows. Shared timings repeat across rows. Do not sum those repeated fields.

|Pool and method|P|R|F1|MAP|MRR|nDCG|Alignment|Redundancy|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Native two-pass|.37273|.42012|.35964|.24798|.68485|.46695|.61487|.19540|
|Native single|.36364|.41533|.35337|.22724|.62424|.43962|.61214|.19711|
|Native uniform|.37273|.41566|.35613|.21794|.57879|.42853|.61340|.19011|
|Shared two-pass|.14545|.17890|.15172|.06181|.33636|.17041|.49275|.29657|
|Shared single|.14545|.17289|.14802|.05346|.32374|.16274|.48499|.29224|
|Shared uniform|.11818|.13427|.11882|.04007|.29015|.13270|.48825|.24760|

Native two-pass semantic F1 was .55634, .50941 and .45589 at .60, .70 and .80. Native oracle F1 averaged .48374 with .53304 coverage versus .56795 and .67174 shared. Higher availability did not translate into stronger shared ranks. Different masks and overlapping candidates change both scoring and eligibility. This deliberately small sample is unsuitable for method selection or population conclusions.

## Validation

* Detailed predictions (local only, `pilot_predictions.json`) retain offsets, occurrence-level scores, first-pass, second-pass and uniform vectors, excluded candidates, shapes and timings. There were 423 native and 1,596 shared retained occurrences. All 71 exclusions were nested unigrams. No observed sequence was truncated. Shapes were 12 layers × 1 × 12 heads × n × n with n from 73 to 344.
* Six automated tests passed for assignment, empty inputs, repeats, clipped offset handling, zero paired differences and stored outputs. Separate loop and vectorized paths agreed on every normalized rank list across 66 combinations. Maximum absolute token error 0.006836 on large unnormalized sums, maximum relative error 9.29e-7 or less. Acceptance uses absolute plus relative tolerance 2e-5 each. The first document reproduced exactly across independent launches for all six conditions.
* Independent re-encoding and NumPy FP64 contractions passed all 11 documents, both pools and both relevance passes. Maximum relative error 4.24e-7, identical ranks. Independent NLTK chunk sets, character endpoints and 396 F1 rows passed. This checks local equations and spans, without validating equivalence to an unavailable author BERT run.
* Archived baseline arithmetic only, using saved ranks, references and cached vectors. Reproduced 26,919 exact rows, 4,500 continuous alignment and redundancy rows, 13,500 thresholded rows, four intervals and six paired comparisons. No original extraction was run. Exact, thresholded and paired tolerance 1e-12, continuous tolerance 2e-6. Differences must be rounded to 12 decimals and aligned in lexicographic ID order for paired sampling.
* Resolved issues included missing cloudpickle, a Windows launcher stub obscuring process memory, a Python tuple versus serialized list comparison, and the initial mismatch in paired statistics ordering and rounding. The reported numbers use successful monitored runs. No frozen baseline was edited.
* [Equation map](EQUATION_IMPLEMENTATION_MAP.md), [provenance](MODEL_PROVENANCE.md), [verification commands](INDEPENDENT_PILOT_RECHECK.md) and [proposed configuration](proposed_freeze.json) document scope and deviations. The latter remains proposed pending explicit approval. PILOT_BEFORE.json and PILOT_AFTER.json inventory the protected originals. All three dataset checksums must match the earlier verified manifest.
