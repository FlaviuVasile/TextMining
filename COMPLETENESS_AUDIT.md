# Academic completeness audit

## Decision and scope

The initial 71-file set supported code review and arithmetic on summary tables. It could not support a complete audit of individual saved rankings, original notebook outputs or every historical execution step. The initial version was already published at commit `8b1b4afcc89a2b2e5a4247e2a07d6a3b90607617`. This report describes a subsequent local review package. No new publication is implied.

The comparison started from a recursive scan of keyphrase_extraction_project, independently of the earlier upload inventory. It covered 4,239 files outside the installed extension environment and separately inventoried 19,531 installed runtime files. The latter are machine-specific dependencies rather than project source. Their hashes remain in a private local ledger. All 4,165 protected artifacts matched the prior baseline, and the 25 recorded pilot artifact digests matched. Both ZIP backups were read member by member. Every file inside had the same SHA-256 as its extracted counterpart.

**Start here:** [peer review instructions](PEER_REVIEW_GUIDE.md) · [original-to-distribution crosswalk](FILE_MANIFEST.csv) · [distribution checksums](SHA256SUMS).

## What the initial 71 files contained

Fifty-seven original files were identical at their original paths. Six same-path copies differed: the main notebook, root README, AUDIT.md, MANUAL_VERIFICATION.md, CORRECTIONS_AUDIT.md and the pilot audit. The other eight were relocated notebook views or publication files. All main notebook cell sources were intact. Counts alone concealed missing historical tools, outputs and raw assessment inputs. The prior checks verified the selected upload, not the completeness of that selection.

## Evidence by requirement

| Requirement | Location and verification outcome |
| --- | --- |
| Complete notebooks | Entry points remain output-free. Four source-preserving copies with historical output are under [archive/executed](archive/executed/). The main, replay and pre-correction notebooks retain 88 out of 94 outputs each. Graph check retains 9 out of 10. Every retained output and all source cells were compared with the original. |
| Baseline algorithms | [Notebook](keyphrase_extraction.ipynb) zero-based cells 1, 3 and 5 contain acquisition, lexical normalization, exact scoring, TF-IDF, YAKE, weighted TextRank, CPU sentence encoders and greedy KeyBERT/MMR. Cell 9 selects MiniLM or MPNet and executes variants. No source was removed. |
| Completed comparisons | Cells 7–19, [results](results/) and [supplement](supplement/) cover the selection grid, k sensitivity, all and present references, encoder swap, pure cosine, MMR30, unigrams, stopword ablation, timing, groups and qualitative inspection. KeyBERT and MMR30 share a run. All six final PNGs, four metric tables and nine results tables/configurations are identical to the originals. |
| Retrieval and semantic evaluation | Cells 3 and 13, [supplement.py](supplement.py) and [metrics.py](sota_extension/metrics.py) preserve normalized matching, AP, RR, nDCG, continuous assignment, redundancy, cardinality-first threshold assignment, coverage and oracle conventions. The new [score checker](verify_scores.py) uses a separate matching formulation. |
| Paired inference | Cell 15, [intervals](results/tables/intervals.csv), [paired tests](results/tables/paired.csv) and the score checker cover pointwise intervals, signed ranks, Holm and rank-biserial effects. IDs sort as strings and paired differences round to 12 decimals. |
| Baseline predictions and examples | [test_ranks.json](evidence/test_ranks.json) contains 67,464 scored entries for 4,500 document–method rows, without source strings. [example_ranks.json](evidence/example_ranks.json), [case indexes](evidence/case_indexes.json) and [case measures](evidence/cases.csv) permit local reconstruction. |
| Attention-Seeker | All 12 original extension Python files and Tag.java are included unchanged. See [attention.py](sota_extension/attention.py), [pilot.py](sota_extension/pilot.py), [pilot evidence](evidence/PILOT_RESULTS.csv), [saved ranks](evidence/pilot_ranks.json), [equations](sota_extension/EQUATION_IMPLEMENTATION_MAP.md) and [pilot audit](sota_extension/PILOT_AUDIT.md). Native and shared pools each have dynamic, single-pass and uniform scoring. The one-document trial and eleven-document development pilot are complete. |
| Settings and provenance | [Frozen baseline](results/tables/frozen.json), [proposed extension freeze](sota_extension/proposed_freeze.json), [model provenance](sota_extension/MODEL_PROVENANCE.md), [baseline requirements](requirements.txt), [pilot requirements](sota_extension/requirements-pilot.txt) and path-redacted environment inventories under evidence/ are included. The proposal is not evidence of a test run. |
| Historical scripts | [archive/helpers](archive/helpers/) adds download.py, graph_check.py, replay.py, report.py and finalize.py, first-pass timings, draft reports and two preview figures. Historical scripts are provided for inspection. The old downloader resolves mutable metadata and other helpers overwrite notebooks or reports. Do not run these as the reproduction entry point. Use the pinned notebook and extension assets.py instead. |
| Tests and audits | [Technical audit](AUDIT.md), [corrections](CORRECTIONS_AUDIT.md), [original recheck](INDEPENDENT_RECHECK.md), [manual guide](MANUAL_VERIFICATION.md), [pilot recheck](sota_extension/INDEPENDENT_PILOT_RECHECK.md), [test suite](sota_extension/test_pilot.py), [independent attention](sota_extension/independent.py) and [cached baseline checks](sota_extension/baseline_check.py) are available. Legacy checks of absolute paths or full trees require private backups. |
| Documentation | The [academic README](README.md) is the current narrative. [Original README](archive/ORIGINAL_README.md) preserves the old instructions. The literature, feasibility and implementation plan are pre-pilot records. The pilot audit supersedes their status and timing assumptions. |

## Direct checks on the expanded package

- Reconstructed the two test prediction files, supplementary cases, both pilot prediction files and the complete PILOT_RESULTS.csv in memory from the authorized corpus. All six byte streams matched their original SHA-256 values, including original line endings and ordering.
- Recomputed normalized hits against the recovered rankings, 26,919 exact rows, 4,500 semantic alignment and redundancy rows, 13,500 thresholded rows and cosine sums, four bootstrap intervals and all six paired comparisons. These checks used existing scores and cached vectors without running encoders.
- Independently checked 66 pilot rankings from recorded token and occurrence scores, alignment endpoints, the repeated first record and all 396 exact and candidate-coverage rows. The earlier FP64 attention check is documented separately. It was not rerun here.
- Previously recorded CPU timing and memory readings remain historical observations. They are not replicated by copying a cache. Pilot semantic P/R/F1, similarity and redundancy are preserved in the score tables. Recomputing those values from fresh embeddings still requires the semantic judge.
- No current evidence establishes a full 500-document Attention-Seeker evaluation, a local MUDY implementation, PromptRank inference or completion of modern Experiments H–K. The proposed statistical family is separate from the six completed baseline contrasts.

## Reading the file manifest

Every original project file outside the installed runtime has one row. The original columns describe the private research path, bytes and SHA-256. The ready columns describe the actual distributed counterpart. Several originals can map to one identical copy. The status field distinguishes same-path identity, relocation, duplicate, sanitized notebook or manifest, edited report, recoverable evidence and exclusion. A recoverable file has a different representation, so its original digest must be checked after reconstruction. Distribution-only rows identify additional teaching or review material. The last column refers strictly to identical bytes at the same path in the initial 71. It does not treat an alternative representation as an exact copy.

| Disposition of original files | Count |
| --- | ---: |
| Identical at same path | 59 |
| Byte-identical relocated files | 21 |
| Duplicate represented by identical copy | 21 |
| Sanitized notebooks and environment manifests | 8 |
| Edited reports | 5 |
| Recoverable from stored evidence | 2,031 |
| Excluded from distribution | 2,094 |
| Total excluding installed environment | 4,239 |

## Recovery and residual limits

- **NB / DOC.** The notebook copies omit local-path warning streams, two raw example displays and their annotation comparisons, and the demo's raw document display. Cell metadata was cleared. Count and source checks do not imply identical notebook bytes. Audit copies summarize examples and redact personal paths. To obtain exact historical files, an authorized custodian must read the original relative path from the research backup and compare the manifest digest. Rerunning cannot recreate historical warnings, execution metadata or wall times byte for byte.
- **DATA / DEV.** Use only [Inspec at dd723264101153ba5ddf3451e65446346000f496](https://huggingface.co/datasets/taln-ls2n/inspec/tree/dd723264101153ba5ddf3451e65446346000f496). Download the specified split using its pinned resolve URL and verify the README hashes. The 11 development text files are title, one LF and abstract for the selected records. They are generated locally by the POS stage.
- **RESTORE / TIME.** Follow [the recovery guide](PEER_REVIEW_GUIDE.md) for the six distinct text-bearing files, two regression copies and 2,023 timing files as enumerated by the manifest. The text-free tables store lookup positions and score inputs. Reconstruction requires lawful access to the matching data. Do not publish recovered text.
- **MODEL / ASSET.** From the root notebook load sentence-transformers/all-MiniLM-L6-v2 at 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, all-mpnet-base-v2 at e8c3b32edf5434bc2275fc9bab85f82640a19130 and paraphrase-MiniLM-L3-v2 at 4ca70771034acceecb2e72475f72050fcdde4ddc. The pilot asset script uses google-bert/bert-base-uncased at 86b5e0934494bd15c9632b12f734a8a67f723594, CoreNLP 4.5.7 and the pinned stopword resource. Check digests before use. Hub metadata such as counters can change even if model weights are pinned.
- **VEC.** The 2,023 arrays comprise 1,015 MiniLM, 500 MPNet and 508 judge files. They are intentionally absent. The baseline workflow regenerates required arrays on demand. A clean run need not recreate every historical cache key. Numeric tolerances, device and library differences matter. Only the original cache can guarantee each historical digest.
- **ARCH.** Two redundant ZIPs, transient logs, an environment marker and a diagnostic resource record are excluded. Both ZIPs match the live tree member by member. Recompression can change their byte hashes. Original paths and digests identify the authoritative copies. The installed virtual environment should be rebuilt from the package lists. Its exact binary snapshot is private.
- **Unproven claims.** No new clean-room installation, full baseline generation, fresh judge encoding or full attention inference was executed during the audit. Availability of every historical dependency, bitwise model equivalence on another machine and full experimental reproducibility are not certified. The new checks establish data recovery and evaluation arithmetic, not the correctness of every upstream model operation or permission to redistribute upstream assets.
