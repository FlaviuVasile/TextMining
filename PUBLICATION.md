# Publication and reproduction notes

This public distribution is prepared for [FlaviuVasile/TextMining](https://github.com/FlaviuVasile/TextMining). Keep the original research workspace separate. No project license has been selected. Publication does not grant blanket permission to redistribute upstream materials.

## What this copy preserves

The primary notebook and two historical notebooks in archive/ retain the original cell sources. The entry copies omit outputs, execution counts and cell metadata. The archive/executed copies keep safe original outputs and counts. See [the audit](COMPLETENESS_AUDIT.md). The archive notebooks are historical checks, not entry points. Original implementation scripts, frozen choices, baseline metrics and figures are byte-for-byte copies. Additional numeric-only exports and recovery instructions are indexed in [FILE_MANIFEST.csv](FILE_MANIFEST.csv). AUDIT.md omits two complete Inspec examples. MANUAL_VERIFICATION.md uses a relative project path. Public audit copies summarize qualitative examples without reproducing the original annotation lists. The root README includes distribution notes. The original verified versions remain in the research workspace.

The correction and pilot reports describe that complete workspace. Their references to withheld files and historical hash checks require the original workspace. They cannot certify a fresh checkout. See results/metrics, results/tables, results/figures, supplement/macro.csv, supplement/matches.csv and sota_extension/pilot_scores.csv for the included evidence. The latter contains the pilot metric rows without the top-phrase column of the larger local report.

## Inputs and rights

Use only [taln-ls2n/inspec](https://huggingface.co/datasets/taln-ls2n/inspec) at [dd723264101153ba5ddf3451e65446346000f496](https://huggingface.co/datasets/taln-ls2n/inspec/tree/dd723264101153ba5ddf3451e65446346000f496). The dataset card lists the license as unknown. Do not redistribute raw titles, abstracts, annotations or example records without confirmation. Stored numerical results use document IDs. Figures and scientific commentary may contain short technical terms. Review these before widening access.

| Split | Documents | SHA256 |
| --- | ---: | --- |
| train | 1000 | edd9ce5f147bc7a5f8f2d285acbcd3458ce1d8a5cc1251db2b2cd621dad66d36 |
| dev | 500 | c2d1eea6f2ed5db76d6977787a390b2529fd15e8448317451a00105c2013e6eb |
| test | 500 | 71f67443d6b71970b21f3adbb3464b31829c863c90e6f5fa9e42fa5b81505bae |

The notebook references versioned Sentence Transformer models. The pilot also uses [BERT](https://huggingface.co/google-bert/bert-base-uncased), [Stanford CoreNLP](https://stanfordnlp.github.io/CoreNLP/) and the [Attention-Seeker stopword list](https://github.com/EruM16/Attention-Seeker/tree/e12063652d7ce8af7fddd2dae8e72f8aa2468aa8). CoreNLP is distributed under GPL v3 or later. No general reuse grant was confirmed for the upstream Attention-Seeker repository. Check each dependency and model card separately. This copy contains no third-party weights, tagger binaries or downloaded stopword files.

## Reproduction path

1. Use a disposable working copy on Windows with Python 3.11.9, curl, internet access and Java 21 for the optional pilot. The sibling .venv must be dedicated to this project. Follow README for the baseline notebook. Its setup cell downloads split files and resolves the pinned model snapshots on demand. Check the three cache file hashes against the table above. Running the notebook regenerates local predictions and caches and overwrites results in that working copy.
2. After baseline generation, run `..\.venv\Scripts\python.exe -B supplement.py` from the project root. This consumes the locally generated predictions and semantic cache. The excluded cases.csv contains annotations.
3. For the BERT development pilot, first install the full recorded package list into that disposable parent environment with `..\.venv\Scripts\python.exe -m pip install -r sota_extension\requirements-pilot.txt`. Check with pip check. The pilot environment builder copies installed distributions by name. Baseline requirements alone do not guarantee every optional package. From sota_extension use the recreation block in INDEPENDENT_PILOT_RECHECK.md. It creates env, retrieves the pinned BERT resources, Stanford JARs and stopwords, and recreates the development-only artifacts. The judge uses the baseline's local model snapshot. No modern test evaluation is authorized by this guide.
4. Compare numerical outputs with a pristine copy. Timings, local paths and generated execution metadata will vary. The historical research workspace is not replicated. Manifest copies omit local interpreter paths, and large backups stay private. Fresh reproduction has been checked statically only. Availability of all dependencies and numerical parity on a clean machine require a separate run.

## Before sharing changes

The ignore file uses a path allowlist. Add new deliverables only after content review. Git ignore rules cannot protect an already tracked notebook or document if it is saved with personal paths, credentials or dataset text. Review diffs, remove outputs and keep local verification artifacts outside the distribution. Check author name and email settings before any commit. No credentials are required in project files.