# Peer review from the evidence package

Compare the supplied commit or local snapshot with the researcher before relying on any results. The historical 71-file release predates these checks. If this guide is missing from a clone, request the reviewed revision. No experimental run is required for steps 1–3.

## 1. Establish the scope

See the [dependency audit](DEPENDENCY_AUDIT.md) for a Python launcher fallback, explicit kernel selection, observed package versions and resource checks.

Use Windows PowerShell at the root of a pristine copy. Read the scripts before executing them. Keep one untouched copy for comparison. [FILE_MANIFEST.csv](FILE_MANIFEST.csv) maps the research tree to this distribution. [SHA256SUMS](SHA256SUMS) covers the distribution except itself. The manifest excludes its own digest and that of SHA256SUMS to avoid a circular dependency. Check the external inventory or an independently obtained commit hash to authenticate the checksum file.

```powershell
py -3.11 -B .\verify_release.py
if ($LASTEXITCODE) {throw 'Integrity or aggregate mismatch'}
Import-Csv .\FILE_MANIFEST.csv | Group-Object status | Select-Object Name,Count
```

This standard-library test checks hashes, output-free entry notebooks and aggregated exact and threshold scores. The four copies in [archive/executed](archive/executed/) intentionally retain historical outputs. Open them as evidence only. Running them in their subfolder can change relative paths. For new calculations use the root notebook. See [the audit](COMPLETENESS_AUDIT.md) for all redactions.

## 2. Recompute the published baseline arithmetic offline

Use a dedicated Python 3.11 environment with the pinned NumPy and SciPy versions. NLTK is needed in step 3. This example creates a **new** environment in an unused sibling folder. Skip installation if those versions are already available. Installation needs package access. Verification itself makes no network requests.

```powershell
if (Test-Path ..\.review-env) {throw 'Choose an unused review environment path'}
py -3.11 -m venv ..\.review-env
$py = (Resolve-Path ..\.review-env\Scripts\python.exe).Path
& $py -m pip install numpy==1.26.4 scipy==1.14.1 nltk==3.9.1
if ($LASTEXITCODE) {throw 'Dependency installation failed'}
& $py -B .\verify_scores.py
if ($LASTEXITCODE) {throw 'Metric verification failed'}
```

[verify_scores.py](verify_scores.py) independently evaluates the numerical inputs in [score_inputs.csv](evidence/score_inputs.csv). Hit strings store binary relevance in rank order, with no trailing padding. Original reference counts after normalization are scope-specific. Cosines are row-major prediction by reference in historical order, and redundancy pairs are the strict upper triangle. Both come from the original cached judge vectors. They contain neither embeddings nor raw phrases.

The checker computes exact P, R, F1, AP, reciprocal rank and nDCG at 5, 10 and 15, with 500 all-reference and 497 present-reference documents. It solves the continuous assignment and independently computes maximum eligible cardinality by bipartite graph matching. It then uses a constrained assignment with dummy columns to maximize cosine at that cardinality. It checks all threshold counts, sums and scores. The same script reproduces percentile intervals and all six Wilcoxon contrasts including signed rank-biserial effects and Holm adjustment. Expected totals are 26,919 exact, 4,500 continuous and redundancy, 13,500 threshold, four interval and six paired rows. Absolute tolerances are 1e-12 for exact, threshold retrieval and statistical values, and 2e-6 for cosine-derived sums, alignment and redundancy. An arithmetic match does not prove that the vectors or ranks were generated correctly.

## 3. Verify saved rankings against the official inputs

Obtain authorized copies of dev.jsonl and test.jsonl directly from the [pinned Inspec distribution](https://huggingface.co/datasets/taln-ls2n/inspec/tree/dd723264101153ba5ddf3451e65446346000f496). The scripts reject other hashes. Training data are unnecessary for this check. Set the folder interactively and keep any reconstructed material outside shared directories.

```powershell
$cache = Read-Host 'Directory containing the verified dev.jsonl and test.jsonl'
& $py -B .\restore_predictions.py --cache $cache
if ($LASTEXITCODE) {throw 'Prediction reconstruction failed'}
& $py -B .\verify_scores.py --cache $cache
if ($LASTEXITCODE) {throw 'Hit verification failed'}
& $py -B .\verify_pilot_evidence.py --cache $cache
if ($LASTEXITCODE) {throw 'Development score mismatch'}
```

The first command reconstructs six original payloads in memory and checks their SHA-256 values. The test rankings include 67,464 scored phrases across 500 documents and nine labels. Numeric token references encode positions in the original title, LF and abstract. A third component indicates lowercasing. These positions are lookup keys for reconstructing strings, not necessarily their first linguistic occurrence or a contiguous phrase boundary. References come from the local source. The BERT pilot retains separate true occurrence offsets, scores and alignment exclusions. The case indexes point into the corresponding document's local reference and ranking lists. Numeric encodings are intended to prevent bundling source text. They provide no anonymity or access control for someone who already has the corpus.

The second check recomputes both sets of hit masks using Porter normalization and the original text. The third recomputes all 66 pilot rankings from the stored occurrence scores, checks token sums, alignment endpoints, first-document determinism, exact metrics and candidate coverage for all 396 rows. It does not recompute the attention matrices or re-encode semantic vectors.

If authorized and needed, add `--private-output <new-folder>` to restore_predictions.py, substituting a new private directory outside the checkout. The six paths match the source layout. Never commit the reconstructed files. To independently recover original recorded encoding times, read [encoding_times.csv](evidence/encoding_times.csv) as strings and write the seconds field verbatim in ASCII without a newline at each original_path in a separate private folder. Check the manifest hash. Timings are observations, not a way to reproduce the runtime of another machine.

## 4. Review the algorithms and optional full reproduction

Read the [main notebook](keyphrase_extraction.ipynb), [supplement](supplement.py), [attention implementation](sota_extension/attention.py) and [equation mapping](sota_extension/EQUATION_IMPLEMENTATION_MAP.md). For authorized model-based reproduction follow the [README](README.md#installation-and-reproduction) in a disposable copy. The baseline generates the caches and reference predictions expected by supplement.py and baseline_check.py. The optional pilot requires the separate extension setup, original upstream stopwords, CoreNLP, BERT and the local MiniLM judge. It must start with one development document. Follow the [independent pilot instructions](sota_extension/INDEPENDENT_PILOT_RECHECK.md) for the numerical pass only after local regeneration. Historical full-tree checks in older guides require the original workspace. They cannot pass in this distribution.

No training, ranking inference, experimental threshold selection or modern held-out evaluation is part of this offline audit. Compare scientific outputs separately from elapsed times. If reporting a mismatch, include the revision, environment, anonymous document ID, score, expected value and observed value without personal paths, credentials, text or annotations.
