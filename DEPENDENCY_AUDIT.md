# Dependency and execution audit

This review started with public commit `5fc4bb5848dd7c7848465015674db411e81a9677`. The new checks and documentation are local additions to that snapshot. See the [source trace](DEPENDENCY_TRACE.csv), [observed dependency versions](dependency-versions.txt), [artifact ledger](FILE_MANIFEST.csv) and [review procedure](PEER_REVIEW_GUIDE.md).

## Findings from a separate checkout

| Scope | Verdict | Evidence |
| --- | --- | --- |
| Recursive reconciliation | PASS | 4,239 research files and 19,531 files of the private installed environment matched prior SHA-256 ledgers. Every file in both ZIP archives matched its extracted counterpart. |
| Source and configurations | PASS | 18 original Python files and Tag.java match byte for byte. All 70 cells in the four original notebooks match the archived sources in order. All original JSON files parsed. Frozen baseline and proposed extension settings remain distinct. |
| Static dependency coverage | PASS | Parsed Python and notebook code, resolved local imports and checked external distribution metadata. All seven distributed notebook views use the pinned Inspec endpoint. No required personal path surfaced. |
| Fresh review installation | PASS | Fresh Windows CPython 3.11.9 environment with NumPy 1.26.4, SciPy 1.14.1 and NLTK 3.9.1 passed pip check and all four review scripts in a new public clone. The launcher on this host could only see 3.10, so an explicit 3.11 interpreter was used. |
| Dataset acquisition | PASS | Fresh downloads matched all three historical digests. The only benchmark identified was [Inspec at the pinned revision](https://huggingface.co/datasets/taln-ls2n/inspec/tree/dd723264101153ba5ddf3451e65446346000f496). Models and lexical resources have separate sources. |
| Numerical review | PASS | Recovered six text-bearing files in memory with original hashes. Verified 26,919 exact, 4,500 continuous and 13,500 threshold rows, four intervals, six paired comparisons, 66 pilot rankings and 396 pilot exact and coverage rows. Both cached-input and dataset-free score checks passed. |
| Full installation and scientific rerun | PARTIAL PASS | The existing parent environment passed pip check and an offline dry run with both requirements files. The full stack was not installed from scratch. No inference, re-embedding or new experiment was run. |
| Pilot execution | PARTIAL PASS | Downloaded and hash-checked CoreNLP 4.5.7 library and upstream stopwords. Compiled Tag.java using JDK 21 with annotation processing disabled. The models JAR, BERT and judge were not downloaded into the review clone. No live tagging or pilot unit suite was run. |
| Historical workspace recreation | PARTIAL PASS | Redacted material, exact historical caches, local paths and auxiliary scripts that rewrite files prevent a literal replay from a pristine clone. |

The trace lists imports, definitions, selected I/O calls, path literals and Java dependencies with source lines. Notebook cell indices start at zero. Duplicate notebook views repeat definitions. Computed names, branches, environment-dependent imports and third-party internals cannot be proved by static inspection. The CSV is an audit snapshot, not an execution log.

## Installation details

Use the [README installation procedure](README.md#installation-and-reproduction) in an unused directory. If the launcher misses the installed interpreter, use this fallback in PowerShell. Substitute the resulting executable for `py -3.11` in the guides.

```powershell
$python311 = Read-Host 'Full path to a trusted Python 3.11 executable'
& $python311 -c "import sys,struct; assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8"
if ($LASTEXITCODE) { throw 'Use 64-bit Python 3.11' }
# Example for the separate review environment
if (Test-Path ..\.review-env) { throw 'Use an unused parent directory' }
& $python311 -m venv ..\.review-env
```

Continue the review guide at the assignment to `$py`. For full reproduction use the separate sibling .venv specified by README. From the repository root, an optional constrained baseline install in that fresh environment is:

```powershell
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
& $py -m pip install -c dependency-versions.txt -r requirements.txt
if ($LASTEXITCODE) { throw 'Check availability of the observed Windows versions' }
& $py -m pip check
if ($LASTEXITCODE) { throw 'Resolve dependency conflicts' }
& $py -m ipykernel install --prefix (Resolve-Path ..\.venv).Path --name textmining311
```

For unattended execution add `--ExecutePreprocessor.kernel_name=textmining311` to the README nbconvert command. For interactive use select that kernel and inspect sys.executable. The version snapshot covers 116 distributions reached from baseline, pilot and notebook tooling in the inspected Windows environment. It documents IPython, threadpoolctl, nbclient, nbformat, nbconvert and ipykernel explicitly. It is not a cross-platform wheel lock or proof of historical versions on every run. Pilot setup still needs its own requirements file. Use a fresh pilot env because setup_env.py skips existing files and rewrites its pin list. Do not enable Python optimization because the research scripts use assertions.

## File and subprocess contracts

- Run the main notebook from the root, in order. Cell 1 invokes curl, sets seeds, creates directories and acquires train, dev and test. Existing files can bypass download. Check hashes before proceeding. Encoder downloads are lazy. The notebook writes the prediction JSONL, figures, tables and judge arrays. Names for the latter are computed from the input pool.
- Run supplement.py only after the baseline. Its train and test splits, predictions and judge arrays are private inputs. baseline_check.py also reads supplement/matches.csv and the metric and statistical tables. Recovered predictions alone cannot replace the arrays.
- Run the extension from sota_extension. assets.py fetches BERT, stopwords and both JARs. guard.py reads ../cache/dev.jsonl, creates dev0 through dev10 as needed, and launches Java source mode with a Windows classpath. POS logs feed pilot.py through the phrases and attention modules. score.py needs metrics, phrases, the predictions and ../cache/paraphrase-MiniLM-L3-v2. Run one before pilot. Ignore shipped timing JSON as proof of local success. Require fresh successful logs and memory checks.
- summarize.py reads predictions, stage timings and scores. test_pilot.py requires regenerated pilot_predictions.json for its saved-data test. independent.py requires the regenerated POS log, stopwords, BERT, local pilot outputs and dev input. The public numerical checks do not regenerate attention or semantic embeddings. No MUDY implementation or completed modern test result was identified.
- Archived helpers assume the historical root. report.py expects cache/audit_base.md. finalize.py expects cache/replay.ipynb, graph_check.ipynb, graph_review.png, findings.md and first-pass CSVs under cache. Historical files are relocated as documented in the manifest. graph_check.py produces the temporary graph after predictions exist. replay.py runs the notebook. The old downloader resolves mutable model metadata. These scripts can overwrite results and are for inspection. Historical checks of full-tree hashes require private originals.
- Production inputs are omitted intentionally. To check them in the disposable reproduction checkout, run the following from the root at the indicated stages. The new [resource checker](verify_resources.py) reads only local files and exits nonzero for missing or changed assets.

```powershell
& $py -B verify_resources.py dataset
# After the three sentence encoders have downloaded
& $py -B verify_resources.py encoders
# After extension asset acquisition
& $py -B verify_resources.py pos bert
```

Stop on any nonzero exit and compare the named resource with FILE_MANIFEST.csv. Metadata such as revision.json may drift even if weights match. Do not silently substitute revisions. In the clean clone the checker passed all three data files and correctly flagged the absent CoreNLP models JAR. All 44 historical input digests were checked against the original workspace.

## Exclusions and evidence boundaries

Each research exclusion is recorded in FILE_MANIFEST.csv. The 2,023 arrays had NumPy headers. The 33 sentence encoder files and eight pilot assets are external. The three dataset splits and eleven derived text files stay private. The two backup archives contain no unique files. The remaining fourteen diagnostics include installation, transient failures, private paths, output excerpts, a runtime marker, an environment check and an empty log. All 18 validation entries in study.log and all four in optimized.log matched the validation table. The private environment inventory is separate.

The sanitized replay.log timing trace below preserves the reported cumulative seconds for cells 1 through 22. Its final line reported 13 verified artifacts, no changes and 603.8068002999998 seconds overall. This is historical evidence only.

```text
2.3 2.3 24.0 24.0 24.0 24.0 31.3 31.3 429.9 429.9 565.7
565.7 570.1 570.1 591.0 591.0 591.5 591.5 599.6 599.6 599.9 599.9
```

All six final figures and archived previews are present. Original execution outputs with private paths or protected prose are intentionally withheld. Numerical evidence supports independent arithmetic checks. It does not by itself establish the origin of the vectors, exact historical timing, or byte-for-byte regeneration of distribution-specific evidence exports. No dedicated original export pipeline for the later publication package was found.
