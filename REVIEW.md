# Independent review

For the expanded local distribution, read [PEER_REVIEW_GUIDE.md](PEER_REVIEW_GUIDE.md). The clone command below retrieves only what has actually been published.

Start in a new directory with Git and Python 3.11 or later. These PowerShell commands read the public distribution. They do not download data, load models or execute the notebook.

```powershell
git clone https://github.com/FlaviuVasile/TextMining.git
Set-Location TextMining
git rev-parse HEAD
git status --short
py -3.11 -B .\verify_release.py
if ($LASTEXITCODE) { throw 'Distribution check failed' }
```

Record the commit ID and compare it with the one supplied by the researcher. Check that the working tree is clean. Read [verify_release.py](verify_release.py) before running it. It uses only Python's standard library. The [manifest](SHA256SUMS) covers every distributed file except itself. A checksum stored beside a file checks consistency, not publisher identity.

## What to verify

1. Expect PASS lines for file integrity, aggregate exact scores, thresholded macro scores and pilot counts. The script checks three output-free notebooks, recomputes document means with absolute tolerance 1e-12, and prints six development F1 means. Expect 0.359643 for native dynamic and 0.151716 for shared dynamic.
2. Compare the [frozen choices](results/tables/frozen.json) to the development maxima in [validation.csv](results/tables/validation.csv). Inspect the [paired differences](results/tables/paired.csv) in first-minus-second order. The primary MiniLM and MMR30 labels share predictions.
3. For an independent method audit, inspect the notebook source, [threshold matching](supplement.py), [BERT equation map](sota_extension/EQUATION_IMPLEMENTATION_MAP.md) and [independent attention check](sota_extension/independent.py). The offline checks verify arithmetic on stored scores. They cannot establish whether the underlying extraction was correct.
4. For authorized reproduction use a separate working copy. Follow [installation](README.md#installation-and-reproduction), [dataset checks](README.md#verification-and-scientific-integrity) and [publication notes](PUBLICATION.md). Reacquire the pinned inputs directly from their providers under applicable terms. Compare rerun metrics to this untouched checkout. Historical manifests and raw annotations are intentionally absent. Reruns change timing files and can overwrite evidence.
5. The modern method has development evidence only. No full held-out Attention-Seeker or MUDY result is included. Report discrepancies with the commit ID, package versions, metric, document ID where applicable and numerical difference. Avoid posting raw examples, credentials, private paths or notebook outputs to public issues.
