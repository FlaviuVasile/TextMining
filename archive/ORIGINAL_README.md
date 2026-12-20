# Automatic Keyphrase Extraction

A CPU study of statistical, graph-based and transformer-based extraction on Inspec. Open **keyphrase_extraction.ipynb** for the complete implementation. See **AUDIT.md** for methods, evidence and limitations.

## Run on Windows

Use Python 3.11.9 (64 bit), curl, and several GB of free storage. From the project directory in PowerShell, create the environment only if the sibling .venv is missing.

```powershell
py -3.11 -m venv ..\.venv
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe -m pip check
..\.venv\Scripts\python.exe -m notebook keyphrase_extraction.ipynb
```

Choose the environment's Python 3 kernel and **Restart Kernel and Run All Cells**. For unattended execution from this directory use

```powershell
..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 keyphrase_extraction.ipynb
```

The first run downloads three JSONL files and three pinned Sentence Transformer checkpoints from Hugging Face. All inference is local. No credentials, GPU, external inference service or NLTK corpus is needed. The last cell accepts an index or a paragraph. A paragraph is processed locally and its vector cache remains on disk.

## Evidence and reruns

- results/tables contains corpus checks, validation scores, frozen parameters, TF-IDF examples, groups and statistical tests.
- results/metrics contains per-document and aggregate retrieval scores, semantic alignment, redundancy and timing.
- results/predictions contains ordered phrases with scores, original references and two detailed examples.
- results/figures contains 240 dpi PNGs. The notebook also displays them.
- cache holds source JSONL, checkpoints and reusable vectors with original encoding times. To force a cold run, rename cache before starting. Keep the same package versions. Timing varies with hardware and background work.

The primary source is [taln-ls2n/inspec](https://huggingface.co/datasets/taln-ls2n/inspec/tree/dd723264101153ba5ddf3451e65446346000f496). Its license is marked unknown. Check redistribution rights before sharing the data, notebook outputs or examples. Exclude the environment and cache when transferring the code.
