# Hardware and preservation record

20 December 2026, Windows. CIM identified AMD Ryzen 7 5800H with Radeon Graphics, 16 logical processors, AMD Radeon(TM) Graphics and NVIDIA GeForce RTX 3050 Ti Laptop GPU. Neither GPU will be used. Windows reported 16,153,928 KiB visible physical memory (15.41 GiB), 1,290,952 KiB free (1.23 GiB), and 349,336,739,840 bytes free on C (325.35 GiB). Free resources fluctuate. Java resolved to Eclipse Adoptium JDK 21.0.8.9. CoreNLP compatibility remains untested.

The parent .venv uses 64-bit CPython 3.11.9, torch 2.6.0, transformers 4.48.3 and nltk 3.9.1. Both manifests include the executable and full installed distribution inventory. The protected scope is every existing file under keyphrase_extraction_project except the new extension. No original file is used for output. The older before manifest points to saved notebook and result copies. The older after manifest points to the live files.

## Independent PowerShell verification

Start in keyphrase_extraction_project or its parent. Commands read the originals and fetch metadata or source text in memory. Online checks need public network access. Errors or rate limits are inconclusive. The archived CSV pins stay authoritative if upstream HEAD changes.

```powershell
$ErrorActionPreference = 'Stop'
if (Test-Path .\keyphrase_extraction_project) { Set-Location .\keyphrase_extraction_project }
$root = (Get-Location).Path
$s = Join-Path $root 'sota_extension'
function Assert-EqualValue($actual,$expected,$label) {
    if ($actual -cne $expected) { throw "FAIL $label $actual" }
}
$expected = @{
 train='edd9ce5f147bc7a5f8f2d285acbcd3458ce1d8a5cc1251db2b2cd621dad66d36'
 dev='c2d1eea6f2ed5db76d6977787a390b2529fd15e8448317451a00105c2013e6eb'
 test='71f67443d6b71970b21f3adbb3464b31829c863c90e6f5fa9e42fa5b81505bae'
}
foreach ($split in $expected.Keys) {
    $file = "cache/$split.jsonl"
    Assert-EqualValue (Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant() $expected[$split] $split
    $count = if ($split -eq 'train') {1000} else {500}
    Assert-EqualValue @(Get-Content $file).Count $count $split
}
'PASS split hashes and counts'
$actual = @{}
Get-ChildItem -File -Recurse -Force | Where-Object { !$_.FullName.StartsWith("$s\") } | ForEach-Object {
    $key = $_.FullName.Substring($root.Length+1).Replace('\','/')
    $actual[$key] = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
}
foreach ($tag in 'BEFORE','AFTER') {
    $new = Get-Content "$s/REGRESSION_$tag.json" -Raw | ConvertFrom-Json
    Assert-EqualValue $actual.Count @($new.files.psobject.Properties).Count $tag
    foreach ($p in $new.files.psobject.Properties) { Assert-EqualValue $actual[$p.Name] $p.Value $p.Name }
    $old = Get-Content "regression_baseline/$tag.json" -Raw | ConvertFrom-Json
    foreach ($p in $old.psobject.Properties) {
        $key = $p.Name
        if ($tag -eq 'BEFORE' -and ($key -like 'results/*' -or $key -eq 'keyphrase_extraction.ipynb')) { $key="regression_baseline/$key" }
        Assert-EqualValue $actual[$key] $p.Value $key
    }
    "PASS $tag and legacy hashes"
}
$local = ..\.venv\Scripts\python.exe -B -c "import importlib.metadata as m; print('\n'.join(sorted(d.name+'=='+d.version for d in m.distributions())))"
if (Compare-Object $new.packages $local) {throw 'FAIL package inventory'}
'PASS package inventory'
Get-CimInstance Win32_Processor | Format-List Name,NumberOfLogicalProcessors
Get-CimInstance Win32_OperatingSystem | Format-List TotalVisibleMemorySize,FreePhysicalMemory
Get-CimInstance Win32_VideoController | Format-List Name
Get-PSDrive C | Format-List Free
Get-Command java
..\.venv\Scripts\python.exe -B -VV
```

Run the next block in the same session. Read the README dependency sections and inspect the source lines against the feasibility report. Follow the printed paper links to the tables cited in the review. HTTP success alone cannot establish metric equivalence.

```powershell
$rows = Import-Csv "$s/SOTA_METHOD_COMPARISON.csv"
foreach ($row in ($rows | Sort-Object Method -Unique)) {
    $row.Paper
    if ($row.Paper -like 'https://doi.org/*') {
        (Invoke-RestMethod ("https://api.crossref.org/works/"+$row.Paper.Substring(16))).message | Select-Object title,author,published,'container-title'
    } else {
        $page = (Invoke-WebRequest -UseBasicParsing ($row.Paper.Replace('.pdf','/'))).Content
        $page -split "`n" | Select-String 'citation_title|citation_author|citation_publication_date|citation_conference_title'
    }
    if (!$row.Commit) {continue}
    $name = $row.Repository.Replace('https://github.com/','')
    $api = "https://api.github.com/repos/$name"
    $tree = Invoke-RestMethod "$api/git/trees/$($row.Commit)?recursive=1"
    Assert-EqualValue $tree.sha $row.Commit $name
    "PASS $name revision"
    (Invoke-RestMethod $api).license
    $raw = "https://raw.githubusercontent.com/$name/$($row.Commit)"
    foreach ($item in $tree.tree) {
        if ($item.path -match '^(README.md|main_t5.py|modeling_t5_MUDY.py|inference_t5.py|att_data_t5.py|main.py|inference.py|samrank.py|MDERank/mderank_main.py|01\. SHORT_DOCUMENTS.ipynb|att_seek_env.yml)$') {
            $item.path
            $body = (Invoke-WebRequest -UseBasicParsing "$raw/$($item.path)").Content
            if ($body -is [byte[]]) {$body=[Text.Encoding]::UTF8.GetString($body)}
            $body -split "`n" | Select-String 'torch|transformers|cuda|pretrained|corenlp|log1p|att_weight|range\(32\)|license'
        }
    }
}
foreach ($row in ($rows | Sort-Object Model -Unique)) {
    if (!$row.ProposedRevision) {continue}
    $url = "https://huggingface.co/api/models/$($row.Model)/revision/$($row.ProposedRevision)?blobs=true"
    $info = Invoke-RestMethod $url
    Assert-EqualValue $info.sha $row.ProposedRevision $row.Model
    $info.safetensors
    $info.siblings | Where-Object rfilename -like '*.safetensors' | Select-Object rfilename,size
    "PASS $($row.Model) revision"
}
$nb = Get-Content keyphrase_extraction.ipynb -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($i in 1,3,7,9,13,15) { "Cell $i"; $nb.cells[$i].source -join '' }
Get-Content results/tables/frozen.json
Get-Content supplement.py | Select-String 'valid|bonus|hits|threshold|\.6,\.7,\.8'
Get-Content "$s/SOTA_IMPLEMENTATION_PLAN.md" -Encoding UTF8
```

Compare the displayed normalization, AP denominator, missing slots, k values, semantic assignment, bootstrap indices, zero handling and adjusted family with the plan. Expected differences are the new comparison family, new system names and isolated outputs. No future implementation is being certified.
