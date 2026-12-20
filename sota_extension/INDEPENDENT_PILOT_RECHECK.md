# Independent pilot recheck

PowerShell from the workspace, project or extension directory. The first block reads only manifests, installed metadata and pilot artifacts. It computes the dataset and full original tree hashes from disk. It excludes only the extension from the original tree.

```powershell
$ErrorActionPreference='Stop'
if (Test-Path keyphrase_extraction_project) {Set-Location keyphrase_extraction_project}
if (Test-Path sota_extension) {Set-Location sota_extension}
$py = '.\env\Scripts\python.exe'
@'
import hashlib,json, pathlib, csv, statistics,psutil
P=pathlib.Path
def read(name):return json.loads(P(name).read_bytes())
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
original=read('REGRESSION_BEFORE.json')['files']
assert original==read('PILOT_BEFORE.json')['files']==read('PILOT_AFTER.json')['files']
assert len(original)==4165
files={p.relative_to('..').as_posix():p for d in P('..').iterdir() if d.name!='sota_extension' for p in ([d] if d.is_file() else d.rglob('*')) if p.is_file()}
assert files.keys()==original.keys()
for f,h in original.items(): assert sha(files[f])==h,f
for split in ['train','dev','test']:print(split,sha(files['cache/'+split+'.jsonl']))
print('PASS protected files',len(files))
for f,h in read('PILOT_ARTIFACTS.json').items():assert sha(P(f))==h,f
print('PASS implementation and asset hashes')
rows=list(csv.DictReader(open('PILOT_RESULTS.csv',encoding='utf8')))
assert len(rows)==396
for pool in ['native','shared']:
    for method in ['dynamic','single','uniform']:
        part=[x for x in rows if x['pool']==pool and x['method']==method and x['scope']=='all' and x['k']=='10']
        assert len(part)==11
        print(pool,method,statistics.mean(float(x['F1']) for x in part))
for mode in ['one','pilot']:
    runs=[read(s+'_'+mode+'.json') for s in ['pos','bert','score']]
    assert all(r['exit']==0 and r['min_GiB']>=1.5 for r in runs)
    print(mode,sum(r['seconds'] for r in runs),max(r['peak_ws_GiB'] for r in runs))
print('PASS rows, resource logs. Free GiB',psutil.virtual_memory().available/2**30)
'@ | & $py -B -
if ($LASTEXITCODE) {throw 'FAIL independent artifact checks'}
```

Expect 4,165 originals, 396 rows, native two-pass F1@10 ≈0.35964 and shared ≈0.15172. Check dataset digests against HARDWARE_REPORT.md. PILOT_ARTIFACTS covers code, resources and deterministic results, excluding variable timing logs and the environment. The independent program below is supplied in full as [independent.py](independent.py). It imports no project modules. It uses only dev, the pinned local BERT, saved POS and result files. It rebuilds chunks via NLTK rather than the project's tag-string regular expression, checks span boundaries, uses NumPy FP64 contractions for both passes and recomputes exact F1. The guard supervises process memory only. Rechecking needs at least 3.35 GiB available. Recheck logs are separate.

```powershell
& $py -B -c "import guard,sys;guard.run('review',[sys.executable,'-B','independent.py'],3.35,2.1)"
if ($LASTEXITCODE) {throw 'FAIL independent replay'}
Get-Content review.log
```

Expect PASS with exact ranked phrase equality, FP64 token tolerance atol=rtol=2e-5 and exact F1 absolute tolerance 1e-12. For the archived evaluation arithmetic the baseline gate uses 1e-12 for exact, thresholded and paired numbers and 2e-6 for continuous alignment and redundancy. No model is loaded by that gate.

## Recreate development outputs

The following commands intentionally refresh pilot outputs and timing logs inside the extension. Run independent artifact verification first. The pinned development inputs and numerical results should agree, while elapsed times and process peaks vary. Run setup_env.py and assets.py only on a fresh extension missing the environment and local downloads, using the original verified parent interpreter. Java 21 is required for the inspected setup.

```powershell
if (!(Test-Path $py)) {
    & ..\..\.venv\Scripts\python.exe -B setup_env.py
    if ($LASTEXITCODE) {throw 'FAIL setup'}
}
if (!(Test-Path core-models.jar) -or !(Test-Path bert/model.safetensors)) {
    & $py -B assets.py
    if ($LASTEXITCODE) {throw 'FAIL assets'}
}
foreach ($mode in 'one','pilot') {
    foreach ($stage in 'pos','bert','score') {
        & $py -B guard.py $stage $mode
        if ($LASTEXITCODE) {throw "FAIL $stage $mode"}
    }
}
& $py -B summarize.py
if ($LASTEXITCODE) {throw 'FAIL summary'}
foreach ($stage in 'test_pilot','baseline_check') {
    & $py -B guard.py $stage pilot
    if ($LASTEXITCODE) {throw "FAIL $stage"}
}
Get-Content baseline_check_pilot.log
```

Expect six unit tests, 26,919 exact, 4,500 continuous and redundancy, 13,500 thresholded rows and six paired tests. The saved prediction JSON contains volatile timings. Compare rankings and scores, not JSON byte equality across reruns. This procedure never calls a modern test runner.
