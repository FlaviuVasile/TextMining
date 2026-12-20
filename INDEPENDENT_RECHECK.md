# Independent recheck

Paste this block into PowerShell from either the workspace or keyphrase_extraction_project. It reads local files only, disables Python bytecode writes and regenerates tables in memory. The graph solver independently checks both matching objectives using the stored vectors. Reference normalization, original Hungarian solver and the final reproducibility pass share project code. Hash comparisons cover the saved exact scores, tests, figures and model files. Inspect the printed source differences and the linked papers in the audit for interpretation.

```powershell
$project = if (Test-Path .\keyphrase_extraction.ipynb) { '.' } else { '.\keyphrase_extraction_project' }
Push-Location $project
try {
@'
from pathlib import Path as P
import json, hashlib, csv, networkx as nx, numpy as np, nbformat
import supplement as a
B=P('regression_baseline')
before=json.loads((B/'before.json').read_bytes())
after=json.loads((B/'after.json').read_bytes())
for name,h in before.items():
    f=P(name)
    if name.startswith('results/') or name.endswith('extraction.ipynb'):
        assert hashlib.sha256((B/f).read_bytes()).hexdigest()==h,name
    if name!='keyphrase_extraction.ipynb':
        assert after[name]==h,name
for name,h in after.items():
    with open(name,'rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==h,name
old=json.loads((B/'keyphrase_extraction.ipynb').read_bytes())
new=json.loads(P('keyphrase_extraction.ipynb').read_bytes())
nbformat.validate(nbformat.from_dict(new))
for i,(x,y) in enumerate(zip(old['cells'],new['cells'],strict=True)):
    if y['cell_type']=='code':
        compile(''.join(y['source']),str(i),'exec')
        assert not any(o['output_type']=='error' for o in y['outputs'])
    if i in (3,12,13,19):
        x['source']=y['source']
assert old==new
print('PASS hashes, notebook structure and saved outputs')
a.tests()
for split,count in [('train',19),('dev',4),('test',9)]:
    changes=0
    for d in a.records('cache/'+split+'.jsonl'):
        first=[]
        for p in d['keyphrases']:
            if a.norm(p) and a.norm(p) not in map(a.norm,first):
                first.append(p)
        legacy=a.baseline_order(d['keyphrases'])
        assert first==a.unique(d['keyphrases']) and set(first)==set(legacy)
        changes+=first!=legacy
    assert changes==count
print('PASS reference ordering')
def read(name):
    with open(name,encoding='utf8') as f:
        return list(csv.DictReader(f))
rows=read('supplement/matches.csv')
assert len(rows)==13500
it=iter(rows)
sem=iter(read('results/metrics/semantic.csv'))
macro={}
for r in a.records('results/predictions/test.jsonl'):
    refs=a.baseline_order(r['references'])
    ranks={m:[p for p,v in pairs[:10]] for m,pairs in r['predictions'].items()}
    pool=list(dict.fromkeys(refs+sum(ranks.values(),[])))
    folder=P('cache/paraphrase-MiniLM-L3-v2')
    rev=json.loads((folder/'revision.json').read_bytes())['sha']
    k=hashlib.sha256(json.dumps(['separate-document',rev,pool]).encode()).hexdigest()
    mat=np.load(folder/(k+'.npy'))
    for m,rank in ranks.items():
        e=mat[[pool.index(p) for p in rank]]
        g=len(refs)
        sim=e@mat[:g].T
        base=next(sem)
        assert base['id']==r['id'] and base['method']==m
        i,j=a.linear_sum_assignment(-sim)
        np.testing.assert_allclose([sim[i,j].sum()/10,(e@e.T)[np.triu_indices(len(e),1)].mean()],
            [float(base[x]) for x in ('similarity','redundancy')],atol=2e-6,rtol=0)
        for t in (.6,.7,.8):
            row=next(it)
            assert (row['id'],row['method'],float(row['threshold']),int(row['references']))==(r['id'],m,t,g)
            graph=nx.Graph()
            for u,v in zip(*np.where(sim>=t)):
                graph.add_edge(int(u),10+int(v),weight=float(sim[u,v]))
            edges=nx.max_weight_matching(graph,maxcardinality=True)
            n=len(edges)
            vals=[n/10,n/g,2*n/(10+g)]
            assert n==int(row['hits'])
            assert abs(sum(graph[u][v]['weight'] for u,v in edges)-float(row['cosine_sum']))<2e-6
            assert max(abs(float(row[k])-v) for k,v in zip(['P','R','F1'],vals))<1e-12
            macro.setdefault((m,t),[]).append(vals)
for row in read('supplement/macro.csv'):
    values=macro.pop((row['method'],float(row['threshold'])))
    assert len(values)==500
    np.testing.assert_allclose(np.mean(values,axis=0),[float(row[k]) for k in ('P','R','F1')],atol=1e-12,rtol=0)
assert not macro
print('PASS 4500 original semantic rows and 13500 graph checks')
for name,df in a.build().items():
    assert df.to_csv(index=False,lineterminator='\n')==P('supplement/'+name+'.csv').read_text(encoding='utf8')
print('PASS in-memory replay')
import difflib
original=json.loads((B/'keyphrase_extraction.ipynb').read_bytes())
for i in [3,12,13,19]:
    print('Cell',i)
    print(''.join(difflib.unified_diff(original['cells'][i]['source'],new['cells'][i]['source'],n=0)).encode('ascii','backslashreplace').decode())
'@ | ..\.venv\Scripts\python.exe -B -u -
if ($LASTEXITCODE -ne 0) { throw 'FAIL recheck' }
Write-Output 'PASS recheck'
} catch { Write-Error "FAIL $_" } finally { Pop-Location }
```

Expect Metric tests passed, PASS for hashes and notebook, synthetic tests, reference ordering, 4500 original semantic rows and 13500 graph checks, coverage [4902 3452 687 52461 24879], PASS in-memory replay, four cell diffs and PASS recheck. Counts and hashes are exact. Absolute tolerances are 2e-6 for cosine sums, similarity and redundancy and 1e-12 for P, R and F1. Replay normalizes line endings. A failed assertion prints its location and stops the check.
