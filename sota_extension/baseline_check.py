"""Arithmetic only on archived predictions, references and cached vectors. No corpus loader or model."""
import json,hashlib,csv
from guard import P,check
check(2.5)
from metrics import exact,evaluate_vectors,paired,np
from phrases import norm
def read(file):
    with open('../'+file,encoding='utf8') as f: yield from csv.DictReader(f)

def same(saved,recomputed,eps=1e-12):
    for k,v in recomputed.items():
        assert abs(float(saved[k])-v)<=eps,(k,saved[k],v)
exact_rows=read('results/metrics/documents.csv')
sem_rows=read('results/metrics/semantic.csv')
supp=read('supplement/matches.csv')
n=m=0
primary={}
ids=[]
for line in P('../results/predictions/test.jsonl').read_text(encoding='utf8').splitlines():
    check(1.7)
    r=json.loads(line)
    ids.append(r['id'])
    refs=list({norm(p):p for p in reversed(r['references']) if norm(p)}.values())[::-1]
    pool=list(dict.fromkeys(refs+[p for pairs in r['predictions'].values() for p,_ in pairs[:10]]))
    key=hashlib.sha256(json.dumps(['separate-document','4ca70771034acceecb2e72475f72050fcdde4ddc',pool]).encode()).hexdigest()
    vectors=dict(zip(pool,np.load('../cache/paraphrase-MiniLM-L3-v2/'+key+'.npy'),strict=True))
    for label,pairs in r['predictions'].items():
        pred=[p for p,_ in pairs]
        for scope,gold in [('all',refs),('present',r['present'])]:
            if not gold: continue
            for k in (5,10,15):
                row=next(exact_rows)
                assert (row['id'],row['method'],row['scope'],int(row['k']))==(r['id'],label,scope,k)
                values=exact(pred,gold,k)
                same(row,values)
                if scope=='all' and k==10: primary.setdefault(label,[]).append(values['F1'])
                n+=1
        sem=evaluate_vectors(pred,refs,vectors)
        for t in ('0.6','0.7','0.8'):
            row=next(supp)
            assert (row['id'],row['method'],row['threshold'])==(r['id'],label,t)
            same(row,sem.pop(t))
        row=next(sem_rows)
        assert (row['id'],row['method'])==(r['id'],label)
        same(row,sem,2e-6)
        m+=1
assert all(next(it,None) is None for it in (exact_rows,sem_rows,supp))
print('PASS exact, semantic, thresholds',n,m,3*m,flush=True)
primary={k:np.asarray(v)[np.argsort(ids)] for k,v in primary.items()}
for r in read('results/tables/intervals.csv'):
    v=primary[r['method']]
    means=v[np.random.default_rng(42).integers(500,size=(5000,500))].mean(axis=1)
    same(r,dict(mean=v.mean(),low=np.quantile(means,.025),high=np.quantile(means,.975)))
rows=list(read('results/tables/paired.csv'))
res=paired({i:np.subtract(primary[r['first']],primary[r['second']]) for i,r in enumerate(rows)})
for i,r in enumerate(rows): same(r,res[i])
print('PASS paired',len(rows))
