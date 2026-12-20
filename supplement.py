"""Run from the notebook directory in the project environment."""
import hashlib
import json
from pathlib import Path as P
import pandas as pd
cells = json.loads(P('keyphrase_extraction.ipynb').read_bytes())['cells']
s = [''.join(c['source']) for c in cells]
import re,numpy as np
from functools import lru_cache
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from scipy.optimize import linear_sum_assignment
exec(s[3])

def score(sim, threshold):
    # Rows represent distinct normalized predictions in rank order.
    valid = sim >= threshold
    bonus = min(sim.shape) + 1
    i,j = linear_sum_assignment(np.where(valid, bonus + sim.astype(float), 0), maximize=True)
    hits = int(valid[i,j].sum())
    g = sim.shape[1]
    return hits, hits/10, hits/max(g,1), 2*hits/(10+g), float(sim[i,j][valid[i,j]].sum(dtype=float))

def top(pairs):
    return [p for p,_ in clean(pairs)[:10]]

def tests():
    assert unique(['A','B','A']) == ['A','B']
    assert unique(['Networks','data','network']) == ['Networks','data']
    assert score(np.eye(10),.7) == (10,1,1,1,10)
    assert score(np.zeros((2,3)),.7)[0] == 0
    assert top([('networks',1),('network',.9)]) == ['networks']
    assert score(np.array([[.7],[.9]]),.7) == (1,.1,1,2/11,.9)
    assert score(np.ones((1,3)),.7)[2] == 1/3
    for shape in [(0,0),(2,0),(0,3)]:
        assert not any(score(np.empty(shape),.7))
    a = np.array([[1,.7],[.7,.6]])
    assert sum(v>=.7 for _,_,v in assignment(a)) == 1 and score(a,.7)[0]==2
    print('PASS synthetic tests')

def records(file):
    return map(json.loads,P(file).read_text(encoding='utf8').splitlines())

def build():
    vocab = {p for d in records('cache/train.jsonl') for p in candidates((d['title']+'\n'+d['abstract']),lower=True)}
    coverage = np.zeros(5,int)
    rows, cases = [], []
    for d,r in zip(records('cache/test.jsonl'),records('results/predictions/test.jsonl'),strict=True):
        assert d['id']==r['id'] and d['keyphrases']==r['references']
        gold = unique(r['references'])
        keys = set(map(norm,gold))
        local = set(candidates((d['title']+'\n'+d['abstract']),lower=True))
        possible = set(map(norm,local))
        coverage += [len(keys),len(keys & possible),len(keys & set(map(norm,local & vocab))),len(local),len(local & vocab)]
        ranks = {m:top(v) for m,v in r['predictions'].items()}
        assert all(ranks[m]==[p for p,_ in v[:10]] for m,v in r['predictions'].items())
        pool = list(dict.fromkeys(baseline_order(r['references'])+sum(ranks.values(),[])))
        key = hashlib.sha256(json.dumps(['separate-document','4ca70771034acceecb2e72475f72050fcdde4ddc',pool]).encode()).hexdigest()
        lookup = dict(zip(pool,np.load(P('cache/paraphrase-MiniLM-L3-v2')/(key+'.npy')),strict=True))
        for m,pred in ranks.items():
            emb = np.stack([lookup[p] for p in pred])
            sim = emb @ np.stack([lookup[p] for p in gold]).T
            for t in (.6,.7,.8):
                rows.append([d['id'],m,t,len(gold),*score(sim,t)])
            if m!='KeyBERT':
                continue
            wrong = [p for p in pred if norm(p) not in keys]
            missed = [g for g in gold if norm(g) not in set(map(norm,pred))]
            pairs = [(p,g) for p in wrong for g in missed]
            partials = [(p,g) for p,g in pairs if set(norm(p).split()) & set(norm(g).split())]
            near = max(((float(lookup[p]@lookup[g]),p,g) for p,g in pairs if (p,g) not in partials),default=(-1,'',''))
            red = max((float(lookup[p]@lookup[q]),p,q) for i,p in enumerate(pred) for q in pred[:i])
            failures = [g for g in present(dict(d,text=d['title']+'\n'+d['abstract'])) if norm(g) not in possible]
            f = exact(pred,gold,10)['F1']
            y = exact(ranks['YAKE'],gold,10)['F1']
            cases.append(dict(id=d['id'],words=len(d['abstract'].split()),F1=f,YAKE=y,gap=f-y,
                absent=len(keys-set(map(norm,present(dict(d,text=d['title']+'\n'+d['abstract']))))),redundancy=red[0],related=near[0],
                partial=len(partials),blocked=len(unique(failures)),example=failures[:1],
                overlap=partials[:1],neighbor=near[1:],repeat=red[1:],hits=[p for p in pred if p not in wrong],
                predictions=pred,yake_predictions=ranks['YAKE'],references=gold))
    df = pd.DataFrame(rows,columns='id method threshold references hits P R F1 cosine_sum'.split())
    summary = df.groupby(['method','threshold'])[['P','R','F1']].mean().reset_index()
    examples = []
    for field in 'words F1 gap absent redundancy related partial blocked'.split():
        for fn in ([min,max] if field in ('words','F1','gap') else [max]):
            examples.append(dict(rule=fn.__name__+' '+field,**fn(cases,key=lambda x:x[field])))
    print('Coverage',coverage)
    return dict(matches=df,macro=summary,cases=pd.DataFrame(examples))

if __name__=='__main__':
    tests()
    P('supplement').mkdir(exist_ok=True)
    for name,frame in build().items():
        frame.to_csv(P('supplement')/(name+'.csv'),index=False)
