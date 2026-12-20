import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon,rankdata
from phrases import norm,unique

def exact(pred,gold,k):
    targets={norm(x) for x in unique(gold)}
    hits=[i for i,p in enumerate(unique(pred)[:k],1) if norm(p) in targets]
    g=len(targets)
    h=len(hits)
    dcg=lambda pos:sum(1/np.log2(1+i) for i in pos)
    return dict(P=h/k,R=h/max(1,g),F1=2*h/(k+g),
                AP=sum(i/r for i,r in enumerate(hits,1))/max(1,g),
                RR=1/hits[0] if h else 0,nDCG=dcg(hits)/(dcg(range(1,min(g,k)+1)) or 1))

def oracle(pool,gold,k):
    keys=set(map(norm,unique(gold)))
    n=len(keys.intersection(map(norm,pool)))
    return n/max(1,len(keys)),2*min(n,k)/(len(keys)+k)

def semantic(sim):
    i,j=linear_sum_assignment(-sim)
    out={'similarity':float(sim[i,j].astype(float).sum()/10)}
    for t in (.6,.7,.8):
        valid=sim>=t
        profit=np.where(valid,sim.astype(float)+min(sim.shape)+1,0)
        i,j=linear_sum_assignment(-profit)
        hits=int(valid[i,j].sum())
        g=sim.shape[1]
        out[str(t)]=dict(hits=hits,P=hits/10,R=hits/max(g,1),F1=2*hits/(10+g))
    return out

def evaluate_vectors(pred,gold,vectors):
    p=unique(pred)[:10]
    refs=unique(gold)
    dim=len(next(iter(vectors.values()))) if vectors else 384
    def stack(items): return np.asarray([vectors[w] for w in items],dtype=np.float32).reshape(-1,dim)
    e=stack(p)
    out=semantic(e@stack(refs).T)
    out['redundancy']=float((e@e.T)[np.triu_indices(len(p),1)].mean()) if len(p)>1 else 0.
    return out

def paired(differences):
    # Dict of aligned document differences, modern minus baseline
    n=len(next(iter(differences.values())))
    indices=np.random.default_rng(42).integers(n,size=(5000,n))
    out={}
    for name,x in differences.items():
        a=np.asarray(x,float).round(12)
        assert len(a)==n
        nz=a[a!=0]
        ranks=rankdata(abs(nz))
        lo,hi=np.percentile(a[indices].mean(axis=1),[2.5,97.5])
        out[name]=dict(delta=a.mean(),low=lo,high=hi,nonzero=len(nz),
            p=wilcoxon(nz,method='approx').pvalue if len(nz) else 1.,
            rank_biserial=float(np.sign(nz)@ranks/ranks.sum()) if len(nz) else 0.)
    floor=0
    for i,r in enumerate(sorted(out.values(),key=lambda x:x['p'])):
        floor=max(floor,min(1,r['p']*(len(out)-i)))
        r['Holm']=floor
    return out
