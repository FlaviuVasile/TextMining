"""Short documents, Attention-Seeker equations 2–5."""
import torch
from phrases import rank

def compute(maps,items,loop=False):
    # First and last indices are CLS and SEP. No padding in a batch of one.
    mask=torch.zeros(maps[0].shape[-1])
    for _,_,_,i,j in items: mask[i:j]=1
    assert not mask[0] and not mask[-1]
    hypothesis=mask
    uniform=torch.zeros_like(mask)
    passes={}
    for step in (1,2):
        result=torch.zeros_like(mask)
        for layer in maps:
            heads=layer[0] # heads x query x key
            if loop:
                for a in heads:
                    s=(a@hypothesis)*mask
                    result.add_((s@a)*s.mean())
                    if step==1: uniform.add_(a[1:-1].sum(0))
            else:
                s=torch.matmul(heads,hypothesis)*mask
                weighted=torch.bmm(s[:,None,:],heads).squeeze(1)
                result.add_((weighted*s.mean(1,keepdim=True)).sum(0))
                if step==1: uniform.add_(heads[:,1:-1].sum((0,1)))
        hypothesis=result*mask
        passes['single' if step==1 else 'dynamic']=hypothesis
    uniform[[0,-1]]=0
    passes['uniform']=uniform/sum(a.shape[1] for a in maps)
    return passes

def aggregate(items,t):
    scores=[float(t[i:j].sum()) for _,_,_,i,j in items]
    return dict(tokens=t.tolist(),occurrences=scores,ranking=rank(items,scores))

def compare(items,actual,reference):
    errors={}
    for label,v in actual.items():
        w=reference[label]
        torch.testing.assert_close(v,w,atol=2e-5,rtol=2e-5)
        first,second=[aggregate(items,t)['ranking'] for t in (v,w)]
        assert [p for p,s in first]==[p for p,s in second],label
        errors[label]=dict(max_abs=float((v-w).abs().max()),max_relative=float(((v-w).abs()/w.abs().clamp_min(1e-8)).max()))
    return errors
