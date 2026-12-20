"""Separate development-only semantic judge."""
import csv,json,sys,time
from guard import P,check,docs,body
check(2.55)
import torch
from transformers import AutoModel,AutoTokenizer
from phrases import norm,unique
from metrics import exact,oracle,evaluate_vectors
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
mode=sys.argv[1]
folder='../cache/paraphrase-MiniLM-L3-v2'
check(2)
tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
judge=AutoModel.from_pretrained(folder,local_files_only=True).cpu().float().eval()

@torch.inference_mode()
def embed(s):
    check(1.7)
    x=tok(s.strip(),max_length=128,truncation=True,return_tensors='pt')
    v=judge(**x).last_hidden_state.mean(1)
    return torch.nn.functional.normalize(v,dim=1)[0].numpy()

rows=[]
for d,r in zip(docs(),json.loads(P(mode+'_predictions.json').read_bytes())):
    assert r['id']==d['id']
    check(1.85)
    gold=unique(d['keyphrases'])
    present=[p for p in gold if ' '+norm(p)+' ' in ' '+norm(body(d))+' ']
    vectors={p:embed(p) for p in gold}
    for pool in ['native','shared']:
        candidates=[x[0] for x in r[pool]['items']]
        for method,s in r[pool]['results'].items():
            pred=[p for p,_ in s['ranking'][:15]]
            for p in pred[:10]:
                if p not in vectors: vectors[p]=embed(p)
            sem=evaluate_vectors(pred,gold,vectors)
            flat={k:v for k,v in sem.items() if not isinstance(v,dict)}
            for t in ('0.6','0.7','0.8'):
                flat.update({k+t:v for k,v in sem[t].items()})
            for scope,refs in [('all',gold),('present',present)]:
                if not refs: continue
                for k in (5,10,15):
                    coverage,ceiling=oracle(candidates,refs,k)
                    rows.append(dict(id=r['id'],pool=pool,method=method,scope=scope,k=k,coverage=coverage,
                        oracle=ceiling,**exact(pred,refs,k),**(flat if scope=='all' and k==10 else {})))
with P(mode+'_scores.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[1]))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows))
