"""Independent development-only check. No imports from the implementation."""
import json,re,csv,hashlib,psutil
from pathlib import Path
def room(g):
    assert psutil.virtual_memory().available>g*2**30
room(3.35)
import torch,numpy as np,nltk
from transformers import AutoTokenizer,AutoModel
from nltk.stem import PorterStemmer
from scipy.optimize import linear_sum_assignment
stem=PorterStemmer().stem
def key(p):
    return ' '.join(map(stem,re.findall(r'\w+(?:\+\+|#)?',p.casefold())))
def load(f): return json.loads(Path(f).read_bytes())
data=[json.loads(line) for line in Path('../cache/dev.jsonl').read_text(encoding='utf8').splitlines()]
chosen=data[:10]+[max(data,key=lambda d:len(d['abstract'].split()))]
records=load('pilot_predictions.json')
assert len(records)==11
for pool in ['native','shared']:
    assert records[0][pool]['results']==load('one_predictions.json')[0][pool]['results']
tagged=Path('pos_pilot.log').read_text().split('END ')
stop=set(Path('stop.txt').read_text(encoding='utf8').split())
parser=nltk.RegexpParser('NP: {<NN.*|JJ>*<NN.*>}')
rows=list(csv.DictReader(open('PILOT_RESULTS.csv',encoding='utf8')))
torch.set_num_threads(2)
room(2.6)
model=AutoModel.from_pretrained('bert',local_files_only=True,attn_implementation='eager',add_pooling_layer=False).float().cpu().eval()
tokenizer=AutoTokenizer.from_pretrained('bert',local_files_only=True)
worst=0
for i,(d,r) in enumerate(zip(chosen,records)):
    room(2)
    raw=d['title']+'\n'+d['abstract']
    assert d['id']==r['id']
    chunks=set()
    part=tagged[i] if not i else tagged[i].split('\n',1)[1]
    for sent in part.strip().split('\n\n'):
        words=[]
        for line in sent.splitlines():
            a,b,t=line.split()
            word=raw[int(a):int(b)].lower()
            words.append((word,t if len(word)>=3 else 'LESS'))
        for npchunk in parser.parse(words).subtrees(lambda x:x.label()=='NP'):
            if npchunk.leaves()[0][0] not in stop:
                chunks.add(' '.join(w for w,t in npchunk.leaves()))
    assert chunks=={x[0] for x in r['native']['items']+r['native']['lost']}
    enc=tokenizer(raw,return_tensors='pt',return_offsets_mapping=True,truncation=True,max_length=512)
    assert enc.pop('offset_mapping')[0].tolist()==r['offsets']
    with torch.inference_mode(): mats=model(**enc,output_attentions=True).attentions
    for pool in ('native','shared'):
        saved=r[pool]
        mask=np.zeros(len(r['offsets']),float)
        for p,a,b,u,v in saved['items']:
            assert r['offsets'][u][0]==a and r['offsets'][v-1][1]==b
            assert ' '.join(raw[a:b].lower().split())==p.lower()
            mask[u:v]=1
        H=mask
        for label in ('single','dynamic'):
            result=np.zeros_like(mask)
            for layer in mats:
                A=layer[0].numpy().astype(float)
                S=np.einsum('hij,j->hi',A,H)*mask
                result+=np.einsum('hi,hij->j',S*S.mean(1)[:,None],A)
                del A
            H=result*mask
            observed=saved['results'][label]
            np.testing.assert_allclose(observed['tokens'],H,rtol=2e-5,atol=2e-5)
            worst=max(worst,float(np.max(abs(H-observed['tokens'])/np.maximum(abs(H),1e-8))))
            scores={}
            for p,a,b,u,v in saved['items']: scores.setdefault(p,[]).append(sum(H[u:v]))
            order=sorted(scores,key=lambda p:-(sum(scores[p]) if len(p.split())>1 else np.mean(scores[p])))
            distinct={}
            for p in order:
                if key(p): distinct.setdefault(key(p),p)
            assert list(distinct.values())==[x[0] for x in observed['ranking']]
    del mats
    for row in rows:
        if row['id']!=d['id']: continue
        gold=set(map(key,d['keyphrases']))-{''}
        if row['scope']=='present':
            gold={x for x in gold if ' '+x+' ' in ' '+key(raw)+' '}
        k=int(row['k'])
        ranked=list(map(key,json.loads(row['top15'])[:k]))
        hits=set(ranked)&gold
        assert abs(float(row['F1'])-2*len(hits)/(k+len(gold)))<1e-12
print('PASS independent FP64 reductions, POS chunks, spans, rankings and F1',len(rows),'max relative error',worst)
