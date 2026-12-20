import time
clock=time.perf_counter
start=clock()
import json,sys,gc,hashlib
from guard import check,docs,body,P
check(3.2)
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)
from transformers import BertModel,BertTokenizerFast
from phrases import native,shared,align,suppress_nested
from attention import compute,aggregate,compare
mode=sys.argv[1]
tags=P('pos_'+mode+'.log').read_text().split('END ')
t=clock()
check(2.6)
with P('bert/model.safetensors').open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3'
tokenizer=BertTokenizerFast.from_pretrained('bert',local_files_only=True)
model=BertModel.from_pretrained('bert',add_pooling_layer=False,attn_implementation='eager',local_files_only=True).float().cpu().eval()
assert all(x.dtype==torch.float32 and x.device.type=='cpu' for x in model.parameters())
print('load including verification',clock()-t,'startup',t-start,flush=True)

@torch.inference_mode()
def process(d,tagged):
    free=check(2.05)
    t0=clock()
    text=body(d)
    pools={'native':native(text,tagged),'shared':shared(text)}
    t1=clock()
    length=len(tokenizer(text,truncation=False,verbose=False)['input_ids'])
    enc=tokenizer(text,return_offsets_mapping=True,return_tensors='pt',truncation=True,max_length=512)
    offsets=enc.pop('offset_mapping')[0].tolist()
    t2=clock()
    check(2.05)
    maps=model(**enc,output_attentions=True).attentions
    t3=clock()
    assert all(a.isfinite().all() and a.shape[0]==1 and a.shape[2:]==(len(offsets),len(offsets)) for a in maps)
    record=dict(id=d['id'],start_free=free,shape=[len(maps),*maps[0].shape],offsets=offsets,
                truncated=length-len(offsets),candidate_seconds=t1-t0,tokenization=t2-t1,inference=t3-t2)
    for name,pool in pools.items():
        check(1.75)
        t=clock()
        items,lost=align(pool,offsets)
        if name=='native': items=suppress_nested(items,lost)
        out=compute(maps,items)
        results={k:aggregate(items,v) for k,v in out.items()}
        elapsed=clock()-t
        check(1.75)
        ref=compute(maps,items,loop=True)
        errors=compare(items,out,ref)
        check(1.75)
        record[name]=dict(items=items,lost=lost,results=results,errors=errors,rank_seconds=elapsed)
    del maps
    gc.collect()
    record['verified_seconds']=clock()-t0
    print(d['id'],record['shape'],record['verified_seconds'],flush=True)
    return record

records=[]
for i,d in enumerate(docs()[:1 if mode=='one' else 11]):
    tagged=tags[i] if not i else tags[i].split('\n',1)[1]
    record=process(d,tagged)
    record['pos_seconds']=float(tags[i+1].splitlines()[0])
    records.append(record)
if mode=='pilot':
    first=json.loads(P('one_predictions.json').read_bytes())[0]
    for name in ('native','shared'):
        assert first[name]['results']==json.loads(json.dumps(records[0][name]['results']))
P(mode+'_predictions.json').write_text(json.dumps(records,allow_nan=False))
