import json,subprocess,pathlib,concurrent.futures
def fetch(name):
 root=pathlib.Path('cache')/name
 root.mkdir(exist_ok=True)
 def get(url,path):
  subprocess.run(['curl.exe','-fsSL','--retry','4',url,'-o',str(path)],check=True)
 meta=root/'revision.json'
 if not meta.exists():get('https://huggingface.co/api/models/sentence-transformers/'+name,meta)
 info=json.loads(meta.read_bytes())
 for item in info['siblings']:
  f=item['rfilename']
  if f in ['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','modules.json','1_Pooling/config.json','sentence_bert_config.json','config_sentence_transformers.json']:
   dest=root/f
   dest.parent.mkdir(exist_ok=True)
   if not dest.exists():
    print(name,f,flush=True)
    get('https://huggingface.co/sentence-transformers/'+name+'/resolve/'+info['sha']+'/'+f,dest.with_suffix('.part'))
    dest.with_suffix('.part').replace(dest)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
 list(pool.map(fetch,['all-MiniLM-L6-v2','all-mpnet-base-v2','paraphrase-MiniLM-L3-v2']))
