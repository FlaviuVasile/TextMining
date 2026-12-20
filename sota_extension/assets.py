import hashlib,requests,psutil,json,zipfile
from pathlib import Path as P
rev='86b5e0934494bd15c9632b12f734a8a67f723594'
def fetch(url,file):
    path=P(file)
    if path.exists(): return path
    if psutil.virtual_memory().available<2*2**30: raise MemoryError
    print(file,flush=True)
    with requests.get(url,stream=True,timeout=(15,90)) as r:
        r.raise_for_status()
        tmp=P(file+'.part')
        with tmp.open('wb') as out:
            for chunk in r.iter_content(1024**2):
                if psutil.virtual_memory().available<1.6*2**30: raise MemoryError
                out.write(chunk)
        tmp.replace(path)
    return path
P('bert').mkdir(exist_ok=True)
for f in ['config.json','vocab.txt','tokenizer_config.json','tokenizer.json','model.safetensors']:
    p=fetch('https://huggingface.co/google-bert/bert-base-uncased/resolve/'+rev+'/'+f,'bert/'+f)
    if f.endswith('safetensors'):
        with p.open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()=='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3'
fetch('https://raw.githubusercontent.com/EruM16/Attention-Seeker/e12063652d7ce8af7fddd2dae8e72f8aa2468aa8/UGIR_stopwords.txt','stop.txt')
url='https://repo.maven.apache.org/maven2/edu/stanford/nlp/stanford-corenlp/4.5.7/stanford-corenlp-4.5.7'
for ext in ['.jar','-models.jar']:
    path=fetch(url+ext,'core'+ext)
    with path.open('rb') as stream: assert hashlib.file_digest(stream,'sha1').hexdigest()==requests.get(url+ext+'.sha1',timeout=30).text.strip()
