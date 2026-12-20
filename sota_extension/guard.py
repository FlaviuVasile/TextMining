import os,psutil,json,sys,time,subprocess
from pathlib import Path as P
G=2**30
def available():
    return psutil.virtual_memory().available/G

def check(needed):
    free=available()
    if free<needed: raise MemoryError(f'{free:.3f} GiB available, need {needed}')
    return free

def run(name,cmd,minimum,limit):
    free=check(minimum)
    print(name,free,flush=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',HF_HOME=str(P('hf').resolve()),TOKENIZERS_PARALLELISM='false',PYTHONHASHSEED='0')
    # Avoid the Windows venv launcher stub. Monitor the interpreter itself.
    if cmd[0]==sys.executable:
        env['__PYVENV_LAUNCHER__']=sys.executable
        cmd[0]=sys._base_executable
    t=time.perf_counter()
    peak=private=0
    low=free
    with open(name+'.log','w',encoding='utf8') as log:
        proc=subprocess.Popen(cmd,stdout=log,env=env)
        worker=psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                low=min(low,available())
                try: mem=worker.memory_info()
                except psutil.NoSuchProcess: break
                peak=max(peak,mem.peak_wset/G)
                private=max(private,mem.private/G)
                if low<1.5 or max(peak,private)>limit:
                    raise MemoryError('budget exceeded')
                time.sleep(.04)
        finally:
            if proc.poll() is None: proc.kill()
            code=proc.wait()
            record=dict(start_GiB=free,min_GiB=low,peak_ws_GiB=peak,private_GiB=private,seconds=time.perf_counter()-t,exit=code)
            print(record,flush=True)
            P(name+'.json').write_text(json.dumps(record))
        if code: raise RuntimeError(name)

def docs():
    data=list(map(json.loads,P('../cache/dev.jsonl').read_text(encoding='utf8').splitlines()))
    assert len(data)==500
    return data[:10]+[max(data,key=lambda d:len(d['abstract'].split()))]

def body(d): return d['title']+'\n'+d['abstract']

if __name__=='__main__':
    stage,mode=sys.argv[1:]
    assert mode in ('one','pilot')
    if mode=='pilot':
        ok=json.loads(P('bert_one.json').read_text())
        assert ok['exit']==0 and ok['min_GiB']>=1.8
    if stage=='pos':
        paths=[]
        for i,d in enumerate(docs()[:1 if mode=='one' else 11]):
            f=P(f'dev{i}.txt')
            f.write_bytes(body(d).encode())
            paths.append(str(f))
        run('pos_'+mode,['java','-Xmx768m','-XX:ActiveProcessorCount=2','-cp','core.jar;core-models.jar','Tag.java',*paths],2.65,1.45)
    elif stage=='bert':
        run('bert_'+mode,[sys.executable,'-B','pilot.py',mode],3.35,2.1)
    else:
        run(stage+'_'+mode,[sys.executable,'-B',stage+'.py',mode],2.6,1.65)
