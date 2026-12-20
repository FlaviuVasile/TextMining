from pathlib import Path
import json, os, sys, time, hashlib
import nbformat
from nbclient import NotebookClient
os.environ['PATH'] = str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
os.environ['JUPYTER_RUNTIME_DIR'] = str(Path('cache').resolve())
path = Path('keyphrase_extraction.ipynb')
nb = nbformat.read(path,as_version=4)
nbformat.validate(nb)
def evidence():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('results').rglob('*')
            if p.suffix in ('.csv','.json','.jsonl') and p.stem not in ['efficiency','semantic']}
before=evidence()
start=time.perf_counter()
def report(cell,cell_index,**kwargs):
    print(cell_index+1,round(time.perf_counter()-start,1),flush=True)
client=NotebookClient(nb,timeout=None,kernel_name='python3',on_cell_start=report)
try:
    client.execute()
finally:
    nbformat.write(nb,'cache/replay.ipynb')
nbformat.validate(nb)
after=evidence()
print('Changed:',[p for p in before if before[p]!=after.get(p)],flush=True)
print('Verified',len(after),'artifacts',time.perf_counter()-start,flush=True)
nbformat.write(nb,path)
