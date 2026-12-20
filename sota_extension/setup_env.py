"""Run with the verified parent interpreter. Copy selected installed distributions into a private venv."""
import venv, shutil, importlib.metadata as md, sys, psutil
from pathlib import Path
assert psutil.virtual_memory().available>2*2**30
venv.create('env',with_pip=False)
dest=Path('env/Lib/site-packages')
pins=[]
for name in 'cloudpickle psutil torch numpy transformers safetensors huggingface_hub tokenizers regex filelock typing_extensions sympy mpmath networkx jinja2 MarkupSafe fsspec packaging pyyaml requests certifi charset-normalizer urllib3 idna tqdm colorama nltk click joblib scipy scikit-learn threadpoolctl'.split():
    if psutil.virtual_memory().available<1.6*2**30: raise MemoryError
    d=md.distribution(name)
    pins.append(d.name+'=='+d.version)
    for f in d.files:
        if '..' in f.parts or f.is_absolute() or f.suffix=='.pyc': continue
        src=d.locate_file(f)
        if src.is_file():
            (dest/f).parent.mkdir(parents=True,exist_ok=True)
            if not (dest/f).exists(): shutil.copyfile(src,dest/f)
Path('requirements-pilot.txt').write_text('\n'.join(pins)+'\n')
