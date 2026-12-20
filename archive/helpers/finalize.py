from pathlib import Path
import nbformat, shutil,json
import pandas as pd
import numpy as np
nb=nbformat.read('cache/replay.ipynb',4)
graph=nbformat.read('cache/graph_check.ipynb',4).cells[-1]
assert len(nb.cells)==22
assert all(c.execution_count and not any(o.output_type=='error' for o in c.outputs) for c in nb.cells if c.cell_type=='code')
nb.cells[11].source=graph.source
nb.cells[11].outputs=graph.outputs
for o in nb.cells[11].outputs:
    if 'execution_count' in o:
        o.execution_count=nb.cells[11].execution_count
shutil.copyfile('cache/graph_review.png','results/figures/graph.png')
findings=Path('cache/findings.md').read_text(encoding='utf8')
nb.cells[18].source+='\n\n'+findings
nb.cells[10].source+='\n\nBigrams make up 8,934 of the 19,305 annotations. The concentration in two- and three-word phrases makes boundary errors particularly consequential. The graph shows only the highest-ranked nodes. Circle area follows centrality, and thicker edges indicate repeated co-occurrence.'
nbformat.validate(nb)
print('Embedded plots',sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[])))
for c in nb.cells:
    if c.cell_type=='code':
        compile(c.source,c.id,'exec')
        print(c.id,c.execution_count,[o.text[:80] for o in c.outputs if o.get('name')=='stderr'][:2])
nbformat.write(nb,'keyphrase_extraction.ipynb')
a=pd.read_csv('cache/first_semantic.csv')
b=pd.read_csv('results/metrics/semantic.csv')
print('same semantic',a.iloc[:,:4].equals(b.iloc[:,:4]))
raw=[json.loads(line) for line in open('results/predictions/test.jsonl')]
assert len(raw)==500
for row in raw:
    for m,pairs in row['predictions'].items():
        assert len(pairs)<=15 and all(np.isfinite(s) and (m in ['TF-IDF','Keep stopwords','TextRank','YAKE'] or abs(s)<1.001) for p,s in pairs)
print('complete rankings',sum(len(row['predictions']) for row in raw))
with open('AUDIT.md','a',encoding='utf8') as file:
    print('\n'+findings,file=file)
    print('\n### First measured test pass\n\n'+pd.read_csv('cache/first.csv').to_markdown(index=False,floatfmt='.5g'),file=file)
