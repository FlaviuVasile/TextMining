from pathlib import Path
import pandas as pd, json
from tabulate import tabulate
root=Path('results')
def read(name,folder='tables'):
    return pd.read_csv(root/folder/(name+'.csv'))
def table(frame):
    return frame.to_markdown(index=False,floatfmt='.5g')
base=Path('cache/audit_base.md').read_text(encoding='utf8')
parts=[base,'## Results and figure guide']
def section(title,body):
    parts.extend(['### '+title,body])
docs=read('documents')
summary=read('summary')
section('Corpus · figures/corpus.png',table(read('quality'))+'\n\n'+table(summary))
parts.append(f"Across 2,000 documents the median length was {docs.tokens.median():g} tokens, with an interquartile range of {docs.tokens.quantile(.25):g} to {docs.tokens.quantile(.75):g}. The median annotation count was {docs.refs.median():g}. Document length and annotation count had Pearson r = {docs.refs.corr(docs.tokens):.3f}. {100*(1-summary.present.sum()/summary.total.sum()):.2f}% of annotations were absent under the scoring rule. The normalized duplicate column counts extra references within documents.")
section('Selection · figures/validation.png',table(read('validation')))
parts.append('Frozen settings (a, b) in the order defined above\n\n'+(root/'tables/frozen.json').read_text().replace('\n',' '))
section('Worked example · figures/graph.png',table(read('weights')))
exact=read('exact','metrics')
section('Retrieval · figures/retrieval.png',table(exact))
core=['TF-IDF','YAKE','TextRank','KeyBERT']
ten=exact.query("scope=='all' and k==10").set_index('method')
time=read('efficiency','metrics').set_index('method')
section('Cost and ablations · figures/tradeoffs.png',table(ten[['F1']].join(time).reset_index()))
parts.append('Seconds is mean extraction time per document, total is seconds for 500 documents and wall_total is actual extraction time in the final run including cache reads. Encoding cost comes from the original measurement for each vector array, excluding file I/O. Model initialization, fitting and evaluation are excluded from extraction time. These estimates are sensitive to background load. Repeated settings share results.')
for x,y in [('MPNet','KeyBERT'),('MMR30','Cosine'),('Unigrams','KeyBERT'),('Keep stopwords','TF-IDF')]:
    parts.append(f"{x} minus {y} changed F1@10 by {ten.F1[x]-ten.F1[y]:+.4f}, redundancy by {time.redundancy[x]-time.redundancy[y]:+.4f} and estimated mean extraction time by {time.seconds[x]-time.seconds[y]:+.4f} seconds.")
section('Paired inference and groups · figures/comparisons.png','\n\n'.join(table(read(f)) for f in ('intervals','paired','groups')))
for feature,g in read('groups').groupby('feature'):
    delta=g[core].iloc[1]-g[core].iloc[0]
    parts.append(f"For {feature}, upper minus lower group F1@10 ranged from {delta.min():+.4f} to {delta.max():+.4f} across systems.")
section('Qualitative evidence','The first two records follow. Review pairs are (cosine, prediction, reference). See predictions/examples.json for full lists including every missed target.')
for d in json.loads((root/'predictions/examples.json').read_text(encoding='utf8')):
    parts.append('**'+str(d['id'])+'** '+d['text']+'\n\nReferences · '+', '.join(d['references'])+'\n\nAbsent · '+(', '.join(d['absent']) or 'none'))
    for m,v in d['methods'].items():
        parts.append(f"**{m}** · "+', '.join(v['ranked'])+'\n\nHits · '+(', '.join(v['correct']) or 'none')+'\n\nReview · '+str([(round(a,3),b,c) for a,b,c in v['review']]))
section('Runtime environment','Python 3.11.9 on Windows, CPU only. NumPy and pandas handle arrays and tables, SciPy handles inference and matching, NetworkX ranks nodes, scikit-learn fits features, NLTK stems, YAKE extracts, Torch and Transformers run sentence encoders, Matplotlib draws figures, Jupyter executes cells and tabulate formats audit tables.\n\n'+'\n'.join('- '+x for x in Path('requirements.txt').read_text().splitlines()))
Path('AUDIT.md').write_text('\n\n'.join(parts)+'\n',encoding='utf8')
