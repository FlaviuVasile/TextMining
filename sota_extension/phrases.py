from pathlib import Path
import re
from functools import lru_cache
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
stem=lru_cache(None)(PorterStemmer().stem)
@lru_cache(100000)
def norm(text):
    return ' '.join(stem(w) for w in re.findall(r'\w+(?:\+\+|#)?',text.casefold()))

def unique(strings):
    out={}
    for s in strings:
        if norm(s): out.setdefault(norm(s),s)
    return list(out.values())

def native(text,tagged):
    # Maximal (NN.*|JJ)* NN.* chunks, sentence bounded.
    stop=set(Path('stop.txt').read_text(encoding='utf8').splitlines())
    phrases={}
    for sentence in tagged.strip().split('\n\n'):
        words=[]
        tags=[]
        for row in sentence.splitlines():
            a,b,tag=row.split()
            word=text[int(a):int(b)].lower()
            words.append((word,int(a),int(b)))
            tags.append(tag if len(word)>=3 else 'LESS')
        for match in re.finditer(r'[NJ]*N',''.join('N' if t.startswith('NN') else 'J' if t=='JJ' else '-' for t in tags)):
            group=words[match.start():match.end()]
            if group[0][0] not in stop:
                phrases.setdefault(' '.join(t[0] for t in group),[])
    # Include every exact surface occurrence of a selected type.
    for p in phrases:
        pattern=r'(?<!\w)'+r'\s+'.join(map(re.escape,p.split()))+r'(?!\w)'
        phrases[p]=[m.span(1) for m in re.finditer('(?=('+pattern+'))',text,re.I)]
    return phrases

def shared(text):
    pool={}
    run=[]
    for m in re.finditer(r'\w+(?:[-/]\w+)*(?:\+\+|#)?|[^\w\s]|\n',text+'.'):
        if m[0][0].isalnum():
            run.append(m)
            continue
        for i,w in enumerate(run):
            for size in range(1,min(3,len(run)-i)+1):
                group=run[i:i+size]
                if any(x[0].lower() in ENGLISH_STOP_WORDS for x in (w,group[-1])): continue
                phrase=' '.join(x[0] for x in group)
                if any(c.isalpha() for c in phrase):
                    pool.setdefault(phrase,[]).append((w.start(),group[-1].end()))
        run=[]
    return pool

def align(pool,offsets):
    starts={a:i for i,(a,b) in enumerate(offsets) if a<b}
    ends={b:i+1 for i,(a,b) in enumerate(offsets) if a<b}
    kept=[]
    lost=[]
    for p,spans in pool.items():
        if not spans: lost.append((p,None,None,'surface'))
        for a,b in spans:
            if a in starts and b in ends:
                kept.append((p,a,b,starts[a],ends[b]))
            else: lost.append((p,a,b,'truncated' if b>max(ends,default=0) else 'boundary'))
    return sorted(kept,key=lambda v:v[1:3]),lost

def suppress_nested(kept,lost):
    covered=set()
    for p,a,b,i,j in kept:
        parts=re.split(r'[\s-]+',p)
        if len(parts)>1:
            covered.update((q,x,y) for q,x,y,_,_ in kept if q in parts and a<=x and y<=b)
    lost.extend((*k,'nested') for k in sorted(covered))
    return [v for v in kept if v[:3] not in covered]

def rank(items,scores):
    totals={}
    for (p,a,b,i,j),score in zip(items,scores,strict=True):
        totals.setdefault(p,[]).append(score)
    values={p:sum(v)/(len(v) if len(p.split())==1 else 1) for p,v in totals.items()}
    ranked=unique(sorted(values,key=lambda p:-values[p]))
    return [(p,values[p]) for p in ranked]
