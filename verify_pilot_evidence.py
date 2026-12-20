"""Independent, model-free development checks using original Inspec and saved scores."""
import csv
import json
import argparse
import re
import math
from pathlib import Path
from functools import lru_cache

from nltk.stem import PorterStemmer
from restore_predictions import dataset, restore, FILES
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
stem = lru_cache(None)(PorterStemmer().stem)


def norm(p):
    return " ".join(stem(x) for x in re.findall(r"\w+(?:\+\+|#)?",p.casefold()))


def verify(cache):
    if not __debug__:
        raise RuntimeError("Run without -O")
    raw = dict(restore(cache))
    for k,b in raw.items():
        assert sha256(b).hexdigest() == FILES[k], k
    docs = dataset(cache, "dev")
    records = json.loads(raw["sota_extension/pilot_predictions.json"])
    assert [r["id"] for r in records] == list(docs)[:10]+[max(docs,key=lambda d:len(docs[d]["abstract"].split()))]
    trial = json.loads(raw["sota_extension/one_predictions.json"])[0]
    with (ROOT / "sota_extension/pilot_scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==396
    seen = set()
    for r in records:
        doc = docs[r["id"]]
        text = doc["title"]+"\n"+doc["abstract"]
        body = " "+norm(text)+" "
        targets = {norm(p) for p in doc["keyphrases"]} - {""}
        for pool in ("shared","native"):
            if r is records[0]:
                assert trial[pool]["results"] == r[pool]["results"]
            spans=r[pool]["items"]
            for method,v in r[pool]["results"].items():
                totals={}
                for item,actual in zip(spans,v["occurrences"],strict=True):
                    p,a,b,i,j=item
                    assert text[a:b].lower().split()==p.lower().split()
                    assert (r["offsets"][i][0],r["offsets"][j-1][1])==(a,b)
                    assert math.isclose(sum(v["tokens"][i:j]),actual,rel_tol=2e-5,abs_tol=2e-5)
                    totals.setdefault(p,[]).append(actual)
                scores={p:sum(t)/(len(t) if len(p.split())==1 else 1) for p,t in totals.items()}
                unique={}
                for p in sorted(scores,key=scores.get,reverse=True):
                    if norm(p):
                        unique.setdefault(norm(p),[p,scores[p]])
                assert list(unique.values())==v["ranking"]
                for row in rows:
                    if (row["id"],row["pool"],row["method"])!=(r["id"],pool,method):
                        continue
                    k=int(row["k"])
                    key=(r["id"],pool,method,row["scope"],k)
                    assert key not in seen
                    seen.add(key)
                    gold=targets if row["scope"]=="all" else {x for x in targets if " "+x+" " in body}
                    positions=[i for i,p in enumerate(list(unique)[:k],1) if p in gold]
                    h,g=len(positions),len(gold)
                    a=len(gold.intersection(map(norm,totals)))
                    gain=lambda ranks:sum(1/math.log2(i+1) for i in ranks)
                    expected=dict(P=h/k,R=h/g,F1=2*h/(g+k),coverage=a/g,oracle=2*min(k,a)/(k+g),
                                  AP=sum(i/t for i,t in enumerate(positions,1))/g,
                                  RR=1/positions[0] if h else 0,
                                  nDCG=gain(positions)/gain(range(1,min(k,g)+1)))
                    for field,value in expected.items():
                        assert abs(float(row[field])-value)<1e-12,(key,field)
    assert len(seen)==396
    print("PASS 66 rankings, 396 exact and coverage rows, repeated first record")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=ROOT/"cache")
    verify(parser.parse_args().cache)
