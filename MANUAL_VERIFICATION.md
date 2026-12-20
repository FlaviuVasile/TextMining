# Verificare manuală independentă · Automatic Keyphrase Extraction

**Întrebarea principală.** Poți reconstrui valorile raportate pornind de la textele, adnotările și predicțiile salvate? Da. Pentru TF-IDF am obținut **0,05687609 F1@10**. Mai jos poți verifica separat ce putea extrage modelul, ce a clasat bine și cum s-a calculat media. Un scor reprodus confirmă aritmetica pentru acest protocol. Nu dovedește că protocolul este singurul posibil.

## 0. Pregătirea unei verificări fără modificări

**Loc și căi.** Deschide în VS Code un terminal **PowerShell**. Toate căile relative din ghid pornesc exact din `.`. `NB` înseamnă `.\keyphrase_extraction.ipynb`. Numărăm celulele de la 1, inclusiv Markdown. De exemplu, celula 6 este blocul de cod `In [3]`. Deschide notebookul doar pentru citire. Fișierele `.time` conțin durate, iar fișierele din `.venv\etc\jupyter` sunt configurări, nu codul studiului.

```powershell
Set-Location -LiteralPath '.'
$py = (Resolve-Path '..\.venv\Scripts\python.exe').Path
& $py -B --version
& $py -B -m pip check
Get-Content .\requirements.txt
Get-ChildItem .\results -Recurse -File | Group-Object DirectoryName | Format-Table Count,Name
```

**Așteptat.** Python 3.11.9, `No broken requirements found.` și 6 PNG, 4 CSV de metrici, 2 fișiere de predicții, 9 tabele/configurări. `pip check` verifică compatibilitatea declarată. Pentru versiunile exacte compară `& $py -B -m pip list` cu `.\requirements.txt`. O diferență de versiune explică uneori alte rezultate. O cale inexistentă indică de obicei alt director sau alt mediu.

### Cum rulezi fragmentele Python

Păstrează același terminal. Citește întâi blocurile Python din acest ghid. Comanda următoare le separă în memorie, în ordinea apariției. Funcția rulează numai blocurile indicate de tine, într-un proces Python nou, fără să execute notebookul, să salveze scripturi ori să actualizeze fișierele de rezultate. `-B` dezactivează scrierea de bytecode. Fiecare pas precizează comanda completă, inclusiv blocurile de care depinde. Dacă preferi, copiază aceleași blocuri în ordine într-o consolă IPython separată. Nu executa text dintr-un document pe care nu l-ai citit.

```powershell
$guide = Get-Content -Raw -Encoding UTF8 .\MANUAL_VERIFICATION.md
$blocks = [regex]::Matches($guide, '(?ms)^\x60{3}python\r?\n(.*?)^\x60{3}\r?$')
function Invoke-ManualCheck([int[]]$Numbers) {
    $code = foreach ($number in $Numbers) { $blocks[$number].Groups[1].Value }
    ($code -join [Environment]::NewLine) | & $py -B -
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Verificarea a esuat. Citeste ultima linie din traceback.' }
}
$blocks.Count
```

Așteaptă **14** blocuri, numerotate de la 0. Dacă obții 0, verifică numele ghidului, codificarea și expresia regulată. Nu lipi marcajele Markdown în terminal. Un `AssertionError` înseamnă că o condiție concretă nu s-a verificat. Notează linia, ID-ul și valorile înainte de a trage concluzii. Un `ModuleNotFoundError` indică o problemă de mediu.

**Bloc 0 · NB 2, 10, 14.** Rulează `Invoke-ManualCheck 0`. Citește `.\cache\train.jsonl`, `.\cache\dev.jsonl`, `.\cache\test.jsonl` și `.\results\predictions\test.jsonl`. Compară ID-urile ca șiruri. Funcția `source(i)` citește textul celulei fără a-l executa.

```python
from pathlib import Path
import json, csv, re, math, statistics, hashlib, itertools
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as stops
root = Path.cwd()
def lines(path):
    return [json.loads(x) for x in Path(path).read_bytes().splitlines()]
def rows(path):
    return list(csv.DictReader(Path(path).read_text(encoding="utf-8-sig").splitlines()))
def table(name):
    return rows("results/tables/"+name+".csv")
def metrics(name):
    return rows("results/metrics/"+name+".csv")
nb = json.loads(Path("keyphrase_extraction.ipynb").read_bytes())["cells"]
def source(i):
    return "".join(nb[i-1]["source"])
data = {s:lines("cache/"+s+".jsonl") for s in ("train","dev","test")}
pred = lines("results/predictions/test.jsonl")
original = {d["id"]:d for d in data["test"]}
saved = {d["id"]:d for d in pred}
def body(d):
    return d["title"]+"\n"+d["abstract"]
def phrases(d,m):
    return [p for p,v in d["predictions"][m]]
main = ["TF-IDF","YAKE","TextRank","KeyBERT"]
print(len(nb),len(pred),len(original),len(saved))
```

Așteptat `22 500 500 500`. Ultimele două valori sunt numere de ID-uri distincte. Un dicționar poate ascunde duplicate prin suprascriere, de aceea verificăm separat și lungimile listelor.

## 1. Demonstrează proveniența și separarea datelor

**Fișiere și cod.** Cele trei JSONL din `.\cache`, NB 2 (`revision`, `download`, `splits`), NB 12 și `.\results\tables\quality.csv`. În PowerShell rulează

```powershell
Get-FileHash .\cache\train.jsonl,.\cache\dev.jsonl,.\cache\test.jsonl -Algorithm SHA256 | Format-List Path,Hash
Get-Content .\cache\test.jsonl -Encoding UTF8 -TotalCount 1
Get-Content .\results\tables\quality.csv
```

|Fișier|Rol|Documente|Referințe brute|SHA-256 local|
|---|---|---:|---:|---|
|train.jsonl|fit|1000|9805|EDD9CE5F147BC7A5F8F2D285ACBCD3458CE1D8A5CC1251DB2B2CD621DAD66D36|
|dev.jsonl|validation|500|4579|C2D1EEA6F2ED5DB76D6977787A390B2529FD15E8448317451A00105C2013E6EB|
|test.jsonl|test final|500|4921|71F67443D6B71970B21F3ADBB3464B31829C863C90E6F5FA9E42FA5B81505BAE|

**Verificare externă.** În browser deschide [revizia Inspec](https://huggingface.co/datasets/taln-ls2n/inspec/tree/dd723264101153ba5ddf3451e65446346000f496) și [loaderul original](https://huggingface.co/datasets/taln-ls2n/inspec/blob/dd723264101153ba5ddf3451e65446346000f496/inspec.py). Caută `Split.TRAIN`, `VALIDATION`, `TEST` și numele fișierelor. Verifică [dataset card](https://huggingface.co/datasets/taln-ls2n/inspec) pentru licența `unknown`. Nu presupune că ai drepturi de redistribuire. Pentru comparație octet cu octet, opțional, cu internet, rulează în același PowerShell

```powershell
@'
import urllib.request, pathlib
url = "https://huggingface.co/datasets/taln-ls2n/inspec/resolve/dd723264101153ba5ddf3451e65446346000f496/"
for name in ("train.jsonl","dev.jsonl","test.jsonl"):
    with urllib.request.urlopen(url+name,timeout=60) as response:
        print(name,response.status,response.read()==(pathlib.Path("cache")/name).read_bytes())
'@ | & $py -B -
```

Așteaptă `200 True` de trei ori. O eroare de rețea lasă proveniența externă neconfirmată. `False` cere compararea conținutului, inclusiv a terminatorilor de linie. Hash-urile locale singure nu autentifică sursa. NB 2 reutilizează fișiere existente fără verificare automată a hash-ului.

**Bloc 1 · PowerShell** `Invoke-ManualCheck 0,1`. Inspectează câmpurile, lipsurile, suprapunerea și structura predicțiilor.

```python
all_ids, texts = set(),set()
for s,docs in data.items():
    vocab = set()
    for d in docs:
        assert all(isinstance(d[k],str) and d[k].strip() for k in ("title","abstract","id"))
        assert isinstance(d["keyphrases"],list) and d["keyphrases"]
        assert all(isinstance(p,str) and p.strip() for p in d["keyphrases"])
        tokens = re.findall(r"\w+",body(d).lower())
        assert d["id"] not in all_ids and tuple(tokens) not in texts
        all_ids.add(d["id"])
        texts.add(tuple(tokens))
        vocab.update(tokens)
    print(s,len(docs),len(vocab),sum(not d["ordered_present_kp"] for d in docs))
assert set(original)==set(saved)
assert all(set(r["predictions"])==set(main+["Cosine","MPNet","MMR30","Unigrams","Keep stopwords"]) for r in pred)
```

Așteaptă `train 1000 10924 3`, `dev 500 7200 3`, `test 500 7516 3`. Ultima coloană numără listele `ordered_present_kp` goale. Aceste documente au totuși `keyphrases`. Lipsa unui ID, duplicatele între splituri, un câmp gol sau o predicție fără document sunt probleme. Normalizarea prin `\w+` detectează duplicate lexicale, nu parafraze. `keyphrases` este adnotarea distribuției Hugging Face. Nu poți demonstra doar din aceste fișiere fidelitatea față de toate versiunile istorice ale corpusului.

## 2. Separă tokenization, candidații și evaluarea

**NB 4** (`runs`, `candidates`, `norm`, `present`, `clean`), **NB 12**, `.\results\tables\summary.csv`, `.\results\tables\documents.csv` și cele două fișiere `test.jsonl`. În PowerShell rulează `Invoke-ManualCheck 0,2,3`. Blocul 2 generează ferestre după poziția de sfârșit. Notebookul pornește de la poziția de început. Mulțimea și frecvențele trebuie să coincidă, chiar dacă ordinea la egalitate poate diferi.

```python
porter = PorterStemmer()
@lru_cache(None)
def key(s):
    return " ".join(porter.stem(t) for t in re.findall(r"\w+(?:\+\+|#)?",s.casefold()))
def distinct(xs):
    return list(dict.fromkeys(key(x) for x in xs if key(x)))
def available(d):
    text = " "+key(body(d))+" "
    return [x for x in d["keyphrases"] if " "+key(x)+" " in text]
def grams(text,n=3):
    window = []
    for t in re.findall(r"\w+(?:[-/]\w+)*(?:\+\+|#)?|[^\w\s]|\n",text):
        if not t[0].isalnum():
            window = []
            continue
        window = (window+[t])[-n:]
        for j in range(len(window)):
            p = window[j:]
            if p[0].lower() in stops or p[-1].lower() in stops:
                continue
            if any(c.isalpha() for c in "".join(p)):
                yield " ".join(p)
print(list(grams("The models of networks, C++ 2024.")))
print(key("High-fidelity networks C++"))
```

**Exercițiu.** Cu creionul, taie `The` ca stopword la margine, păstrează `of` în interior, oprește-te la virgulă. `2024` singur nu are litere. Trebuie să rămână `models`, `models of networks`, `networks`, `C++`, `C++ 2024`. Normalizarea produce `high fidel network c++`. În candidați `High-fidelity` este un token. Evaluarea îl desparte. TF-IDF și TextRank folosesc lowercase, YAKE are propriul tokenizer, iar encoderul primește textul original. Stemming se folosește și la deduplicarea clasamentelor, înainte de metrici. Verifică în NB 4 că nu se face stemming în `fit`.

```python
assert len(set(original))==len(saved)==len(pred)==500 and original.keys()==saved.keys()
for i,d in original.items():
    assert d["keyphrases"]==saved[i]["references"]
    assert available(d)==saved[i]["present"]
for s,docs in data.items():
    print(s,len(docs),sum(len(d["keyphrases"]) for d in docs),
          sum(len(available(d)) for d in docs),sum(not available(d) for d in docs))
print(pred[0]["id"],pred[0]["references"][:3])
```

**Ieșire** în ordinea documente, referințe brute, referințe prezente și documente fără referințe prezente

```text
train 1000 9805 7715 3
dev 500 4579 3590 3
test 500 4921 3929 3
2007 [reference terms omitted from the public copy]
```

Calculează `3929 / 4921 = 79,8415%`. Compară fiecare listă, cu ordinea și capitalizarea originale. Referințele absente rămân în `all`. Prezența este potrivire de secvențe normalizate cu limite de token. Punctuația poate dispărea între termeni, deci „prezent” nu garantează că generatorul poate produce fraza. Orice diferență între `references` și `keyphrases` sau eliminarea celor trei cazuri din `all` cere investigație.

## 3. Recalculează metricile direct din predicții

**NB 4 și 14**, `.\results\predictions\test.jsonl`, `.\cache\test.jsonl`, `.\results\metrics\documents.csv` și `.\results\metrics\exact.csv`. Nu confunda ultimul `documents.csv` de metrici cu tabelul descriptiv din `results\tables`. Folosește `Invoke-ManualCheck 0,2,3,4` în PowerShell.

**Mai întâi pe hârtie.** Pentru `noise, Networks, network, data` și referințele `network, data`, după deduplicare hit-urile apar la rangurile 2 și 3. La k=5 există două locuri neocupate. Cu h=2 hit-uri și g=2 referințe distincte rezultă

- Precision = h/k = 0,4. Recall = h/g = 1. F1 = 2h/(k+g) = 4/7.
- AP = (1/2 + 2/3)/2 = 0,583333. Numitorul este g, inclusiv când g depășește k. RR = 1/2. Fără hit, ambele sunt zero.
- DCG = 1/log₂(3) + 1/log₂(4). Idealul plasează hit-urile la 1 și 2. nDCG = 0,693426.
- MAP și MRR sunt mediile AP și RR. Toate scorurile sunt trunchiate la k. F1 macro este media F1 pe documente. Media armonică a mediilor P și R poate fi diferită.

**Exemplu real.** La ID `2042`, KeyBERT are 13 referințe distincte și hit-uri la 1, 2, 3, 4, 5 și 8. P@10 = 0,6, R@10 = 6/13, F1@10 = 12/23, AP@10 = (5 + 6/8)/13, RR@10 = 1. Citește efectiv listele în `.\results\predictions\examples.json`. Verifică „cylindrical plasma” față de „cylindrical plasma source”.

Blocul 4 pornește de la rangurile hit-urilor, fără `exact()`, `norm()`, `present()` ori `clean()` din notebook. CSV-urile intră numai la comparația finală.

```python
def measure(predicted,refs,k):
    targets = set(distinct(refs))
    places = [i for i,p in enumerate(distinct(predicted)[:k],1) if p in targets]
    h,g = len(places),len(targets)
    precision,recall = h/k,h/g if g else 0
    f = 2*precision*recall/(precision+recall) if h else 0
    ap = sum(j/r for j,r in enumerate(places,1))/g if g else 0
    rr = 1/places[0] if places else 0
    discount = lambda r: 1/math.log2(1+r)
    ideal = sum(map(discount,range(1,min(k,g)+1)))
    ndcg = sum(map(discount,places))/ideal if ideal else 0
    return (precision,recall,f,ap,rr,ndcg)
print(measure(["noise","Networks","network","data"],["network","data"],5))
scores = {}
buckets = defaultdict(list)
for i,d in original.items():
    record = saved[i]
    for scope,refs in [("all",d["keyphrases"]),("present",available(d))]:
        if not refs:
            continue
        for m in record["predictions"]:
            ranked = phrases(record,m)
            assert len(ranked)==len(distinct(ranked))<=15
            for k in (5,10,15):
                values = measure(ranked,refs,k)
                scores[i,m,scope,k] = values
                buckets[m,scope,k].append(values)
means = {b:np.mean(v,axis=0) for b,v in buckets.items()}
for m in main:
    print(m,means[m,"all",10].round(6))
for dataset,lookup,fields in [
    ("documents",scores,"P R F1 AP RR nDCG"),
    ("exact",means,"P R F1 MAP MRR nDCG")]:
    checked = set()
    for r in metrics(dataset):
        index = (r["method"],r["scope"],int(r["k"]))
        if dataset=="documents":
            index = (r["id"],)+index
        assert index not in checked
        checked.add(index)
        assert np.allclose(lookup[index],[float(r[c]) for c in fields.split()],
                           atol=1e-10,rtol=0),index
    assert checked==set(lookup)
    print(dataset,len(checked))
```

|Metodă, all, k=10|P|R|F1|MAP|MRR|nDCG|
|---|---:|---:|---:|---:|---:|---:|
|TF-IDF|0,055000|0,066524|0,056876|0,023400|0,140118|0,066110|
|YAKE|0,188200|0,235884|0,196655|0,134629|0,568656|0,275614|
|TextRank|0,170000|0,213209|0,177451|0,111850|0,507724|0,241340|
|KeyBERT|0,238600|0,289646|0,245552|0,167150|0,563617|0,324062|

Trebuie să vezi `documents 26919` și `exact 54`. Calculul este 9 etichete × 3 praguri × (500 + 497), respectiv 9 × 3 × 2. O diferență peste 10⁻¹⁰ la scorurile exacte, ID-uri lipsă sau dublate, împărțirea la lungimea listei scurte ori numărarea de două ori a unei referințe indică o neconcordanță. Acest control verifică evaluarea, fără să presupună că rankerul a fost implementat corect.

## 4. Investighează TF-IDF și scorul de 5,69%

**NB 6** (`fit`, `extract`), **8, 10, 12**. Verifică `.\results\tables\weights.csv`, `.\results\tables\frozen.json`, `.\results\predictions\test.jsonl`. Rulează `Invoke-ManualCheck 0,2,5`. Pentru TF-IDF, `TfidfVectorizer` primește analyzer personalizat, `min_df=1`, `norm=None`. Analyzerul controlează n-grams, chiar dacă parametrul standard `ngram_range` nu apare. Urmărește `.fit(... for d in train)` și `.transform([text])`.

**Exemplu real.** În 10 din 1.000 de texte de train apare „finite element”. În documentul 2007 apare de patru ori. Cu logaritm natural și smoothing, IDF = 1 + ln(1001/11) = 5,5108595. Scor = 4 × IDF = 22,043438. „finite element model” apare într-un singur document de train și de trei ori în 2007. Scor = 3 × [1 + ln(1001/2)] = 21,646823. Primul scor este mai mare. Niciuna nu acoperă integral „high-fidelity finite element model”. Verifică în `weights.csv` primele cinci rânduri.

```python
df = Counter()
for d in data["train"]:
    df.update(set(grams(body(d).lower())))
def weight(p,c):
    return c*(1+math.log(1001/(1+df[p])))
print(len(df),df["finite element"])
tot = Counter()
ceilings = []
for i,d in original.items():
    counts = Counter(grams(body(d).lower()))
    tf_weights = {p:weight(p,c) for p,c in counts.items() if p in df}
    gold = set(distinct(d["keyphrases"]))
    possible = set(map(key,counts)) & gold
    known = set(map(key,tf_weights)) & gold
    top = saved[i]["predictions"]["TF-IDF"]
    hits = len(gold & {key(p) for p,s in top[:10]})
    tot.update(gold=len(gold),candidate=len(possible),known=len(known),
               hits=hits,zero=int(hits==0),short=int(len(top)<10),
               single=sum(len(p.split())==1 for p,s in top[:10]))
    ceilings.append(2*min(10,len(known))/(10+len(gold)))
    by_key = {}
    for p,s in tf_weights.items():
        by_key[key(p)] = max(s,by_key.get(key(p),0))
    assert len(top)==min(15,len(by_key))
    assert len({key(p) for p,s in top})==len(top)
    for (p,s),target in zip(top,sorted(by_key.values(),reverse=True)):
        assert math.isclose(s,tf_weights[p],abs_tol=1e-10) and math.isclose(s,target,abs_tol=1e-10)
print(tot,statistics.mean(ceilings))
```

**Cum citești diagnosticul.** Codul reconstruiește document frequency folosind un set pe document, apoi verifică scorul și poziția fiecărui rezultat salvat. La scor egal acceptă oricare variantă de aceeași valoare. Limita ideală presupune că toate referințele accesibile sunt puse primele.

|Control|Așteptat|Interpretare|
|---|---:|---|
|Vocabular train|64.315|Forme de suprafață eligibile, distincte de cele 10.924 cuvinte EDA|
|Referințe normalizate distincte în interiorul documentelor|4.902|4.921 brute minus 19 duplicate|
|Accesibile înainte de vocabular|3.452|În text și compatibile cu regulile de candidați după normalizare|
|Accesibile după vocabular|687|Doar 14,01% din cele 4.902|
|Hit-uri top 10|275|275/5.000 = 0,055 precizie macro|
|Documente fără hit în top 10|293|Peste jumătate din test|
|Liste sub 10|0|Scorul mic nu provine din locuri goale|
|Unigrams în cele 5.000 de poziții|4.278|85,56% din predicții|
|Plafon F1@10 macro pentru același spațiu|0,132263|Chiar și ordonarea ideală ar rămâne limitată|

**Verdict.** Reprezentarea elimină 2.765 din cele 3.452 de potriviri candidate. Din cele 687 încă posibile, 412 lipsesc din top 10. Verifică distinct filtrarea și rankingul. Cele 275 de hit-uri nu se împart pur și simplu la 4.902 pentru recall macro. Rezultatul efectiv de 5,69% este compatibil cu această implementare. Nu generaliza la toate variantele TF-IDF. Un termen absent din train cu scor nenul, un DF calculat din totalul aparițiilor, IDF fără smoothing, o normalizare L2 sau scorurile neordonate ar contrazice codul. Nu modifica parametrii după ce ai văzut testul.

## 5. YAKE · de ce câștigă scorul mai mic

**NB 6** (`yaker`, `extract`), `.\results\tables\frozen.json`, `.\results\predictions\test.jsonl`. Deschide și `..\.venv\Lib\site-packages\yake\yake.py`, funcția `extract_keywords`, apoi `..\.venv\Lib\site-packages\yake\datarepresentation.py`, liniile cu `self.H`. În PowerShell rulează `Invoke-ManualCheck 0,6`.

```python
import yake
from yake.datarepresentation import DataCore
y = yake.KeywordExtractor(lan="en",n=3,dedupLim=.7,top=30)
sample = "Plasma models. Plasma models."
dc = DataCore(text=sample,stopword_set=y.stopword_set,windowsSize=y.windowsSize,n=3)
dc.build_single_terms_features(features=y.features)
dc.build_mult_terms_features(features=y.features)
for label,w in dc.terms.items():
    print(label,w.H)
print(y.extract_keywords(sample))
print(y.extract_keywords(body(original["2007"]))[:3])
```

**Calculează.** Ambele cuvinte au H ≈ 0,253520423. Pentru perechea fără stopwords, cu două apariții, costul este H² / [(1 + 2H) × 2] ≈ 0,021324108. Pentru fiecare unigram H / [(1 + H) × 2] ≈ 0,101123371. „Plasma models” trebuie să fie prima. Exemplul este un test de funcție, separat de benchmark. În `datarepresentation.py` urmărește `WFreq`, `WPos`, `WCase`, `WRel` și `WSpread`. Ele măsoară frecvența normalizată, poziția în propoziții, capitalizarea, diversitatea vecinilor și răspândirea între propoziții. Formula simplificată de mai sus nu acoperă conectorii interni.

**Control real.** La ID 2007 primele două sunt „Visible Human Female” ≈ 0,01155952 și „finite element model” ≈ 0,01221516. Configurația folosește `lan='en'`, `n=3`, `dedupLim=.7`, `top=30`. Biblioteca elimină un candidat prea similar când similaritatea depășește limita. Proiectul mai deduplică prin Porter și păstrează până la 15. Ordonarea descrescătoare a acestor costuri, înlocuirea lui `dedupLim` cu pragul semantic sau așteptarea a 30 de rezultate salvate ar fi interpretări greșite.

## 6. TextRank · construiește graful cu mâna

**NB 6** (`graph`, ramura TextRank), **12**, `.\results\figures\graph.png` și `.\results\predictions\test.jsonl`. Rulează `Invoke-ManualCheck 0,2,7` în PowerShell.

```python
import networkx as nx
def graph_check(text,width):
    g = nx.Graph()
    recent = []
    for w in re.findall(r"\w+(?:[-/]\w+)*(?:\+\+|#)?|[^\w\s]|\n",text.lower()):
        if not w[0].isalnum():
            recent = []
            continue
        if w not in stops:
            g.add_node(w)
            for u in recent:
                if u not in stops and u!=w:
                    g.add_edge(u,w,weight=1+g.get_edge_data(u,w,{}).get("weight",0))
        recent = (recent+[w])[-(width-1):]
    return g
g = graph_check("plasma laser plasma",2)
print(list(g.edges(data=True)),nx.pagerank(g,alpha=.75))
text = body(original["2007"])
g = graph_check(text,5)
pr = nx.pagerank(g,alpha=.75,max_iter=500)
def tr(p):
    return sum(pr.get(t,0) for t in p.split())/math.sqrt(len(p.split()))
print(len(g),g.number_of_edges(),sum(pr.values()),g["finite"]["element"])
for p,s in saved["2007"]["predictions"]["TextRank"]:
    assert abs(tr(p)-s)<1e-8
print(max(set(grams(text.lower())),key=tr),tr("finite element model"))
```

**Pe hârtie.** Pentru „plasma laser plasma”, window=2 înseamnă vecini imediat alăturați. Muchia neorientată plasma–laser apare de două ori, deci are greutate 2. Nu există buclă. Prin simetrie fiecare nod are PageRank 0,5. Cu damping 0,75, un pas dă (1−0,75)/2 + 0,75 × 0,5 × 2/2 = 0,5. Scorul „plasma laser” este (0,5+0,5)/√2 ≈ 0,707107. Trigrama repetată ar primi 1,5/√3 ≈ 0,8660. Este o consecință a însumării pe poziții.

**Pe document.** Cu window=5 distanța maximă este 4. Stopwords ocupă poziții, dar nu devin noduri. Punctuația rupe fereastra. Formula generală este `PR(i)=(1−d)/N + d·Σ PR(j)·w(j,i)/Σ w(j,u)`, cu redistribuția nodurilor fără ieșiri. În 2007 așteaptă 64 noduri, 145 muchii, sumă ≈ 1, greutate 4 pentru finite–element. „finite element model” conduce cu 0,062358598. Blocul reconstruiește muchiile în direcția opusă parcurgerii din NB și verifică fiecare scor salvat. Dacă apar 16 noduri în PNG, este corect, figura afișează numai cele mai centrale 16 după calculul complet. Un PageRank calculat direct pe 16 noduri, muchii peste punctuație sau pierderea greutăților ar fi erori.

## 7. KeyBERT · cosine și MMR pe vectorii efectivi

**NB 2** (`encoder`, `versions`), **6** (`vectors`, `keybert`), **10**. Vezi `.\cache\all-MiniLM-L6-v2\revision.json`, `.\cache\all-mpnet-base-v2\revision.json`, fișierele `.npy` și `.time` din aceleași directoare, `.\results\predictions\test.jsonl`. În PowerShell rulează `Invoke-ManualCheck 0,2,8`. Pentru a afla numele exact al matricei, poți citi expresia `folder/(hashlib.sha256(token).hexdigest()+".npy")`. Cheia depinde de text, revizie, ordinea candidaților și eticheta de batching.

```python
def load_matrix(name,strings):
    folder = Path("cache")/name
    version = json.loads((folder/"revision.json").read_bytes())["sha"]
    token = json.dumps(["separate-document",version,strings]).encode()
    return np.load(folder/(hashlib.sha256(token).hexdigest()+".npy"),allow_pickle=False)
doc = body(original["2007"])
# Reconstruim ordinea de inceput, apoi lungimea, pentru cheia cache.
def ordered(text):
    seq = []
    for t in re.findall(r"\w+(?:[-/]\w+)*(?:\+\+|#)?|[^\w\s]|\n",text)+["."]:
        if t[0].isalnum():
            seq.append(t)
        else:
            for j in range(len(seq)):
                for size in range(1,min(3,len(seq)-j)+1):
                    yield " ".join(seq[j:j+size])
            seq = []
valid = set(grams(doc))
pool = list(dict.fromkeys(p for p in ordered(doc) if p in valid))
a = load_matrix("all-MiniLM-L6-v2",[doc]+pool)
assert np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
v = a[1:].astype(float)
rel = v @ a[0]
first = int(rel.argmax())
next_scores = .7*rel-.3*(v @ v[first])
second = max((j for j in range(len(pool)) if key(pool[j])!=key(pool[first])),
             key=lambda j:next_scores[j])
print(a.shape,pool[first],rel[first],pool[second],rel[second],v[second]@v[first],next_scores[second])
```

**Exemplu manual.** Pentru vectori unitari d=(1,0), a=(0,8; 0,6), cosine(d,a)=0,8. Pentru vectori nenormalizați împarte produsul scalar la produsul normelor. Primul candidat maximizează numai cosine. Pentru următorul, la diversitate 0,3, calculează `0,7 × relevanță − 0,3 × similaritate maximă cu selecția`. În 2007 matricea are dimensiunea (142,384), primul rând este documentul, urmează 141 candidați. „organ reconstruction software” are 0,57298733. Pentru „finite element mesh”, 0,7 × 0,50099098 − 0,3 × 0,20671923 ≈ **0,28867791**. Compară cu al doilea scor salvat. Ulterior, maximul se ia peste toți candidații selectați. MMR poate produce scoruri negative legitime.

**Semne de eroare.** Norme departe de 1, primul scor egal cu valoarea de mascare −1000000, o dublură după stemming, utilizarea referințelor la ranking sau diferențe peste circa 10⁻⁵ la aceiași vectori. Un cache absent împiedică această verificare, fără să demonstreze un algoritm greșit. Pentru a verifica encoderul fără încredere în cache, folosește rularea izolată de la pasul 12. Modelul este o implementare directă a metodei KeyBERT. Nu există o dependență de pachetul `keybert`. Textul și candidații sunt codificați separat pentru a limita padding. Verifică `sentence_bert_config.json` în fiecare director de model pentru limitele 256 și 384. Trunchierea poate afecta comparația.

## 8. Similaritatea semantică și redundanța

**NB 4** (`assignment`), **14**, `.\cache\paraphrase-MiniLM-L3-v2\revision.json`, `.\results\metrics\semantic.csv`, `.\results\metrics\efficiency.csv`. Rulează `Invoke-ManualCheck 0,2,8,9` în PowerShell. Blocul 8 definește cititorul de matrice.

```python
from scipy.optimize import linear_sum_assignment
r = saved["2007"]
seen = set()
refs = []
for p in original["2007"]["keyphrases"]:
    if key(p) not in seen:
        seen.add(key(p))
        refs.append(p)
allp = [p for m in r["predictions"] for p in phrases(r,m)[:10]]
strings = list(dict.fromkeys(refs+allp))
emb = load_matrix("paraphrase-MiniLM-L3-v2",strings)
look = dict(zip(strings,emb))
x = np.stack([look[p] for p in phrases(r,"TF-IDF")[:10]])
sim = x @ emb[:len(refs)].T
ii,jj = linear_sum_assignment(-sim)
print(sim.shape,len(set(jj)),sum(sim[ii,jj])/10,
      np.mean([x[i]@x[j] for i,j in itertools.combinations(range(len(x)),2)]))
```

**Exemplu manual.** Pentru matricea [[0,9; 0,8], [0,8; 0,1]], diagonala dă 1,0, cealaltă asociere 1,6. Alege 1,6. Maximul separat pe fiecare rând ar da 1,7 prin reutilizarea aceleiași referințe. La zece locuri fixe, dacă numai aceste două perechi există, scorul este 0,16. Pentru TF-IDF, ID 2007, așteaptă (10,20), 10 referințe diferite, 0,54069408 similaritate și 0,338524 aproximativ redundanță. Redundanța este media celor 45 de perechi de predicții distincte, fără diagonală. Cu mai puțin de două predicții codul folosește zero.

**Interpretare.** Se maximizează suma globală a cosine, împărțită la zece inclusiv pentru liste scurte. Nu există prag sau semantic F1. Pot fi forțate perechi slabe, iar documentele cu puține adnotări sunt dezavantajate. Evaluatorul este un checkpoint diferit, dar din familia MiniLM. Nu tratează echivalența ca un expert. În `.\results\predictions\examples.json` la ID 2042, „cylindrical plasma” are aproximativ 0,943 față de „cylindrical plasma source”, deși lipsește substantivul central. Câmpul `review` compară doar erori și referințe ratate, nu reproduce matricea completă. Ar fi o eroare să consideri 0,943 un hit exact sau să folosești modelul extractorului ca evaluator.

## 9. Verifică selecția, leakage și experimentele A–F

**NB 2, 6, 8, 10, 12, 14, 16, 18.** În PowerShell citește fișierele exacte

```powershell
Get-Content .\results\tables\validation.csv
Get-Content .\results\tables\frozen.json
Get-Content .\results\tables\groups.csv
Get-Content .\results\metrics\efficiency.csv
Import-Csv .\results\metrics\exact.csv | Where-Object { $_.scope -eq 'all' -and $_.k -eq '10' } | Format-Table method,P,R,F1
```

**Control de flux.** În VS Code caută `.fit(`, `for d in dev`, `np.argmax`, `frozen.json` și `enumerate(test)` în această ordine. NB 2 citește și testul pentru validarea structurii. NB 6 învață IDF doar din `train`, iar smoke test folosește primele 40 de documente dev. NB 8 maximizează macro F1@10 pe tot dev, prima configurație la egalitate. NB 10 folosește `best` din memorie, nu recitește JSON. NB 16 calculează medianele numai pe dev. Oprirea la primele 40 în selecția finală, vocabular construit din test, parametri aleși din `exact.csv` sau modificarea lui `best` după freeze ar indica leakage. Fișierele finale nu demonstrează singure istoricul tuturor deciziilor.

Rulează `Invoke-ManualCheck 0,2,4,10`. Blocul 10 folosește scorurile independente și reconstruiește grupurile din text și adnotări.

```python
frozen = json.loads(Path("results/tables/frozen.json").read_bytes())
assert len(table("validation"))==18
for m in main:
    options = [r for r in table("validation") if r["method"]==m]
    winner = max(options,key=lambda r:float(r["F1"]))
    assert [int(winner["a"]),float(winner["b"])]==frozen[m]
    print(m,frozen[m],winner["F1"],[round(means[m,"all",k][2],6) for k in (5,10,15)])
assert all(r["predictions"]["KeyBERT"]==r["predictions"]["MMR30"] for r in pred)
for m in ("MPNet","Cosine","MMR30","Unigrams","Keep stopwords"):
    print(m,round(means[m,"all",10][2],6))
for r in metrics("efficiency"):
    group = [t for t in metrics("semantic") if t["method"]==r["method"]]
    assert len(group)==500 and {t["id"] for t in group}==set(original)
    for field in ("similarity","redundancy","seconds"):
        assert abs(statistics.mean(float(t[field]) for t in group)-float(r[field]))<1e-6
    for field,col in [("seconds","total"),("wall","wall_total")]:
        assert abs(sum(float(t[field]) for t in group)-float(r[col]))<1e-6
def features(d):
    refs = d["keyphrases"]
    return dict(tokens=len(re.findall(r"\w+",body(d).lower())),refs=len(refs),
                mean_length=statistics.mean(len(key(p).split()) for p in refs),
                absent=1-len(available(d))/len(refs))
val = [features(d) for d in data["dev"]]
test_features = {i:features(d) for i,d in original.items()}
for r in table("groups"):
    feature = r["feature"]
    cut = statistics.median(v[feature] for v in val)
    ids_group = [i for i,v in test_features.items() if (v[feature]<=cut)==r["group"].startswith("<=")]
    assert len(ids_group)==int(r["count"])
    for m in main:
        assert abs(statistics.mean(scores[i,m,"all",10][2] for i in ids_group)-float(r[m]))<1e-10
    print(feature,cut,len(ids_group))
```

|Metodă|a și b în ordinea grilei|Maxim dev F1@10|F1@5 test|F1@10 test|F1@15 test|
|---|---|---:|---:|---:|---:|
|TF-IDF|max n=3, min_df=1|0,066615|0,042374|0,056876|0,062461|
|YAKE|max n=3, dedupLim=0,7|0,203942|0,180719|0,196655|0,199747|
|TextRank|window=5, damping=0,75|0,176347|0,150156|0,177451|0,187860|
|KeyBERT|max n=3, diversity=0,3|0,250547|0,217325|0,245552|0,249265|

### A · Comparația sistemelor

NB 10, 14, 20. În `.\results\predictions\test.jsonl` verifică aceleași 500 de ID-uri și aceleași referințe pentru cele patru metode. Compară tabelul de la pasul 3 și `.\results\predictions\examples.json`. La 2007 TF-IDF oferă fragmente generice ca „model”, TextRank repetă variante cu „finite element”, YAKE trunchiază „National Library of Medicine”, iar KeyBERT identifică „biological soft tissues”. Verifică exact în text înainte de a eticheta o eroare. Metodele au reguli de candidați diferite, deci nu poți atribui toate diferențele exclusiv modelului de ranking.

### B · Sensibilitatea la k

NB 14, 18. Folosește același prefix de 5, 10, 15 din lista salvată. La KeyBERT, precision scade aproximativ 0,300 → 0,239 → 0,206 și recall urcă 0,189 → 0,290 → 0,368. Recall nu poate scădea când prelungești aceeași listă pe aceleași referințe. Precision poate crește sau scădea. F1@15 mai mare pe test nu justifică schimbarea retrospectivă a criteriului de selecție.

### C · Grila

NB 6 și 8. Numără 4+4+4+6=18 configurații. Verifică manual cele patru maxime de mai sus, inclusiv comparația strânsă YAKE 0,203942 față de 0,203476. Verificarea CSV-ului confirmă alegerea, nu toate predicțiile de validation, care nu sunt păstrate. Reproducerea lor cere rerularea izolată. Un maxim pe altă metrică sau pe test este o problemă.

### D · MiniLM față de MPNet

NB 10, 14. Compară `KeyBERT` cu `MPNet`. Singura setare introdusă diferit este checkpointul. F1@10 este 0,245552 față de 0,244899. `seconds` este aproximativ 0,28935 față de 1,85893 s/document, adică 6,42×. `total` este 144,67 față de 929,46 s. `wall_total` la rularea cu cache este aproximativ 1,77 față de 14,93 s. NB 10 scade timpul apelului `vectors` și adaugă durata originală de encoding din `.time`. `seconds` estimează costul fără reutilizarea vectorilor, excluzând încărcarea modelului și fit. Nu interpreta raportul drept benchmark universal, nici diferența mică drept dovadă de echivalență. Timpul negativ sau o sumă inconsecventă ar semnala probleme.

### E · Ablation

NB 10, 14. Compară perechile de mai jos la k=10, scope=all. Scade din valoarea din dreapta valoarea din stânga.

|Comparație|F1 inițial → final|Ce rămâne fix|
|---|---|---|
|Cosine → MMR30|0,213251 → 0,245552|MiniLM, n≤3|
|Unigrams → KeyBERT|0,067902 → 0,245552|MiniLM, MMR 0,3|
|Keep stopwords → TF-IDF|0,038674 → 0,056876|n≤3, min_df=1, același train|

Redundanța Cosine → MMR30 scade de la 0,459505 la 0,342612. `MMR30` și `KeyBERT` au liste identice în această rulare. Ar fi greșit să le tratezi ca observații independente. `Unigrams` filtrează după codificarea întregului pool, deci nu măsoară economia unui encoder care vede exclusiv unigrams.

### F · Caracteristicile documentelor

NB 12 și 16. Verifică `.\results\tables\documents.csv` și `.\results\tables\groups.csv`. Grupurile ≤ mediană și > mediană trebuie să totalizeze fiecare 500. Pentru lungime pragul este 118, cu 233/267 documente. Pentru numărul de adnotări 9, cu 273/227. Pentru lungimea medie 2,4166667, cu 245/255. Pentru proporția absentă 0,196153846, cu 279/221. Folosește mediana completă, nu eticheta rotunjită. KeyBERT scade de la 0,284415 la 0,196490 în ultima împărțire. O diferență între grupuri nu demonstrează cauzalitate. ID-uri asociate după ordinea rândurilor în loc de cheie pot falsifica rezultatul.

## 10. Experimentul G · inferență statistică pe perechi

**NB 16**, `.\results\tables\paired.csv`, `.\results\tables\intervals.csv`, `.\results\metrics\documents.csv`. În PowerShell rulează `Invoke-ManualCheck 0,2,4,11`. Blocul nu ia diferențele din CSV. Le reconstruiește din predicții.

```python
from scipy.stats import wilcoxon, rankdata
ids = sorted(original)
vals = {m:np.array([scores[i,m,"all",10][2] for i in ids]) for m in main}
rng = np.random.default_rng(42)
draw = rng.integers(0,len(ids),size=(5000,len(ids)))
def ci(v):
    return np.percentile(v[draw].mean(axis=1),[2.5,97.5])
for r in table("intervals"):
    v = vals[r["method"]]
    assert np.allclose([v.mean(),*ci(v)],[float(r[c]) for c in ("mean","low","high")],atol=1e-10,rtol=0)
print(ci(vals["TF-IDF"]))
out = []
for m,t in itertools.combinations(main,2):
    delta = np.round(vals[m]-vals[t],12)
    z = delta[delta!=0]
    ranks = rankdata(np.abs(z))
    effect = (ranks[z>0].sum()-ranks[z<0].sum())/ranks.sum()
    p = wilcoxon(z,alternative="two-sided",method="approx",correction=False).pvalue
    out.append((p,m,t,len(z),delta.mean(),*ci(delta),effect))
adj = 0
assert len(table("paired"))==6
for j,(p,m,t,n,d,lo,hi,e) in enumerate(sorted(out)):
    adj = max(adj,min(1,(6-j)*p))
    r = table("paired")[j]
    assert [m,t]==[r["first"],r["second"]]
    assert np.allclose([p,adj],[float(r["p"]),float(r["Holm"])],rtol=1e-7,atol=0)
    assert np.allclose([n,d,lo,hi,e],[float(r[c]) for c in
                       ("nonzero","delta","low","high","rank_biserial")],atol=1e-10,rtol=0)
    print(m,t,n,round(d,5),round(e,4),format(adj,".4g"))
```

**Wilcoxon pe hârtie.** Pentru diferențe 0, +0,1, −0,2, +0,3 elimini zero. Rangurile magnitudinilor sunt 1, 2, 3. Suma pozitivă este 4, cea negativă 2. Statistică bilaterală W=min(4,2)=2. Efectul rank-biserial este (4−2)/6=0,3333. La magnitudini egale folosești rangul mediu. Pentru datele reale, ordinea documentelor este lexicografică după ID text. Diferențele sunt prima metodă minus a doua, rotunjite la 12 zecimale. Wilcoxon este bilateral, aproximativ, fără corecție de continuitate. Presupune perechi independente între documente și, pentru interpretarea ca deplasare, diferențe cu distribuție aproximativ simetrică. Multe zerouri sau asimetria merită discutate.

**Holm.** Ordonează crescător cele șase p-values. Înmulțește cu 6, 5, 4, 3, 2, 1, ia maximul cumulativ și plafonează la 1. De exemplu, pentru trei valori 0,01, 0,02, 0,03 obții 0,03, 0,04, 0,04. Nu folosi o toleranță absolută mare la p-values foarte mici.

**Bootstrap.** Cu seed 42 extragi cu înlocuire 500 de indici pentru fiecare dintre 5.000 de replici. Aceiași indici se aplică ambelor metode. Calculezi media pe fiecare replică și percentilele 2,5 și 97,5. Reordonarea ID-urilor poate modifica puțin intervalul realizat, chiar cu același seed. Folosește `default_rng` și păstrează zerourile la bootstrap. Intervalele sunt punctuale, fără ajustare simultană.

|Contrast|Perechi nenule|Diferență F1|Efect|p Holm aproximativ|
|---|---:|---:|---:|---:|
|TF-IDF − KeyBERT|438|−0,18868|−0,9496|1,068 × 10⁻⁶⁵|
|TF-IDF − YAKE|396|−0,13978|−0,9339|1,146 × 10⁻⁵⁷|
|TF-IDF − TextRank|398|−0,12057|−0,8491|3,367 × 10⁻⁴⁸|
|TextRank − KeyBERT|343|−0,06810|−0,6301|1,420 × 10⁻²³|
|YAKE − KeyBERT|349|−0,04890|−0,4585|2,250 × 10⁻¹³|
|YAKE − TextRank|307|+0,01920|+0,2197|0,0008463|

Așteaptă CI 95% TF-IDF [0,05023206, 0,06391940] și YAKE − KeyBERT [−0,06052, −0,03654]. Toate trec pragul 0,05 după Holm. Diferența de 0,0192 are altă importanță practică decât 0,1887. Un semn opus poate proveni din inversarea ordinii metodelor. Un test pe cele patru medii în loc de cele 500 de perechi ar fi nevalid.

## 11. Compară vizualizările cu datele numerice

**NB 12 și 18.** În PowerShell listează imaginile, apoi deschide-le din Explorer sau VS Code la zoom 100%. Folosește `Get-Content` pe fiecare CSV indicat. Scorurile din CSV sunt proporții, nu procente. Caută în `source(18)` sau direct în NB liniile `bars`, `pivot`, `errorbar` și `finish`.

```powershell
Get-ChildItem .\results\figures\*.png | Format-Table Name,Length
Get-Content .\results\tables\intervals.csv
Get-Content .\results\tables\paired.csv
Import-Csv .\results\metrics\exact.csv | Where-Object { $_.method -eq 'KeyBERT' } | Format-Table scope,k,P,R,F1
```

|Cale exactă a imaginii|Ce deschizi în paralel|Ce trebuie să vezi și ce ar fi suspect|
|---|---|---|
|`.\results\figures\corpus.png`|`.\results\tables\summary.csv`, `.\results\tables\documents.csv`, `.\cache\train.jsonl`, `.\cache\dev.jsonl`, `.\cache\test.jsonl`|Bare pentru 1, 2, 3, 4+ tokeni cu 2456, 8934, 5284, 2631. „internet” apare de 67 ori. Procente prezente aproximativ 78–80%. Verifică dacă train are mai multe observații deoarece este dublu.|
|`.\results\figures\graph.png`|`.\cache\test.jsonl`, ID 2007, NB 12|16 noduri pe cerc, inclusiv finite și element. Dimensiunea urmează PageRank și grosimea crește cu greutatea. Un nod poate fi izolat în subgraf. O figură pentru alt ID nu susține exemplul.|
|`.\results\figures\retrieval.png`|`.\results\metrics\exact.csv`|Doar all, patru metode. Barele F1@10 coincid cu punctele de la 10. TF-IDF ≈ 0,057, KeyBERT ≈ 0,246. Verifică să nu fie folosit accidental present.|
|`.\results\figures\validation.png`|`.\results\tables\validation.csv`, `.\results\tables\frozen.json`|Patru panouri cu 4, 4, 4, 6 bare. Urmărește maximul din fiecare. Axele verticale diferă.|
|`.\results\figures\tradeoffs.png`|`.\results\metrics\efficiency.csv` și `.\results\metrics\exact.csv`|MPNet are bara de timp ≈ 1,86 secunde, MiniLM ≈ 0,29. Panourile de jos compară F1 și redundanța. Similaritatea aliniată 0,557 pentru KeyBERT nu este F1.|
|`.\results\figures\comparisons.png`|`.\results\tables\groups.csv` și `.\results\tables\paired.csv`|Opt grupe și șase intervale pentru diferențe. Doar YAKE − TextRank e la dreapta lui zero. Intervalele individuale din `intervals.csv` sunt alt obiect statistic.|

Pentru frecvențele din prima figură rulează `Invoke-ManualCheck 0,2,12`. Un număr diferit poate proveni din utilizarea referințelor deduplicate sau a stem-urilor în locul formei originale lowercase.

```python
raw = [p for docs in data.values() for d in docs for p in d["keyphrases"]]
print(len(raw),Counter(min(4,len(key(p).split())) for p in raw))
print(Counter(p.lower() for p in raw).most_common(3))
```

**Exemple și demo.** NB 20 și 22, `.\results\predictions\examples.json`. Verifică pentru ID-urile 2007 și 2042 că `correct` și `incorrect` împart lista `ranked`, iar `missed` reprezintă referințele distincte fără hit. La 2007 trebuie să apară 5 referințe absente, la 2042 zero. În copia izolată descrisă mai jos, după Run All, poți executa `demo(index=1)` și `demo(paragraph="Plasma models describe plasma flow.")`. Așteaptă patru coloane și referințe numai pentru documentul Inspec. O listă mai scurtă la paragraful scurt este normală. Nu compara direct magnitudinile YAKE cu cosine.

## 12. Execuție și reproducibilitate fără suprascrierea originalului

**Control static.** `.\keyphrase_extraction.ipynb`, toate celulele. Rulează `Invoke-ManualCheck 0,13`. Verifică și liniile de flux tipărite.

```python
print([(i,c.get("execution_count")) for i,c in enumerate(nb,1) if c["cell_type"]=="code"])
outputs = [o for c in nb for o in c.get("outputs",[])]
print("errors",sum(o["output_type"]=="error" for o in outputs),
      "plots",sum("image/png" in o.get("data",{}) for o in outputs))
for o in outputs:
    if o.get("name")=="stderr":
        print("warning","".join(o["text"])[:220])
for i in [2,6,8,10,16]:
    print(i,[line.strip() for line in source(i).splitlines()
             if any(k in line for k in (".fit(","for d in dev","argmax","frozen.json","enumerate(test)","median()"))])
```

Așteaptă 11 perechi (2,1), (4,2), …, (22,11), `errors 0 plots 6`. Poate apărea avertismentul `IProgress not found`. Acesta privește widgetul de progres. Un output de tip `error`, lipsa unui grafic sau un contor gol necesită verificări. Contoarele singure nu demonstrează că outputurile corespund codului. Conform istoricului documentat în `.\AUDIT.md`, graful din celula 12 a fost rerulat separat pentru layout, iar Markdown a fost completat ulterior. Compară și `.\cache\replay.log` dacă este prezent. Un log este indiciu, nu probă suficientă.

**Test opțional de execuție.** Nu apăsa Run All pe original. Celulele 8, 10, 12, 14, 16, 18 și 20 scriu rezultate. Următoarele comenzi sunt exclusiv pentru verificarea ta ulterioară și creează numai o copie nouă în TEMP. Nu necesită activarea mediului și nu modifică fișierele originale. Ai nevoie de câțiva GB liberi. Verifică sursa notebookului înainte de a o executa. În terminalul PowerShell inițial rulează

```powershell
$original = (Get-Location).Path
$scratch = Join-Path $env:TEMP ("inspec-check-" + [guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $scratch | Out-Null
Copy-Item -LiteralPath .\keyphrase_extraction.ipynb -Destination $scratch
Copy-Item -LiteralPath .\cache -Destination $scratch -Recurse
$scratch
```

Pentru o reproducere **cold**, alege un alt director nou prin aceleași comenzi și omite linia `Copy-Item -LiteralPath .\cache ...`. Este necesar internet și `curl.exe`. Pentru o rulare **warm**, păstrează linia. Nu șterge cache-ul original. Pentru ambele cazuri rulează

```powershell
Push-Location -LiteralPath $scratch
$oldPath = $env:Path
try {
    $env:Path = (Split-Path $py) + ';' + $oldPath
    & $py -B -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output verified.ipynb .\keyphrase_extraction.ipynb
    if ($LASTEXITCODE -ne 0) { throw 'Executia trebuie verificata inainte de comparatie.' }
} finally {
    $env:Path = $oldPath
    Pop-Location
}
```

Așteaptă `verified.ipynb` și un nou `results` în `$scratch`. Notebookul folosește căi relative. Dacă primești `ModuleNotFoundError` verifică în copia Jupyter `import sys; print(sys.executable)` și compară cu `$py`. Nu instala sau repara automat nimic. Timpii istorici de ordinul a 10 minute cu cache și aproximativ 29 de minute pentru prima trecere de calcul sunt orientativi. O rulare fără cache poate dura mai mult.

**Comparație după execuție**, din rădăcina originală, în aceeași sesiune PowerShell

```powershell
$files = Get-ChildItem .\results -Recurse -File | Where-Object {
    $_.Extension -in '.csv','.json','.jsonl' -and $_.Name -notin 'semantic.csv','efficiency.csv'
}
$files.Count
foreach ($f in $files) {
    $relative = $f.FullName.Substring($original.Length+1)
    $other = Join-Path $scratch $relative
    if (-not (Test-Path -LiteralPath $other)) { "Lipsa $relative"; continue }
    if ((Get-FileHash -LiteralPath $f.FullName).Hash -ne (Get-FileHash -LiteralPath $other).Hash) { "Diferit $relative" }
}
$left = Import-Csv .\results\metrics\semantic.csv
$right = Import-Csv (Join-Path $scratch 'results\metrics\semantic.csv')
Compare-Object $left $right -Property id,method,similarity,redundancy | Select-Object -First 10
```

**Criteriu.** 13 fișiere și nicio diferență este rezultatul ideal la warm replay. Într-o rulare cold se pot schimba ultimele zecimale ale vectorilor. Dacă hash-ul diferă, compară separat ID-urile, ordinea frazelor, scorurile, configurațiile și formatarea. Diferențele de timpi și metadate PNG nu sunt eșecuri de reproducere științifică. O schimbare a clasamentelor, configurației sau scorurilor exacte trebuie explicată, nu ascunsă prin rotunjire.

## 13. Verifică literatura și afirmațiile state-of-the-art

**Loc.** `.\AUDIT.md`, secțiunea `Defense and literature`, NB 1, 5 și 19. Deschide în browser fiecare lucrare de mai jos. Nu ai nevoie de comenzi. Compară titlul, autorii, anul, metoda și protocolul din articol cu afirmația din proiect.

|Sursa primară|Ce cauți și cum identifici o exagerare|
|---|---|
|[Hulth, 2003](https://aclanthology.org/W03-1028/)|Contextul Inspec și tipul de adnotări. Compară separat distribuția Hugging Face. `inspec.py` declară `VERSION = datasets.Version("1.1.0")`. Revizia Git fixează exact fișierele.|
|[Salton și Buckley, 1988](https://www.sciencedirect.com/science/article/pii/0306457388900210) și [scikit-learn 1.6](https://scikit-learn.org/1.6/modules/feature_extraction.html#tfidf-term-weighting)|Separă principiul ponderării de convenția concretă cu smoothing. Verifică `norm=None` în NB 6.|
|[Mihalcea și Tarau, 2004](https://aclanthology.org/W04-3252/)|Verifică random walk și formarea frazelor. Împărțirea la √lungime este alegerea proiectului.|
|[Campos și colaboratorii, 2020](https://www.sciencedirect.com/science/article/pii/S0020025519308588)|Identifică trăsăturile locale YAKE. Confruntă formula cu versiunea instalată de la pasul 5.|
|[Reimers și Gurevych, 2019](https://aclanthology.org/D19-1410/), [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), [evaluator](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2)|Verifică diferența dintre arhitectură și checkpoint. Compară fiecare SHA din NB 2 cu `revision.json` și configurația locală.|
|[KeyBERT, implementarea de referință](https://github.com/MaartenGr/KeyBERT)|Caută cosine și MMR. Este o sursă software. Compară regulile proprii de candidați și ordinea selecției.|
|[Kong și colaboratorii, ACL 2023, PromptRank](https://aclanthology.org/2023.acl-long.545/)|Citește abstractul, seturile de date și tabelele. Autorii compară prompt-based ranking cu MDERank și alte baseline-uri. Valorile relative ale autorilor nu sunt rezultate ale acestui notebook.|

Pentru orice pretenție de „cel mai bun”, verifică dacă splitul, adnotările, filtrarea present, stemming, k, macro/micro și resursele de antrenare coincid. **KeyBERT conduce între cele patru sisteme testate aici.** Acest experiment nu stabilește un record global. O singură referință din 2023 oferă context limitat pentru 2023–2026. Absența unei căutări sistematice actualizate trebuie declarată.

## 14. Diferențe și limite față de cerințele inițiale

|Observație verificabilă|Unde verifici și cum o interpretezi|
|---|---|
|Versiunea distribuției este documentată prin commit, fără numărul loaderului în auditul inițial.|NB 2 și `.\AUDIT.md` comparate cu `inspec.py`. Adaugă în notițele tale 1.1.0 și SHA-ul, fără a edita proiectul.|
|Ordinea etapelor nu coincide complet cu brief-ul.|NB 2 validează structura înainte de fit, însă controlul complet de duplicate și overlap din NB 12 vine după test. Verificarea de la pasul 1 îl face anticipat. Nu am găsit duplicate de ID sau text normalizat.|
|Verificarea sursei nu este automată la fiecare rulare.|NB 2 acceptă fișiere locale deja existente. Hash-ul folosit pentru cache-ul vectorilor identifică intrarea, fără să garanteze integritatea fișierului model ori versiunea bibliotecilor.|
|Separarea normalizării nu este absolută.|NB 4 și 6 folosesc Porter și la deduplicarea în ranking, inclusiv înainte de selecții MMR ulterioare. `unique` deduplică prin parcurgere inversă. Pentru duplicate intercalate, ordinea referințelor distincte poate diferi de prima apariție. Seturile exacte rămân aceleași.|
|Comparația de preprocessing este restrânsă.|NB 10 izolează stopwords la margini doar la TF-IDF. Casing, punctuația și stemming sunt explicate, fără ablații individuale. Cerința de configurații selectate este acoperită parțial ca profunzime.|
|KeyBERT este reimplementat și TextRank are o formulă proprie.|NB 6. Ambele sunt alegeri permise de brief. Nu confunda implementările cu replici identice ale bibliotecilor sau articolelor.|
|Metricile semantice sunt limitate la un scor continuu la 10, pe toate referințele.|NB 14. Nu sunt raportate semantic precision/recall/F1 sau semantic present-only. Niciun prag nu a fost selectat. Cerința de prag era condiționată. Evaluarea exactă include ambele scope-uri.|
|Rezultatele privind timpul sunt hibride.|NB 6 și 10, `efficiency.csv`. `seconds` reintroduce durata veche de encoding, iar `wall` măsoară apelul curent. Timpii de fit, încărcare și selecție nu intră în totalul pe metodă. Backends și sarcina CPU pot schimba rezultatele.|
|Predicțiile de validation nu sunt exportate.|NB 8 salvează mediile. Poți verifica alegerea maximului din tabel, dar pentru a reconstrui fiecare scor dev ai nevoie de o rerulare. `frozen.json` este o înregistrare, nu o barieră tehnică împotriva modificării memoriei.|
|Analiza calitativă este ilustrativă.|NB 20 analizează primele două exemple. `review` oferă sugestii de similaritate. Nu există validare umană extinsă.|
|Literatura recentă și reproducibilitatea au limite.|`.\AUDIT.md` citează PromptRank din 2023, fără acoperire amplă a anilor ulteriori. `.\requirements.txt` fixează dependențele directe, fără lock complet. Rularea documentată cu cache nu testează descărcarea de la zero.|
|Structura vizibilă respectă proiectul, dar cache-ul conține și fișiere de lucru.|Inspectează `Get-ChildItem .\cache -File`. Scripturile, logurile și notebookurile intermediare sunt auxiliare. Folosește notebookul din rădăcină ca sursă finală. Nu executa scripturile auxiliare pentru aceste controale.|

**Ce a fost verificat la redactare.** Am citit notebookul și artefactele locale, am refăcut metricile exacte din predicții, DF și rankingul TF-IDF, verificările punctuale pentru celelalte metode, grupurile și comparațiile statistice. Nu am rulat din nou antrenarea sau întregul notebook și nu am înlocuit datele locale. Pașii de download comparativ și replay în TEMP sunt instrucțiuni pentru verificarea ta independentă.

## Checklist final

- [ ] 0. Sunt în folderul corect, am verificat Python, pachetele și inventarul.
- [ ] 1. Am comparat sursa, versiunea, SHA-256, cele trei splituri, ID-urile și lipsurile.
- [ ] 2. Am reconstituit candidații, normalizarea și referințele prezente/absente.
- [ ] 3. Am calculat pe hârtie un exemplu și am confruntat 26.919 rânduri și 54 de medii.
- [ ] 4. Am confirmat DF=10, vocabularul de 64.315, 687 potriviri accesibile și 275 hit-uri TF-IDF.
- [ ] 5. Am refăcut costul YAKE și am confirmat ordinea crescătoare.
- [ ] 6. Am verificat muchiile, PageRank și scorul frazei TextRank.
- [ ] 7. Am refăcut primul cosine și următoarea selecție MMR.
- [ ] 8. Am verificat identificatorul evaluatorului, asocierea one-to-one și redundanța.
- [ ] 9A. Am verificat aceleași documente și exemplele reale.
- [ ] 9B. Am verificat k=5, 10 și 15.
- [ ] 9C. Am verificat cele 18 configurații, freeze și absența testului din selecție.
- [ ] 9D. Am comparat MiniLM și MPNet, separând costul estimat de wall time.
- [ ] 9E. Am verificat cele trei ablații și duplicarea controlată MMR30.
- [ ] 9F. Am reconstruit pragurile și cele opt grupe.
- [ ] 10G. Am refăcut Wilcoxon, Holm, efectele și bootstrap.
- [ ] 11. Am confruntat cele șase PNG cu datele, exemplele și demo-ul.
- [ ] 12. Am separat verificarea statică de replay și am consemnat dacă am testat warm sau cold.
- [ ] 13. Am verificat sursele și limitele afirmațiilor state-of-the-art.
- [ ] 14. Am separat neconcordanțele de implementare de limitele metodologice.

**Locația ghidului** — `.\MANUAL_VERIFICATION.md`

