import json,csv,statistics
from pathlib import Path as P
load=lambda f:json.loads(P(f+'.json').read_bytes())
data=load('pilot_predictions')
scores=list(csv.DictReader(open('pilot_scores.csv')))
print('truncated',sum(r['truncated'] for r in data))
for name in ['native','shared']:
    print(name,sum(len(r[name]['items']) for r in data),sum(len(r[name]['lost']) for r in data))
    for label in ('dynamic','single','uniform'):
        rows=[x for x in scores if x['method']==label and x['pool']==name and x['scope']=='all' and x['k']=='10']
        assert len(rows)==11
        print(label,[round(statistics.mean(float(r[k]) for r in rows),5) for k in ('P','R','F1','AP','RR','nDCG','similarity','redundancy','F10.6','F10.7','F10.8','coverage','oracle')],max(r[name]['errors'][label]['max_relative'] for r in data))
print('phases',[(k,sum(r[k] for r in data)) for k in ['pos_seconds','candidate_seconds','tokenization','inference','verified_seconds']])
print('max error',max(v['max_abs'] for r in data for name in ('native','shared') for v in r[name]['errors'].values()))
print('shapes',[r['shape'][-1] for r in data])
for mode in ('one','pilot'):
    print(mode,[load(stage+'_'+mode)['seconds'] for stage in ['pos','bert','score']])
with open('PILOT_RESULTS.csv','w',newline='',encoding='utf8') as f:
    writer=None
    for r in data:
        for x in scores:
            if x['id']!=r['id']: continue
            pool=r[x['pool']]
            x.update(tokens=len(r['offsets']),truncated=r['truncated'],occurrences=len(pool['items']),excluded=len(pool['lost']),
                     **{k:r[k] for k in ('pos_seconds','candidate_seconds','tokenization','inference','verified_seconds')},
                     rank_seconds=pool['rank_seconds'],**pool['errors'][x['method']],
                     top15=json.dumps([s for s,_ in pool['results'][x['method']]['ranking'][:15]]))
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=x)
                writer.writeheader()
            writer.writerow(x)
