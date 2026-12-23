"""Two non-learned baselines for RE with gold entities. One predicts a relation for every candidate pair, the other
links each reason or adverse event to the nearest drug.

  python trivial_baselines.py <file.jsonl>
"""
import json
from collections import Counter
def f1(tp, fp, fn):
    p = tp/max(1,tp+fp); r = tp/max(1,tp+fn); return 2*p*r/max(1e-9,p+r)*100
def run(path, src_types, drug='Drug'):
    st = Counter(); gold_all=set(); allp=set(); near=set(); nearR=set()
    for l in open(path):
        x = json.loads(l); E = {e['id']: e for e in x['entities']}
        gold = set()
        for r in x['relations']:
            a, b = E[r['subject_id']], E[r['object_id']]
            s, d = (a, b) if a['label'] != drug else (b, a)
            if s['label'] in src_types: gold.add((x['id'], s['id'], d['id']))
        gold_all |= gold
        drugs = [e for e in E.values() if e['label'] == drug]
        for s in E.values():
            if s['label'] not in src_types: continue
            st['src'] += 1
            for d in drugs:
                allp.add((x['id'], s['id'], d['id']))
            if drugs:
                dist = lambda d: min(abs(d['vi_start_token_idx']-s['vi_end_token_idx']), abs(s['vi_start_token_idx']-d['vi_end_token_idx']))
                n = min(drugs, key=dist); near.add((x['id'], s['id'], n['id']))
    tp = len(allp & gold_all)
    print(f'{path}: candidate pairs {len(allp)}, positive {len(gold_all)} ({len(gold_all) / len(allp) * 100:.1f}%), gold outside candidates {len(gold_all - allp)}')
    print(f'  "every pair is related": F1 {f1(tp, len(allp) - tp, len(gold_all) - tp):.2f}')
    tp = len(near & gold_all)
    print(f'  "link to the NEAREST drug": F1 {f1(tp, len(near) - tp, len(gold_all) - tp):.2f}')


if __name__ == '__main__':
    import sys
    p = sys.argv[1]
    run(p, {'Reason', 'ADE'})
    for t in ['Reason', 'ADE']:
        print(' --', t); run(p, {t})
