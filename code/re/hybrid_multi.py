#!/usr/bin/env python3
"""Hybrid model on n2c2 2018, BC5CDR and DDI. The joint model without the KG (seed 42, last epoch, RE with gold
entities) is combined with the LLM. tau is selected on the development set, with a paired bootstrap over documents.
Writes llm_kg/hybrid_multi.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

H = Path(PROJECT_ROOT, 'experiments/n2c2/re/llm_kg')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re_llm_qwen_multi as Z

JR = Z.JD / 'runs'
CONDS = ('none', 'identity', 'relation')


def cnt(g, p):
    return (int(g == p and g != 'no_relation'), int(p != 'no_relation' and p != g), int(g != 'no_relation' and p != g))


def f1(c):
    return 200 * c[0] / max(1, 2 * c[0] + c[1] + c[2])


def tot(gold, pred):
    c = [0, 0, 0]
    for g, p in zip(gold, pred):
        for j, v in enumerate(cnt(g, p)):
            c[j] += v
    return c


def keys(ds, split):
    return [((ri, a, b), g) for (ri, a, b), g, _, _ in Z.build(ds, 'none', split)]


def llm(tag, cond, split, n):
    p = H / (f're_qwen_{tag}_{cond}.jsonl' if split == 'test' else f're_qwen_{tag}_{cond}_{split}.jsonl')
    out = [None] * n
    for l in open(p):
        r = json.loads(l)
        for j, (pr, v) in enumerate(zip(r['pred'], r['valid'])):
            out[r['batch'] * Z.Q.BATCH + j] = pr if v else 'no_relation'
    assert None not in out, (p, out.count(None))
    return out


def joint(tag, split, ks):
    rows = [json.loads(l) for l in open(JR / f'{tag}_nokgprob_s42_{split}_preds_last.jsonl')]
    m = {}
    for ri, r in enumerate(rows):
        gold = {(tuple(a), tuple(b)): y for a, b, y in r['gold_rels']}
        for a, b, y, pr in r['oracle_probs']:
            m[(ri, tuple(a), tuple(b))] = (y, pr, gold.get((tuple(a), tuple(b)), 'no_relation'))
    miss = sum(k not in m for k, _ in ks)
    print(f'  {tag} {split}: {miss}/{len(ks)} pairs exceed max_span of the joint model', flush=True)
    return [m[k] if k in m else ('no_relation', 1.0, g) for k, g in ks]


res = {}
for ds, tag in Z.DS.items():
    try:
        kd, kt = keys(ds, 'dev'), keys(ds, 'test')
        jd, jt = joint(tag, 'dev', kd), joint(tag, 'test', kt)
        L = {c: (llm(tag, c, 'dev', len(kd)), llm(tag, c, 'test', len(kt))) for c in CONDS}
        assert all(x[2] == g for x, (_, g) in zip(jt, kt)), 'gold labels differ between the joint model and the Qwen data'
    except (FileNotFoundError, AssertionError, KeyError) as e:
        print(ds, 'missing data:', e); continue
    gd, gt = [x[2] for x in jd], [x[2] for x in jt]
    docs = [d for _, _, d, _ in Z.build(ds, 'none', 'test')]
    taus = [round(0.40 + 0.01 * k, 2) for k in range(60)]
    r = {'dev': {'joint': round(f1(tot(gd, [x[0] for x in jd])), 2)}, 'test': {'joint': round(f1(tot(gt, [x[0] for x in jt])), 2)}}
    preds = {'joint': [x[0] for x in jt]}
    for c in CONDS:
        Ld, Lt = L[c]
        sc = {t: f1(tot(gd, [Ld[i] if jd[i][1] < t else jd[i][0] for i in range(len(jd))])) for t in taus}
        t = max(taus, key=lambda x: (sc[x], -x))
        preds[c] = [Lt[i] if jt[i][1] < t else jt[i][0] for i in range(len(jt))]
        r['dev'][c] = {'tau': t, 'f1_lai': round(sc[t], 2), 'f1_llm': round(f1(tot(gd, Ld)), 2)}
        r['test'][c] = {'f1_lai': round(f1(tot(gt, preds[c])), 2), 'f1_llm': round(f1(tot(gt, Lt)), 2),
                        'ti_le_chuyen_LLM': round(sum(x[1] < t for x in jt) / len(jt), 3)}
    by = {k: defaultdict(lambda: [0, 0, 0]) for k in preds}
    for k, p in preds.items():
        for i, (g, q) in enumerate(zip(gt, p)):
            for j, v in enumerate(cnt(g, q)):
                by[k][docs[i]][j] += v
    D = sorted(by['joint']); rng = random.Random(0); boot = {}
    for a, b in (('identity', 'none'), ('relation', 'none'), ('relation', 'identity'), ('none', 'joint'), ('identity', 'joint')):
        le = 0
        for _ in range(1000):
            s = [rng.choice(D) for _ in D]
            le += f1([sum(by[a][d][j] for d in s) for j in range(3)]) - f1([sum(by[b][d][j] for d in s) for j in range(3)]) <= 0
        fa = f1([sum(by[a][d][j] for d in D) for j in range(3)]); fb = f1([sum(by[b][d][j] for d in D) for j in range(3)])
        boot[f'{a} - {b}'] = {'delta': round(fa - fb, 2), 'p': le / 1000}
    r['bootstrap'] = boot
    res[ds] = r
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(H / 'hybrid_multi.json', 'w'), ensure_ascii=False, indent=1)
