#!/usr/bin/env python3
"""Analysis of the LLM controls. (1) RE on n2c2 2010 with none / placebo / identity / relation, including F1, a
bootstrap over sentences and F1 by the number of entities of the pair linked to the graph (0/1/2). (2) EL on
ViMedNER, reranking with candidate names only versus the full KG description. Writes llm_kg/controls.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

H = Path(PROJECT_ROOT, 'experiments/n2c2/re/llm_kg')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 're'))
import re_llm_qwen_kg as Q

M = Q.M
res = {}


def llm(c):
    d = {}
    for l in open(H / f're_qwen_{c}.jsonl'):
        r = json.loads(l)
        for k, p in zip(r['idx'], r['pred']):
            d[k] = p
    return d


CONDS = ('none', 'placebo', 'identity', 'relation')
L = {c: llm(c) for c in CONDS}
items = Q.build_items('identity')
gold = [g for _, g, _ in items]
assert all(len(L[c]) == len(gold) for c in CONDS), {c: len(L[c]) for c in CONDS}
nlink = [bool(it.get('e1_concept')) + bool(it.get('e2_concept')) for _, _, it in items]


def cnt(g, p):
    return (int(p == g != 'no_relation'), int(p != 'no_relation' and p != g), int(g != 'no_relation' and p != g))


def f1(c):
    return 200 * c[0] / max(1, 2 * c[0] + c[1] + c[2])


def tot(ids, c):
    t = [0, 0, 0]
    for i in ids:
        for j, v in enumerate(cnt(gold[i], L[c][i])):
            t[j] += v
    return t


allid = range(len(gold))
res['re_f1'] = {c: round(f1(tot(allid, c)), 2) for c in CONDS}
res['re_f1_theo_so_thuc_the_lien_ket'] = {n: {c: round(f1(tot([i for i in allid if nlink[i] == n], c)), 2) for c in CONDS}
                                          for n in (0, 1, 2)}
exv = M.load_examples_vi(Q.TEST_VI, Q.TEST_EN, Counter()); sid = [e['sent_id'] for e in exv]
per = {c: defaultdict(lambda: [0, 0, 0]) for c in CONDS}
for c in CONDS:
    for i in allid:
        for j, v in enumerate(cnt(gold[i], L[c][i])):
            per[c][sid[i]][j] += v
S = sorted(per['none']); rng = random.Random(0); boot = {}
fs = lambda c, ss: f1([sum(per[c][s][j] for s in ss) for j in range(3)])
samples = [[rng.choice(S) for _ in S] for _ in range(1000)]
for a, b in (('placebo', 'none'), ('identity', 'placebo'), ('relation', 'placebo'), ('identity', 'none')):
    le = sum(fs(a, ss) - fs(b, ss) <= 0 for ss in samples)
    boot[f'{a} - {b}'] = {'delta': round(fs(a, S) - fs(b, S), 2), 'p': le / 1000}
res['re_bootstrap_theo_cau'] = boot

EL = Path(f'{PROJECT_ROOT}/experiments/el')
if (EL / 'vimedner_llm_namesonly.jsonl').exists():
    R = [json.loads(l) for l in open(EL / 'vimedner_llm_namesonly.jsonl')]
    n = len(R)
    acc = lambda k: round(100 * sum(r[k] == r['gold'] for r in R) / n, 2)
    fl = Counter((r['full_llm_pred'] == r['gold'], r['llm_pred'] == r['gold']) for r in R)
    res['el'] = {'n': n, 'acc_bi_encoder': acc('argmax_pred'), 'acc_ten': acc('llm_pred'), 'acc_mo_ta_day_du': acc('full_llm_pred'),
                 'day_du_dung_ten_sai': fl[(True, False)], 'ten_dung_day_du_sai': fl[(False, True)]}
    rng = random.Random(0); d = [int(r['full_llm_pred'] == r['gold']) - int(r['llm_pred'] == r['gold']) for r in R]
    le = 0
    for _ in range(1000):
        sm = sum(d[rng.randrange(n)] for _ in range(n))
        le += sm <= 0
    res['el']['p_day_du_hon_ten'] = le / 1000
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(H / 'controls.json', 'w'), ensure_ascii=False, indent=1)
