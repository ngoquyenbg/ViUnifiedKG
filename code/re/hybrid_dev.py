#!/usr/bin/env python3
"""Hybrid model on n2c2 2010. Pairs for which the maximum probability of the supervised model without the KG is
below the threshold tau receive the label of the LLM. tau is selected on the development set separately for each LLM
condition and applied unchanged to the test set with the 3 seeds of the supervised model. Paired bootstrap over
sentences. Writes llm_kg/hybrid_report.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import importlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

H = Path(PROJECT_ROOT, 'experiments/n2c2/re/llm_kg')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = importlib.import_module('train_vi_bert_path_gnn_attnpool')
CK = H.parent / 'checkpoints_vi'
CONDS = ('none', 'identity', 'relation')


def llm(cond, split):
    d = {}
    for l in open(H / (f're_qwen_{cond}.jsonl' if split == 'test' else f're_qwen_{cond}_dev.jsonl')):
        r = json.loads(l)
        for k, p in zip(r['idx'], r['pred']):
            d[k] = p
    return d


def counts(g, p):
    tp = int(p == g and g != 'no_relation'); fp = int(p != 'no_relation' and p != g); fn = int(g != 'no_relation' and p != g)
    return tp, fp, fn


def f1(c):
    return 200 * c[0] / max(1, 2 * c[0] + c[1] + c[2])


def hybrid(sup, L, tau):
    return [L[i] if max(x['probs']) < tau else x['pred'] for i, x in enumerate(sup)]


def total(gold, pred):
    c = [0, 0, 0]
    for g, p in zip(gold, pred):
        for j, v in enumerate(counts(g, p)):
            c[j] += v
    return c


dev_sup = [json.loads(l) for l in open(CK / 'phobert_nokg_mean_s42_dev_preds.jsonl')]
dev_gold = [x['gold'] for x in dev_sup]
taus = [round(0.40 + 0.01 * k, 2) for k in range(60)]
rep = {'dev': {}, 'test': {}}
best = {}
for c in CONDS:
    L = llm(c, 'dev')
    assert len(L) == len(dev_sup)
    sc = {t: f1(total(dev_gold, hybrid(dev_sup, L, t))) for t in taus}
    t_best = max(taus, key=lambda t: (sc[t], -t))
    best[c] = t_best
    rep['dev'][c] = {'tau': t_best, 'dev_f1_lai': round(sc[t_best], 2), 'dev_f1_llm': round(f1(total(dev_gold, [L[i] for i in range(len(dev_sup))])), 2)}
rep['dev']['phobert_s42'] = round(f1(total(dev_gold, [x['pred'] for x in dev_sup])), 2)

exs = M.load_examples_vi(M.BASE_DIR / 'n2c2_2010_test_vi_fixed_nogloss_wseg.jsonl', M.BASE_DIR / 'n2c2_2010_test_en.jsonl', Counter())
sid = [e['sent_id'] for e in exs]
per_sent = {c: defaultdict(lambda: [0, 0, 0]) for c in CONDS + ('phobert',)}
for c in CONDS + ('phobert',):
    rep['test'][c] = []
for sd in (42, 7, 123):
    sup = [json.loads(l) for l in open(CK / f'phobert_nokg_mean_s{sd}_test_preds.jsonl')]
    gold = [x['gold'] for x in sup]
    preds = {'phobert': [x['pred'] for x in sup]}
    for c in CONDS:
        preds[c] = hybrid(sup, llm(c, 'test'), best[c])
    for c, p in preds.items():
        rep['test'][c].append(round(f1(total(gold, p)), 2))
        for i, (g, q) in enumerate(zip(gold, p)):
            a = per_sent[c][sid[i]]
            for j, v in enumerate(counts(g, q)):
                a[j] += v
for c in list(rep['test']):
    v = rep['test'][c]; rep['test'][c] = {'per seed': v, 'TB': round(sum(v) / len(v), 2)}
sents = sorted(per_sent['phobert'])
rng = random.Random(0)
rep['bootstrap'] = {}
for a, b in (('relation', 'none'), ('identity', 'none'), ('relation', 'identity'), ('relation', 'phobert'), ('none', 'phobert')):
    le = 0
    for _ in range(1000):
        smp = [rng.choice(sents) for _ in sents]
        fa = f1([sum(per_sent[a][s][j] for s in smp) for j in range(3)])
        fb = f1([sum(per_sent[b][s][j] for s in smp) for j in range(3)])
        le += fa - fb <= 0
    rep['bootstrap'][f'lai+{a} - lai+{b}' if b != 'phobert' else f'lai+{a} - phobert'] = {
        'delta': round(rep['test'][a]['TB'] - rep['test'][b]['TB'], 2), 'p': le / 1000}
json.dump(rep, open(H / 'hybrid_report.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1))
