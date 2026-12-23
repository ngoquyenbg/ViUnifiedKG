#!/usr/bin/env python3
"""String-matching baseline for EL on ViMedNER: the first node whose Vietnamese term matches the mention exactly
(case-insensitive). Writes outputs/data/el_vimedner_strmatch.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from collections import defaultdict
KG = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
t2c = defaultdict(list)
for l in open(KG + '/nodes.jsonl', encoding='utf-8'):
    d = json.loads(l)
    for t in d.get('vi_terms') or []:
        k = t.strip().lower()
        if k: t2c[k].append(d.get('cui') or '')
n = ok = hit = 0
for l in open(f'{PROJECT_ROOT}/experiments/vimedner/EL_test.jsonl', encoding='utf-8'):
    for e in json.loads(l)['entities']:
        n += 1; c = t2c.get(e['vi_term'].strip().lower(), [])
        hit += bool(c); ok += bool(c) and c[0] == e['cui']
r = {'n': n, 'acc': round(100 * ok / n, 2), 'with string match %': round(100 * hit / n, 2)}
print(r); json.dump(r, open(f'{PROJECT_ROOT}/outputs/data/el_vimedner_strmatch.json', 'w'), ensure_ascii=False)
