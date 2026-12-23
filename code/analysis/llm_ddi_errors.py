"""Error analysis of zero-shot RE with the LLM on DDI: precision, recall and the number of pairs without an
interaction that are predicted as interactions, then these false positives grouped by sentence.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, sys, random
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 're'))
import re_llm_qwen_multi as Z
items = Z.build('ddi', 'none', 'test')
P = {}
for l in open(Z.OUT / 're_qwen_ddi_none.jsonl'):
    r = json.loads(l)
    for j, (p, v) in enumerate(zip(r['pred'], r['valid'])): P[r['batch'] * 20 + j] = p if v else 'no_relation'
fp = [(i, it) for i, (_, g, _, it) in enumerate(items) if g == 'no_relation' and P[i] != 'no_relation']
gold = [g for _, g, _, _ in items]
n_tp = sum(P[i] == g != 'no_relation' for i, g in enumerate(gold))
n_fp = sum(P[i] != 'no_relation' and P[i] != g for i, g in enumerate(gold))
n_fn = sum(g != 'no_relation' and P[i] != g for i, g in enumerate(gold))
print(f'precision {100 * n_tp / (n_tp + n_fp):.1f} | recall {100 * n_tp / (n_tp + n_fn):.1f} | '
      f'negative pairs predicted as interactions {len(fp)} | positive pairs {sum(g != "no_relation" for g in gold)}')
from collections import defaultdict
bys = defaultdict(list)
for i, it in fp:
    s = it['sentence'].replace('[E1] ', '').replace(' [/E1]', '').replace('[E2] ', '').replace(' [/E2]', '')
    bys[s].append((it['sentence'], P[i]))
tp = defaultdict(list)
for i, (_, g, _, it) in enumerate(items):
    if g != 'no_relation':
        s = it['sentence'].replace('[E1] ', '').replace(' [/E1]', '').replace('[E2] ', '').replace(' [/E2]', '')
        tp[s].append((it['sentence'], g, P[i]))
c = sorted(bys, key=lambda s: -len(bys[s]))
for s in c[:40]:
    if len(s) < 330 and tp.get(s):
        print(len(bys[s]), 'FP;', len(tp[s]), 'positive gold'); print('  ', s); print('   gold:', [(x[0][x[0].find('[E1]'):x[0].find('[/E1]')+5] + ' ~ ' + x[0][x[0].find('[E2]'):x[0].find('[/E2]')+5], x[1], x[2]) for x in tp[s]][:4]); print('   FP:', [(x[0][x[0].find('[E1]'):x[0].find('[/E1]')+5] + ' ~ ' + x[0][x[0].find('[E2]'):x[0].find('[/E2]')+5], x[1]) for x in bys[s]][:5]); print()
