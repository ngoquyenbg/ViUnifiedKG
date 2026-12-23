"""NER and end-to-end RE of the joint model by graph match status (dose-response table). Recall and precision of
entities that match a graph term and of entities that do not, and end-to-end relation recall by the number of
matched entities, without and with the KG, over three seeds. Also collects examples.

  python joint_dose.py <out.json>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
RE = Path(f'{PROJECT_ROOT}/experiments/n2c2/re'); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 're'))
import re_llm_qwen_multi as Z
J = Z.J; JR = Z.JD / 'runs'
ARMS = ('nokg', 'kgemb', 'kg'); SEEDS = (42, 7, 123)
out = {}; exs = {}
for ds, tag in Z.DS.items():
    raw = J.set_schema(ds, 0, 10); recs = J.load(raw['test']); J.KG(recs, 12)
    P = {(a, s): [json.loads(l) for l in open(JR / f'{tag}_{a}_s{s}_test_preds_last.jsonl')] for a in ARMS for s in SEEDS}
    assert all(len(v) == len(recs) for v in P.values())
    assert all(P[('nokg', 42)][i]['words'] == recs[i]['words'] for i in range(len(recs)))
    st = defaultdict(lambda: [0, 0])
    sp = defaultdict(lambda: [0, 0])
    rel = defaultdict(lambda: [0, 0])
    gain = Counter(); E = []
    for i, r in enumerate(recs):
        kg = r['kg']
        for (a, s), rows in P.items():
            row = rows[i]; gold = {tuple(e) for e in row['gold_ents']}; pred = {tuple(e) for e in row['pred_ents']}
            for e in gold:
                g = 'khop_KG' if (e[0], e[1]) in kg else 'khong'
                st[(a, g)][0] += e in pred; st[(a, g)][1] += 1
            for e in pred:
                g = 'khop_KG' if (e[0], e[1]) in kg else 'khong'
                sp[(a, g)][0] += e in gold; sp[(a, g)][1] += 1
            gp = {(tuple(x), tuple(y), l) for x, y, l in row['gold_rels']}; pp = {(tuple(x), tuple(y), l) for x, y, l in row['pred_rels']}
            for x, y, l in gp:
                n = ((x[0], x[1]) in kg) + ((y[0], y[1]) in kg)
                rel[(a, n)][0] += (x, y, l) in pp; rel[(a, n)][1] += 1
        for x, y, l in P[('nokg', 42)][i]['gold_rels']:
            t = (tuple(x), tuple(y), l)
            hk = sum(t in {(tuple(a), tuple(b), c) for a, b, c in P[('kg', s)][i]['pred_rels']} for s in SEEDS)
            hn = sum(t in {(tuple(a), tuple(b), c) for a, b, c in P[('nokg', s)][i]['pred_rels']} for s in SEEDS)
            if hk >= 2 and hn <= 1:
                miss = [e for e in (tuple(x), tuple(y)) if sum(e in {tuple(z) for z in P[('nokg', s)][i]['pred_ents']} for s in SEEDS) <= 1]
                wrongpred = [tuple(z) for z in P[('nokg', 42)][i]['pred_ents'] if tuple(z) not in {tuple(q) for q in P[('nokg', 42)][i]['gold_ents']}]
                E.append({'words': ' '.join(r['words']), 'rel': [' '.join(r['words'][x[0]:x[1]+1]), x[2], l, ' '.join(r['words'][y[0]:y[1]+1]), y[2]],
                          'kg_hits': hk, 'nokg_hits': hn, 'nokg_missed_ents': [(' '.join(r['words'][e[0]:e[1]+1]), e[2], (e[0], e[1]) in kg) for e in miss],
                          'nokg42_wrong_pred_ents': [(' '.join(r['words'][e[0]:e[1]+1]), e[2]) for e in wrongpred][:6]})
    f = lambda d: {f'{a}|{g}': (round(100 * v[0] / max(1, v[1]), 2), v[1] // 3) for (a, g), v in sorted(d.items())}
    out[ds] = {'recall_thuc_the': f(st), 'precision_thuc_the': f(sp), 'recall_quan_he_dau_cuoi_theo_so_thuc_the_khop': f(rel)}
    exs[ds] = E
    print(ds, json.dumps(out[ds], ensure_ascii=False, indent=0), 'so vi du', len(E), flush=True)
json.dump({'stats': out, 'examples': exs}, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
