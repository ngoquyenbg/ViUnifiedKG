"""Analysis of the LLM and the hybrid model on n2c2 2010. F1 per condition, pairs whose label changes, pair groups
by entity linking, and a comparison of hybrid models at the same threshold (0.69 and 0.81) with a bootstrap over
sentences, which separates the gain from better LLM labels from the gain from routing more pairs. Examples are
written to the file given as first argument.

  python hybrid_same_threshold.py <examples.json>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, sys, random
from collections import Counter, defaultdict
from pathlib import Path
RE = Path(f'{PROJECT_ROOT}/experiments/n2c2/re'); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 're'))
import re_llm_qwen_kg as Q
M = Q.M
H = RE / 'llm_kg'; CK = RE / 'checkpoints_vi'
def llm(c):
    d = {}
    for l in open(H / f're_qwen_{c}.jsonl'):
        r = json.loads(l)
        for k, p in zip(r['idx'], r['pred']): d[k] = p
    return d
items = Q.build_items('relation')
L = {c: llm(c) for c in ('none', 'identity', 'relation')}
gold = [g for _, g, _ in items]
def prf(ps):
    tp = sum(p == g != 'no_relation' for g, p in zip(gold, ps)); fp = sum(p != 'no_relation' and p != g for g, p in zip(gold, ps))
    fn = sum(g != 'no_relation' and p != g for g, p in zip(gold, ps)); return round(100*tp/(tp+fp),2), round(100*tp/(tp+fn),2), round(200*tp/(2*tp+fp+fn),2)
out = {c: prf([L[c][i] for i in range(len(gold))]) for c in L}
print('PRF', out)
for b in ('identity', 'relation'):
    c = Counter()
    for i, g in enumerate(gold):
        x, y = L['none'][i] == g, L[b][i] == g
        if x != y: c[('sai->dung' if y else 'dung->sai') + ('|am' if g == 'no_relation' else '|duong')] += 1
    print(b, dict(c))
for b in ('identity',):
    grp = defaultdict(lambda: [[], []])
    for (k, g, it) in items:
        key = 'noi2' if it.get('e1_concept') and it.get('e2_concept') else 'thieu'
        grp[key][0].append(g); grp[key][1].append(k)
    for key, (gs, ks) in grp.items():
        def f(c):
            ps = [L[c][k] for k in ks]
            tp = sum(p == g != 'no_relation' for g, p in zip(gs, ps)); fp = sum(p != 'no_relation' and p != g for g, p in zip(gs, ps))
            fn = sum(g != 'no_relation' and p != g for g, p in zip(gs, ps)); return round(200*tp/(2*tp+fp+fn),2)
        print('nhom', key, len(ks), {c: f(c) for c in L})
cnt = Counter(); exs = []
for (k, g, it) in items:
    if it['e1_type'] == 'Problem' and it['e2_type'] == 'Problem' and it.get('kg_relations'):
        direct = any(x.startswith('E1 -') and x.endswith('-> E2') and x.count('->') == 1 or (x.endswith('<- E2') and x.count(' ') == 3) for x in it['kg_relations'])
        key = ('direct' if direct else 'path') + '|' + g
        cnt[key + '|n'] += 1
        for c in L: cnt[key + f'|{c}_PIP'] += L[c][k] == 'PIP'
        if direct and g == 'no_relation': exs.append({'k': k, **{c: L[c][k] for c in L}, **it})
print(json.dumps(dict(sorted(cnt.items())), ensure_ascii=False, indent=0))
random.Random(3).shuffle(exs)
json.dump(exs[:40], open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
exv = M.load_examples_vi(Q.TEST_VI, Q.TEST_EN, Counter()); sid = [e['sent_id'] for e in exv]
sents = sorted(set(sid))
for tau in (0.69, 0.81):
    per = {c: defaultdict(lambda: [0,0,0]) for c in L}
    for sd in (42, 7, 123):
        sup = [json.loads(l) for l in open(CK / f'phobert_nokg_mean_s{sd}_test_preds.jsonl')]
        for c in L:
            for i, x in enumerate(sup):
                p = L[c][i] if max(x['probs']) < tau else x['pred']; g = gold[i]
                v = (int(p == g != 'no_relation'), int(p != 'no_relation' and p != g), int(g != 'no_relation' and p != g))
                for j in range(3): per[c][sid[i]][j] += v[j]
    f = lambda c, S: (lambda t: 200*t[0]/(2*t[0]+t[1]+t[2]))([sum(per[c][s][j] for s in S) for j in range(3)])
    rng = random.Random(0)
    for a in ('identity', 'relation'):
        le = 0
        for _ in range(1000):
            S = [rng.choice(sents) for _ in sents]; le += f(a, S) - f('none', S) <= 0
        print('tau', tau, a, '- none', round(f(a, sents) - f('none', sents), 2), 'p', le/1000)
