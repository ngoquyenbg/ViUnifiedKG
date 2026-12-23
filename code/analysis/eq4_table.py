"""Numbers for the generality table (EQ4). Joint model without and with the KG on the translated datasets, mean over
3 seeds at the last epoch, difference, number of seeds in the same direction and paired bootstrap over documents.
BC5CDR: RE with gold entities and end-to-end RE are scored at the concept level. The arms kg (both channels),
kgemb (identity channel only) and kgfam (relational channel only) give both the EQ4 table and the channel
ablation table. Writes outputs/eq4_table.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, random, glob, statistics as S, sys
from collections import defaultdict
V3 = f'{PROJECT_ROOT}/experiments'; R = f'{V3}/n2c2/joint/runs'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'datasets', 'bc5cdr'))
from eval_cid import meshes
f = lambda tp, p, g: 2 * tp / max(1, p + g) * 100

def mention_counts(x):
    P = {tuple(e) for e in x['pred_ents']}; G = {tuple(e) for e in x['gold_ents']}
    gr = {(tuple(a), tuple(b), y) for a, b, y in x['gold_rels']}
    pe = {(tuple(a), tuple(b), y) for a, b, y in x['pred_rels']}; po = {(tuple(a), tuple(b), y) for a, b, y in x['oracle_rels']}
    return [len(P & G), len(P), len(G), len(po & gr), len(po), len(gr), len(pe & gr), len(pe)]
F = lambda c: (f(c[0], c[1], c[2]), f(c[3], c[4], c[5]), f(c[6], c[7], c[5]))

def per_doc(path, docs, bc=None):
    d = defaultdict(lambda: [0] * 8)
    rows = [json.loads(l) for l in open(path)]
    if bc is None:
        for k, x in zip(docs, rows):
            d[k] = [u + v for u, v in zip(d[k], mention_counts(x))]
        return d
    W, gold = bc
    orc, e2e = defaultdict(set), defaultdict(set)
    for w, x in zip(W, rows):
        c = mention_counts(x); dd = d[w['doc']]; dd[0] += c[0]; dd[1] += c[1]; dd[2] += c[2]
        ms = {(e['vi_start_token_idx'], e['vi_end_token_idx'], e['label']): meshes(e['mesh']) for e in w['entities']}
        for src, out in (('oracle_rels', orc), ('pred_rels', e2e)):
            for a, b, y in x[src]:
                for m1 in ms.get(tuple(a), []):
                    for m2 in ms.get(tuple(b), []): out[w['doc']].add((m1, m2))
    for doc in d:
        g = gold.get(doc, set()); d[doc][3:] = [len(orc[doc] & g), len(orc[doc]), len(g), len(e2e[doc] & g), len(e2e[doc])]
    return d

def summarize(name, files_a, files_b, docs_of, bc=None, B=1000):
    seed_vals = {'a': [], 'b': []}; agg = {'a': defaultdict(lambda: [0] * 8), 'b': defaultdict(lambda: [0] * 8)}
    for arm, files in (('a', files_a), ('b', files_b)):
        for fi in files:
            d = per_doc(fi, docs_of(fi), bc)
            tot = [sum(v[j] for v in d.values()) for j in range(8)]; seed_vals[arm].append(F(tot))
            for k, v in d.items():
                agg[arm][(fi.split('_f')[1].split('_')[0] if '_f' in fi.split('/')[-1] else '') + str(k)] = \
                    [u + w for u, w in zip(agg[arm][(fi.split('_f')[1].split('_')[0] if '_f' in fi.split('/')[-1] else '') + str(k)], v)]
    D = sorted(agg['a']); rng = random.Random(0); w = [0, 0, 0]
    tot = lambda arm, ids: [sum(agg[arm][k][j] for k in ids) for j in range(8)]
    for _ in range(B):
        ids = [D[rng.randrange(len(D))] for _ in D]
        dd = [x - y for x, y in zip(F(tot('a', ids)), F(tot('b', ids)))]
        for k in range(3): w[k] += dd[k] <= 0
    res = {}
    for k, m in enumerate(['NER', 'RE gold', 'E2E']):
        a = [v[k] for v in seed_vals['a']]; b = [v[k] for v in seed_vals['b']]
        res[m] = {'nokg': round(S.mean(b), 2), 'nokg_sd': round(S.stdev(b), 2) if len(b) > 1 else None,
                  'kg': round(S.mean(a), 2), 'kg_sd': round(S.stdev(a), 2) if len(a) > 1 else None,
                  'delta': round(S.mean(a) - S.mean(b), 2), 'pos': f'{sum(x > y for x, y in zip(a, b))}/{len(a)}',
                  'p_boot': round(w[k] / B, 3)}
    print(name, json.dumps(res, ensure_ascii=False)); return res


import os
out = {}
arms = ['kg', 'kgemb', 'kgfam']
def run(name, prefix, docs_of, bc=None, last=True):
    out[name] = {}
    suf = '_test_preds_last.jsonl' if last else '_test_preds.jsonl'
    for arm in arms:
        fa = [f'{R}/{prefix}_{arm}_s{s}{suf}' for s in (42, 7, 123)]
        if not all(os.path.exists(x) for x in fa): continue
        out[name][arm] = summarize(f'{name} {arm}', fa, [f'{R}/{prefix}_nokg_s{s}{suf}' for s in (42, 7, 123)], docs_of, bc=bc)
n = sum(1 for _ in open(f'{R}/n2c2_2010j_nokg_s42_test_preds_last.jsonl'))
run('n2c2 2010', 'n2c2_2010j', lambda fi: list(range(n)))
d18 = [json.loads(l)['doc'] for l in open(f'{V3}/n2c2_2018/n2c2_2018_full_test_vi_wseg.jsonl')]
run('n2c2 2018', 'n2c2full', lambda fi: d18)
W = [json.loads(l) for l in open(f'{V3}/bc5cdr/bc5cdr_test_win.jsonl')]
gold = defaultdict(set)
for l in open(f'{V3}/bc5cdr/bc5cdr_test_vi_wseg.jsonl'):
    x = json.loads(l); gold[x['id']] = {tuple(p) for p in x['cid']}
run('BC5CDR', 'bc5cdr', lambda fi: None, bc=(W, gold))
dd = [json.loads(l)['doc'] for l in open(f'{V3}/ddi/ddi_test_vi_wseg.jsonl')]
run('DDI', 'ddi', lambda fi: dd)
dn = [json.loads(l)['doc'] for l in open(f'{V3}/ncbi_disease/ncbi_test_vi_wseg.jsonl')]
run('NCBI', 'ncbi', lambda fi: dn)
fa = sorted(glob.glob(f'{R}/ade_kg_f*_s42_test_preds.jsonl')); fb = sorted(glob.glob(f'{R}/ade_nokg_f*_s42_test_preds.jsonl'))
out['ADE (10 folds)'] = {'kg': summarize('ADE kg', fa, fb, lambda fi: list(range(sum(1 for _ in open(fi)))))}
json.dump(out, open(f'{PROJECT_ROOT}/outputs/eq4_table.json', 'w'), ensure_ascii=False, indent=1)
