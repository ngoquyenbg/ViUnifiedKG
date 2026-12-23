#!/usr/bin/env python3
"""Upper bound from baseline errors on n2c2 2010. For the errors of the baseline RE model (seeds 42, 7, 123),
the share whose two entities are graph nodes joined by a direct edge, the share with a direct clinical edge, and the
share of PIP <-> no_relation confusions, averaged over seeds.

  python re_error_ceiling.py <graph dir>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import importlib
import json
import sys
from pathlib import Path

HERE = Path(PROJECT_ROOT, 'experiments/n2c2/re')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 're'))
M = importlib.import_module('train_vi_bert_path_gnn_attnpool')
G = Path(sys.argv[1])
M.KG_NODES, M.KG_EDGES = G / 'nodes.jsonl', G / 'edges.jsonl'
CK = HERE / 'checkpoints_vi'
CLIN = set(M.CLINICAL_RELS)


def main():
    graph = M.build_graph()
    nodes = {M._unify(json.loads(l)['id']) for l in open(M.KG_NODES, encoding='utf-8')}
    direct = {}
    for h, lst in graph.items():
        for r, t in lst:
            direct.setdefault((h, t), set()).add(r[:-4] if r.endswith('_inv') else r)
    keys = ('direct_edge', 'direct_clinical_edge', 'pip_no_relation')
    res = {k: [] for k in keys}
    for seed in (42, 7, 123):
        rows = [json.loads(l) for l in open(CK / f'phobert_nokg_mean_s{seed}_test_preds.jsonl')]
        err = [r for r in rows if r['pred'] != r['gold']]
        c = dict.fromkeys(keys, 0)
        for r in err:
            if {r['pred'], r['gold']} == {'PIP', 'no_relation'}:
                c['pip_no_relation'] += 1
            a, b = (M._unify(r[k]) if r.get(k) else None for k in ('n1', 'n2'))
            if a in nodes and b in nodes:
                d = direct.get((a, b), set())
                c['direct_edge'] += bool(d)
                c['direct_clinical_edge'] += bool(d & CLIN)
        for k in keys:
            res[k].append(100 * c[k] / len(err))
        print(seed, len(err), {k: round(100 * c[k] / len(err), 1) for k in keys}, flush=True)
    out = {k: round(sum(v) / len(v), 1) for k, v in res.items()}
    print('mean', json.dumps(out))
    return out


if __name__ == '__main__':
    main()
