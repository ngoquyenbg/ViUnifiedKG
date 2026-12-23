#!/usr/bin/env python3
"""Generate contrastive learning data for KGI. Each line has two different terms of the same node (positive pair)
and a term of another node of the same semantic group (hard negative).

  python build_contrastive_pairs.py --n_pairs 200000 --out_dir <dir>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

KG = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_pairs', type=int, default=200000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--kg', default=KG, help='graph directory (default: the main graph)')
    a = ap.parse_args()
    random.seed(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print('doc nodes (vi_terms + nhom ngu nghia)...', flush=True)
    node2terms, node2any_term, node2sem = {}, {}, {}
    semgroup2nodes = defaultdict(list)
    for line in open(a.kg + '/nodes.jsonl', encoding='utf-8'):
        d = json.loads(line)
        vi = list(dict.fromkeys(t.strip() for t in (d.get('vi_terms') or []) if t.strip()))
        if len(vi) >= 2:
            node2terms[d['id']] = vi
        if vi:
            node2any_term[d['id']] = vi[0]
        st = d.get('semantic_types') or []
        sem = st[0] if st else '__unk__'
        node2sem[d['id']] = sem
        semgroup2nodes[sem].append(d['id'])
    print(f'  {len(node2terms):,} node co >=2 alias (nguon cap positive), '
         f'{len(node2any_term):,} node co the lam negative', flush=True)

    def same_group_other(nid, sem):
        pool = semgroup2nodes.get(sem, [])
        if len(pool) <= 1:
            return None
        for _ in range(10):
            cand = random.choice(pool)
            if cand != nid:
                return cand
        return None

    print('sinh cap (anchor, positive, hard_negative)...', flush=True)
    node_ids = list(node2terms.keys())
    random.shuffle(node_ids)
    rows = []
    n_skip = 0
    for nid in node_ids:
        if len(rows) >= a.n_pairs:
            break
        terms = node2terms[nid]
        anchor, positive = random.sample(terms, 2)
        sem = node2sem[nid]
        neg_node = same_group_other(nid, sem)
        if neg_node is None or neg_node not in node2any_term:
            n_skip += 1
            continue
        hard_neg = node2any_term[neg_node]
        rows.append({'anchor': anchor, 'positive': positive, 'hard_negative': hard_neg})

    print(f'  {len(rows):,} bo ba (bo qua {n_skip:,} do thieu alias node am)', flush=True)
    with open(out / 'contrastive_pairs.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'  da ghi -> {out}/contrastive_pairs.jsonl', flush=True)


if __name__ == '__main__':
    main()
