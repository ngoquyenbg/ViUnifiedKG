#!/usr/bin/env python3
"""Generate KGI pre-training data (following UMLS-KGI-BERT, Mannion et al., 2023). KG triples are verbalised as
sentences, with 50% true triples, 25% corrupted triples whose head or tail is replaced by another node of the same
semantic group, and 25% corrupted triples with a replaced relation type. An MLM corpus is also produced.
Output: <out_dir>/triples.jsonl, <out_dir>/mlm_corpus.txt.

  python build_kgi_pretrain_data.py --n_triples 300000 --out_dir <dir>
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
    ap.add_argument('--n_triples', type=int, default=300000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--kg', default=KG, help='graph directory (default: the main graph)')
    a = ap.parse_args()
    random.seed(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print('doc nodes (ten + nhom ngu nghia)...', flush=True)
    node2name, node2sem = {}, {}
    semgroup2nodes = defaultdict(list)
    for line in open(a.kg + '/nodes.jsonl', encoding='utf-8'):
        d = json.loads(line)
        vi = d.get('vi_terms') or []
        name = vi[0] if vi else (d.get('umls_pref_name') or d['id'])
        node2name[d['id']] = name
        st = d.get('semantic_types') or []
        sem = st[0] if st else '__unk__'
        node2sem[d['id']] = sem
        semgroup2nodes[sem].append(d['id'])
    print(f'  {len(node2name):,} node, {len(semgroup2nodes):,} nhom ngu nghia', flush=True)

    print('doc quan he (danh sach de sample sai)...', flush=True)
    rel_vocab = set()
    edges = []
    with open(a.kg + '/edges.jsonl', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d.get('flag'):
                continue
            s, o, r = d.get('subject_id'), d.get('object_id'), d.get('relation', '')
            if s and o and r and s in node2name and o in node2name:
                edges.append((s, r, o))
                rel_vocab.add(r)
    rel_vocab = list(rel_vocab)
    print(f'  {len(edges):,} canh hop le, {len(rel_vocab)} loai quan he', flush=True)
    random.shuffle(edges)
    edges = edges[:a.n_triples]

    def same_group_other(nid, sem):
        pool = semgroup2nodes.get(sem, [])
        if len(pool) <= 1:
            return None
        for _ in range(10):
            cand = random.choice(pool)
            if cand != nid:
                return cand
        return None

    print('sinh cau that + gia (2 chien luoc theo bai bao)...', flush=True)
    rows = []
    n_type1 = n_type2 = n_skip = 0
    for s, r, o in edges:
        rr = r.replace('_', ' ').replace('⁻¹', ' nguoc')
        rows.append({'text': f'{node2name[s]} {rr} {node2name[o]}', 'label': 1})

        sem_s, sem_o = node2sem[s], node2sem[o]
        if sem_s != sem_o:
            if random.random() < 0.5:
                fake = same_group_other(s, sem_s)
                if fake:
                    rows.append({'text': f'{node2name[fake]} {rr} {node2name[o]}', 'label': 0})
                    n_type1 += 1
                    continue
            fake = same_group_other(o, sem_o)
            if fake:
                rows.append({'text': f'{node2name[s]} {rr} {node2name[fake]}', 'label': 0})
                n_type1 += 1
                continue
            n_skip += 1
        else:
            wrong_r = random.choice(rel_vocab)
            for _ in range(5):
                if wrong_r != r:
                    break
                wrong_r = random.choice(rel_vocab)
            wrong_rr = wrong_r.replace('_', ' ').replace('⁻¹', ' nguoc')
            rows.append({'text': f'{node2name[s]} {wrong_rr} {node2name[o]}', 'label': 0})
            n_type2 += 1

    print(f'  kieu1(khac nhom, doi thuc the)={n_type1:,}  '
          f'kieu2(cung nhom, doi quan he)={n_type2:,}  bo_qua={n_skip:,}', flush=True)
    random.shuffle(rows)
    with open(out / 'triples.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n_pos = sum(1 for r in rows if r['label'] == 1)
    print(f'  da ghi {len(rows):,} dong ({n_pos:,} that / {len(rows)-n_pos:,} gia) '
          f'-> {out}/triples.jsonl', flush=True)

    print('gom corpus MLM tu 4 dataset NER...', flush=True)
    import sys
    sys.path.insert(0, '.')
    import config as C
    sents = []
    for ds in ('vimq', 'vimedner', 'vietmedner', 'n2c2'):
        for split in ('train', 'dev'):
            p = C.DATASETS[ds][split]
            for line in open(p, encoding='utf-8'):
                d = json.loads(line)
                sents.append(d['vi_sentence_str'].replace('_', ' '))
    random.shuffle(sents)
    with open(out / 'mlm_corpus.txt', 'w', encoding='utf-8') as f:
        for s in sents:
            f.write(s + '\n')
    print(f'  {len(sents):,} cau -> {out}/mlm_corpus.txt', flush=True)


if __name__ == '__main__':
    main()
