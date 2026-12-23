#!/usr/bin/env python3
"""Vietnamese BC5CDR (document level) -> windows of consecutive sentences of at most MAXW words, for the joint model.

A (chemical, disease) mention pair in the same window is labelled CID when its pair of MeSH codes is in the CID
list of the document. CID pairs with no mention pair in a common window count as misses in concept-level
evaluation.
Output: bc5cdr_{split}_win.jsonl.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from collections import Counter
from pathlib import Path

HERE = Path(PROJECT_ROOT, 'experiments/bc5cdr')
MAXW = 110
END = {'.', '?', '!'}


def meshes(m):
    return [x for x in (m or '').split('|') if x and x != '-1']


def main():
    for sp in ('train', 'dev', 'test'):
        st = Counter()
        with open(HERE / f'bc5cdr_{sp}_win.jsonl', 'w', encoding='utf-8') as fo:
            for l in open(HERE / f'bc5cdr_{sp}_vi_wseg.jsonl', encoding='utf-8'):
                d = json.loads(l)
                w = d['vi_text'].split()
                cid = {tuple(x) for x in d['cid']}
                inside = lambda p: any(e['vi_start_token_idx'] < p <= e['vi_end_token_idx'] for e in d['entities'])
                sents, s = [], 0
                for i, t in enumerate(w):
                    if t in END and not inside(i + 1):
                        sents.append((s, i + 1)); s = i + 1
                if s < len(w): sents.append((s, len(w)))
                wins = []
                for a, b in sents:
                    if wins and b - wins[-1][0] <= MAXW:
                        wins[-1][1] = b
                    else:
                        wins.append([a, b])
                cover = set()
                for k, (a, b) in enumerate(wins):
                    ents = [e for e in d['entities'] if a <= e['vi_start_token_idx'] and e['vi_end_token_idx'] < b]
                    rels = []
                    for c in ents:
                        if c['label'] != 'Chemical': continue
                        for x in ents:
                            if x['label'] != 'Disease': continue
                            # Mention-level labels derived from the concept-level CID relations of the document.
                            hit = {(m1, m2) for m1 in meshes(c['mesh']) for m2 in meshes(x['mesh'])} & cid
                            if hit:
                                rels.append({'label': 'CID', 'subject_id': c['id'], 'object_id': x['id']}); cover |= hit
                    fo.write(json.dumps({'id': f'{d["id"]}_w{k}', 'doc': d['id'], 'vi_sentence_str': ' '.join(w[a:b]),
                                         'entities': [{**e, 'vi_start_token_idx': e['vi_start_token_idx'] - a,
                                                       'vi_end_token_idx': e['vi_end_token_idx'] - a} for e in ents],
                                         'relations': rels}, ensure_ascii=False) + '\n')
                    st['cua_so'] += 1; st['de_cap'] += len(ents); st['cap_de_cap_CID'] += len(rels)
                    st['cap_ung_vien'] += sum(1 for c in ents if c['label'] == 'Chemical') * sum(1 for x in ents if x['label'] == 'Disease')
                st['tai_lieu'] += 1; st['de_cap_goc'] += len(d['entities'])
                st['CID_khai_niem'] += len(cid); st['CID_cung_cua_so'] += len(cover)
        print(sp, dict(st), f'| CID coverage ceiling {st['CID_cung_cua_so'] / st['CID_khai_niem'] * 100:.1f}% | positive pairs {st['cap_de_cap_CID'] / st['cap_ung_vien'] * 100:.1f}%')


if __name__ == '__main__':
    main()
