#!/usr/bin/env python3
"""BC5CDR (PubTator) -> tagged documents for translation. Title + abstract, chemical mentions <cK> and disease
mentions <bK>, keeping the MeSH code of each mention and the concept-level list of CID relations.
Output: docs_{train,dev,test}.jsonl.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from collections import Counter
from pathlib import Path

HERE = Path(PROJECT_ROOT, 'experiments/bc5cdr')
SRC = HERE / 'CDR_Data/CDR.Corpus.v010516'
FILES = {'train': 'CDR_TrainingSet.PubTator.txt', 'dev': 'CDR_DevelopmentSet.PubTator.txt', 'test': 'CDR_TestSet.PubTator.txt'}


def read(path):
    docs, cur = [], None
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if not line:
            if cur: docs.append(cur); cur = None
            continue
        if '|t|' in line[:20]:
            pmid, _, t = line.split('|', 2); cur = {'pmid': pmid, 'title': t, 'abs': '', 'm': [], 'rel': []}
        elif '|a|' in line[:20]:
            cur['abs'] = line.split('|', 2)[2]
        else:
            p = line.split('\t')
            if p[1] == 'CID':
                cur['rel'].append((p[2], p[3]))
            else:
                cur['m'].append((int(p[1]), int(p[2]), p[3], p[4], p[5]))
    if cur: docs.append(cur)
    return docs


def main():
    for split, f in FILES.items():
        st = Counter(); out = []
        for d in read(SRC / f):
            text = d['title'] + ' ' + d['abs']
            ms = sorted(d['m'], key=lambda m: (m[0], -(m[1] - m[0])))
            keep, ends = [], []
            for m in ms:
                if text[m[0]:m[1]] != m[2]:
                    st['lech_vi_tri'] += 1; continue
                if any(m[0] < e and m[1] > e and m[0] > s for s, e in ends):
                    st['bo_chong_cheo'] += 1; continue
                keep.append(m); ends.append((m[0], m[1]))
            cnt, names, ents = Counter(), [], {}
            for m in keep:
                c = 'c' if m[3] == 'Chemical' else 'b'; cnt[c] += 1; k = f'{c}{cnt[c]}'; names.append(k)
                ents[k] = {'type': m[3], 'en': m[2], 'mesh': m[4]}
            ins = []
            for m, k in zip(keep, names):
                ins.append((m[0], 1, -(m[1] - m[0]), f'<{k}>')); ins.append((m[1], 0, m[1] - m[0], f'</{k}>'))
            parts, last = [], 0
            for pos, _, _, tag in sorted(ins):
                parts.append(text[last:pos]); parts.append(tag); last = pos
            parts.append(text[last:])
            st['tai_lieu'] += 1; st['de_cap'] += len(keep); st['cid'] += len(d['rel'])
            out.append({'id': d['pmid'], 'en': text, 'tagged_en': ''.join(parts), 'ents': ents,
                        'cid': [list(r) for r in d['rel']]})
        with open(HERE / f'docs_{split}.jsonl', 'w', encoding='utf-8') as fo:
            for o in out:
                fo.write(json.dumps(o, ensure_ascii=False) + '\n')
        print(f'{split}: {dict(st)} | {sum((len(o['en']) for o in out)):,} characters')


if __name__ == '__main__':
    main()
