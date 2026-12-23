#!/usr/bin/env python3
"""NCBI-disease (PubTator, MeSH/OMIM codes) -> tagged segments for translation.

Title + abstract are cut at sentence boundaries (never inside a mention) and joined into segments of at most MAXC
characters. Each disease mention -> <bK>, keeping its subtype and original code. All segments are kept.
Output: segments_{train,dev,test}.jsonl.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(PROJECT_ROOT, 'experiments/ncbi_disease')
FILES = {'train': 'raw/NCBItrainset_corpus.txt', 'dev': 'raw/NCBIdevelopset_corpus.txt', 'test': 'raw/NCBItestset_corpus.txt'}
MAXC = 400


def read(path):
    docs, cur = [], None
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if not line.strip():
            if cur: docs.append(cur); cur = None
            continue
        if '|t|' in line[:20]:
            pmid, _, t = line.split('|', 2); cur = {'pmid': pmid, 'title': t, 'abs': '', 'm': []}
        elif '|a|' in line[:20]:
            cur['abs'] = line.split('|', 2)[2]
        else:
            p = line.split('\t')
            cur['m'].append((int(p[1]), int(p[2]), p[3], p[4], p[5] if len(p) > 5 else ''))
    if cur: docs.append(cur)
    return docs


def main():
    for split, f in FILES.items():
        st = Counter(); out = []
        for d in read(HERE / f):
            text = d['title'] + ' ' + d['abs']
            ms = sorted(d['m'], key=lambda m: (m[0], -(m[1] - m[0])))
            keep, last_end = [], -1
            for m in ms:
                if text[m[0]:m[1]] != m[2]:
                    st['lech_vi_tri'] += 1; continue
                if m[0] < last_end and m[1] > last_end:
                    st['bo_chong_cheo'] += 1; continue
                keep.append(m); last_end = max(last_end, m[1])
            inside = lambda p: any(a < p < b for a, b, *_ in keep)
            cuts = [len(d['title']) + 1] + [mm.end() for mm in re.finditer(r'[.?!]\s+(?=[A-Z0-9(\[])', text)]
            cuts = sorted({c for c in cuts if 0 < c < len(text) and not inside(c)})
            sents, s0 = [], 0
            for c in cuts + [len(text)]:
                if c > s0: sents.append((s0, c)); s0 = c
            segs = []
            for a, b in sents:
                if segs and b - segs[-1][0] <= MAXC: segs[-1][1] = b
                else: segs.append([a, b])
            for k, (a, b) in enumerate(segs):
                seg = text[a:b]
                ins_m = [m for m in keep if a <= m[0] and m[1] <= b]
                names = {}
                for i, m in enumerate(ins_m): names[i] = f'b{i + 1}'
                ins = []
                for i, m in enumerate(ins_m):
                    ins.append((m[0] - a, 1, -(m[1] - m[0]), f'<{names[i]}>')); ins.append((m[1] - a, 0, m[1] - m[0], f'</{names[i]}>'))
                parts, last = [], 0
                for pos, _, _, tag in sorted(ins):
                    parts.append(seg[last:pos]); parts.append(tag); last = pos
                parts.append(seg[last:])
                out.append({'id': f'{d["pmid"]}_s{k}', 'doc': d['pmid'], 'en': seg, 'tagged_en': ''.join(parts),
                            'ents': {names[i]: {'type': 'Disease', 'subtype': m[3], 'en': m[2], 'mesh': m[4]}
                                     for i, m in enumerate(ins_m)}})
                st['doan'] += 1; st['de_cap'] += len(ins_m)
            st['tai_lieu'] += 1; st['de_cap_goc'] += len(d['m'])
        with open(HERE / f'segments_{split}.jsonl', 'w', encoding='utf-8') as fo:
            for o in out:
                fo.write(json.dumps(o, ensure_ascii=False) + '\n')
        L = sorted(len(o['en']) for o in out)
        print(f'{split}: {dict(st)} | {sum(L):,} characters | segment length p50 {L[len(L) // 2]} max {L[-1]}')


if __name__ == '__main__':
    main()
