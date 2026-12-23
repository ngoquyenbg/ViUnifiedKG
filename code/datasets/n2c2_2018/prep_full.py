#!/usr/bin/env python3
"""n2c2 2018 Track 2 -> tagged segments covering whole documents.

Each document is cut sequentially into segments of about TARGET characters at line boundaries, without cutting an
entity and avoiding cutting a relation (segments may extend up to HARD characters). All segments are kept,
including segments without entities, so drug--(reason or adverse event) pairs in the same segment without a
relation are natural negative pairs.
Output: segments_full_{train,test}_{ent,noent}.jsonl.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import glob
import json
from collections import Counter
from pathlib import Path

from prep_segments import KEEP_E, parse

HERE = Path(PROJECT_ROOT, 'experiments/n2c2_2018')
TARGET, HARD = 600, 800


def cut_points(txt):
    return [i + 1 for i, ch in enumerate(txt) if ch == '\n']


def chunk(txt, ents, rels, st):
    ent_iv = [(a, b) for _, a, b in ents.values()]
    rel_iv = [(min(ents[x][1], ents[y][1]), max(ents[x][2], ents[y][2])) for _, x, y in rels]
    ent_safe = lambda p: not any(a < p < b for a, b in ent_iv)
    rel_safe = lambda p: not any(a < p < b for a, b in rel_iv)
    lines = cut_points(txt)
    out, s, n = [], 0, len(txt)
    while s < n:
        if n - s <= TARGET:
            out.append((s, n)); break
        cand = [p for p in lines if s < p <= s + HARD]
        if not cand:
            cand = [i + 1 for i in range(s, min(n, s + HARD)) if txt[i] == ' ']
            st['cat_giua_dong'] += 1
        both = [p for p in cand if ent_safe(p) and rel_safe(p)]
        c = (max([p for p in both if p - s <= TARGET], default=None) or min(both, default=None))
        if c is None:
            es = [p for p in cand if ent_safe(p)]
            c = max(es, default=None) or s + HARD
            st['cat_ngang_quan_he'] += 1
        out.append((s, c)); s = c
    return out


def main():
    for split, d in (('train', 'raw/training_20180910'), ('test', 'raw/test')):
        tot = Counter(); res = {'ent': [], 'noent': []}
        for ann in sorted(glob.glob(str(HERE / d / '*.ann'))):
            doc = Path(ann).stem
            txt = open(ann[:-4] + '.txt', encoding='utf-8').read()
            ents, rels, st = parse(ann, txt); tot.update(st)
            ids = sorted(ents, key=lambda t: (ents[t][1], -(ents[t][2] - ents[t][1])))
            keep, last_end = [], -1
            for t in ids:
                if ents[t][1] < last_end and ents[t][2] > last_end:
                    tot['bo_thuc_the_chong_cheo'] += 1; continue
                keep.append(t); last_end = max(last_end, ents[t][2])
            ents = {t: ents[t] for t in keep}
            rels = [(lab, x, y) for lab, x, y in rels if x in ents and y in ents]
            tot['quan_he'] += len(rels); tot['ky_tu_tai_lieu'] += len(txt)
            for k, (s, e) in enumerate(chunk(txt, ents, rels, tot)):
                seg_txt = txt[s:e]
                if not seg_txt.strip():
                    continue
                inside = {t: v for t, v in ents.items() if s <= v[1] and v[2] <= e}
                srel = [(lab, x, y) for lab, x, y in rels if x in inside and y in inside]
                tot['quan_he_giu'] += len(srel)
                names, cnt = {}, Counter()
                for t in sorted(inside, key=lambda t: inside[t][1]):
                    c = KEEP_E[inside[t][0]]; cnt[c] += 1; names[t] = f'{c}{cnt[c]}'
                ins = []
                for t, (typ, a, b) in inside.items():
                    ins.append((a - s, 1, -(b - a), f'<{names[t]}>')); ins.append((b - s, 0, (b - a), f'</{names[t]}>'))
                parts, last = [], 0
                for pos, _, _, tag in sorted(ins):
                    parts.append(seg_txt[last:pos]); parts.append(tag); last = pos
                parts.append(seg_txt[last:])
                o = {'id': f'{doc}_f{k}', 'doc': doc, 'en': seg_txt, 'tagged_en': ''.join(parts),
                     'ents': {names[t]: {'type': inside[t][0], 'en': txt[inside[t][1]:inside[t][2]]} for t in inside},
                     'rels': [{'label': lab, 'subject': names[x], 'object': names[y]} for lab, x, y in srel]}
                res['ent' if inside else 'noent'].append(o)
        for part, out in res.items():
            with open(HERE / f'segments_full_{split}_{part}.jsonl', 'w', encoding='utf-8') as fo:
                for o in out:
                    fo.write(json.dumps(o, ensure_ascii=False) + '\n')
        E = res['ent']
        npos = sum(len(o['rels']) for o in E)
        nd = sum(sum(1 for v in o['ents'].values() if v['type'] == 'Drug') * sum(1 for v in o['ents'].values() if v['type'] != 'Drug') for o in E)
        print(f'== {split}: with entities {len(E)} segments {sum((len(o['en']) for o in E)):,} characters | without entities {len(res['noent'])} segments {sum((len(o['en']) for o in res['noent'])):,} characters | relations kept {npos}/{tot['quan_he']} | drug x (reason/ADE) pairs {nd} -> negative {nd - npos} ({(nd - npos) / max(1, nd) * 100:.1f}%)')
        print('   ', dict(tot))


if __name__ == '__main__':
    main()
