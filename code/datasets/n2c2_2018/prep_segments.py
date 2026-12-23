#!/usr/bin/env python3
"""Read n2c2 2018 Track 2 annotations (entities Drug, Reason, ADE; relations Reason-Drug, ADE-Drug).
prep_full.py uses the function parse() and KEEP_E of this file.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import glob
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(PROJECT_ROOT, 'experiments/n2c2_2018')
KEEP_E = {'Drug': 'd', 'Reason': 'r', 'ADE': 'a'}
KEEP_R = {'Reason-Drug', 'ADE-Drug'}
MAX_GAP, MAX_SEG = 15, 700


def parse(ann_path, txt):
    ents, rels, st = {}, [], Counter()
    L = [l.rstrip('\n').split('\t') for l in open(ann_path, encoding='utf-8')]
    for p in L:
        if p[0].startswith('T'):
            typ = p[1].split(' ')[0]
            if typ not in KEEP_E: continue
            frags = [tuple(map(int, f.split())) for f in p[1][len(typ) + 1:].split(';')]
            gap = sum(frags[i + 1][0] - frags[i][1] for i in range(len(frags) - 1))
            if gap > MAX_GAP:
                st['bo_thuc_the_khong_lien_tuc'] += 1; continue
            if len(frags) > 1: st['gop_thuc_the_khong_lien_tuc'] += 1
            ents[p[0]] = (typ, frags[0][0], frags[-1][1])
    for p in L:
        if p[0].startswith('R'):
            lab, a1, a2 = p[1].split(' ')
            if lab not in KEEP_R: continue
            x, y = a1.split(':')[1], a2.split(':')[1]
            if x in ents and y in ents:
                rels.append((lab, x, y))
            else:
                st['bo_quan_he_mat_thuc_the'] += 1
    return ents, rels, st


def line_bounds(txt, a, b):
    s = txt.rfind('\n', 0, a) + 1
    e = txt.find('\n', b)
    return s, (len(txt) if e < 0 else e)


def main():
    for split, d in (('train', 'raw/training_20180910'), ('test', 'raw/test')):
        tot = Counter(); out = []
        for ann in sorted(glob.glob(str(HERE / d / '*.ann'))):
            doc = Path(ann).stem
            txt = open(ann[:-4] + '.txt', encoding='utf-8').read()
            ents, rels, st = parse(ann, txt); tot.update(st)
            tot['quan_he'] += len(rels)
            spans = sorted(line_bounds(txt, min(ents[x][1], ents[y][1]), max(ents[x][2], ents[y][2])) for _, x, y in rels)
            segs = []
            for s, e in spans:
                if segs and s <= segs[-1][1]:
                    segs[-1][1] = max(segs[-1][1], e)
                else:
                    segs.append([s, e])
            for k, (s, e) in enumerate(segs):
                if e - s > MAX_SEG:
                    tot['doan_qua_dai'] += 1
                    tot['quan_he_mat_do_doan_dai'] += sum(1 for _, x, y in rels if s <= min(ents[x][1], ents[y][1]) and max(ents[x][2], ents[y][2]) <= e)
                    continue
                inside = {t: v for t, v in ents.items() if s <= v[1] and v[2] <= e}
                ids = sorted(inside, key=lambda t: (inside[t][1], -(inside[t][2] - inside[t][1])))
                keep, last_end = [], -1
                for t in ids:
                    if inside[t][1] < last_end and inside[t][2] > last_end:
                        tot['bo_thuc_the_chong_cheo'] += 1; continue
                    keep.append(t); last_end = max(last_end, inside[t][2])
                inside = {t: inside[t] for t in keep}
                srel = [(lab, x, y) for lab, x, y in rels if x in inside and y in inside]
                tot['quan_he_giu'] += len(srel)
                names, cnt = {}, Counter()
                for t in sorted(inside, key=lambda t: inside[t][1]):
                    c = KEEP_E[inside[t][0]]; cnt[c] += 1; names[t] = f'{c}{cnt[c]}'
                ins = []
                for t, (typ, a, b) in inside.items():
                    ins.append((a - s, 1, -(b - a), f'<{names[t]}>')); ins.append((b - s, 0, (b - a), f'</{names[t]}>'))
                seg_txt, parts, last = txt[s:e], [], 0
                for pos, _, _, tag in sorted(ins):
                    parts.append(seg_txt[last:pos]); parts.append(tag); last = pos
                parts.append(seg_txt[last:])
                out.append({'id': f'{doc}_{k}', 'doc': doc, 'en': seg_txt, 'tagged_en': ''.join(parts),
                            'ents': {names[t]: {'type': inside[t][0], 'en': txt[inside[t][1]:inside[t][2]]} for t in inside},
                            'rels': [{'label': lab, 'subject': names[x], 'object': names[y]} for lab, x, y in srel]})
        with open(HERE / f'segments_{split}.jsonl', 'w', encoding='utf-8') as fo:
            for o in out:
                fo.write(json.dumps(o, ensure_ascii=False) + '\n')
        n_chars = sum(len(o['en']) for o in out)
        npos = sum(len(o['rels']) for o in out)
        nd = sum(sum(1 for v in o['ents'].values() if v['type'] == 'Drug') * sum(1 for v in o['ents'].values() if v['type'] != 'Drug') for o in out)
        print(f'== {split}: {len(out)} segments, {n_chars:,} characters (mean {n_chars // max(1, len(out))}) | relations kept {npos} | drug x (reason/ADE) pairs in the same segment {nd} -> negative {nd - npos}')
        print('   ', dict(tot))


if __name__ == '__main__':
    main()
