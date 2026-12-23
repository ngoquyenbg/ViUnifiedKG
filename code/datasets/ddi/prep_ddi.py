#!/usr/bin/env python3
"""DDI 2013 (XML, DrugBank + MedLine) -> tagged sentences for translation.

Entities drug / brand / group / drug_n -> <dK> (type kept). Relations are the pairs given in the corpus with the
labels advise / effect / mechanism / int or no relation. charOffset is a closed interval. Discontinuous entities
are merged when the total gap is at most MAX_GAP characters, otherwise they are dropped together with their pairs.
Output: sents_{train,test}.jsonl.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import glob
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HERE = Path(PROJECT_ROOT, 'experiments/ddi')
SPLITS = {'train': 'raw/DDICorpus/Train/*/*.xml', 'test': 'raw/DDICorpus/Test/Test for DDI Extraction task/*/*.xml'}
MAX_GAP = 15


def main():
    for split, pat in SPLITS.items():
        st = Counter(); out = []
        for f in sorted(glob.glob(str(HERE / pat))):
            src = 'DrugBank' if '/DrugBank/' in f else 'MedLine'
            doc = ET.parse(f).getroot()
            for s in doc.iter('sentence'):
                text = s.get('text')
                ents = {}
                for e in s.iter('entity'):
                    frags = [tuple(int(x) for x in fr.split('-')) for fr in e.get('charOffset').split(';')]
                    gap = sum(frags[i + 1][0] - frags[i][1] - 1 for i in range(len(frags) - 1))
                    if gap > MAX_GAP:
                        st['bo_khong_lien_tuc'] += 1; continue
                    a, b = frags[0][0], frags[-1][1] + 1
                    ents[e.get('id')] = (a, b, e.get('type'))
                st['thuc_the_goc'] += sum(1 for _ in s.iter('entity'))
                ids = sorted(ents, key=lambda t: (ents[t][0], -(ents[t][1] - ents[t][0])))
                keep, last_end = [], -1
                for t in ids:
                    if ents[t][0] < last_end and ents[t][1] > last_end:
                        st['bo_chong_cheo'] += 1; continue
                    keep.append(t); last_end = max(last_end, ents[t][1])
                ents = {t: ents[t] for t in keep}
                names = {t: f'd{k + 1}' for k, t in enumerate(sorted(ents, key=lambda t: ents[t][0]))}
                ins = []
                for t, (a, b, _) in ents.items():
                    ins.append((a, 1, -(b - a), f'<{names[t]}>')); ins.append((b, 0, b - a, f'</{names[t]}>'))
                parts, last = [], 0
                for pos, _, _, tag in sorted(ins):
                    parts.append(text[last:pos]); parts.append(tag); last = pos
                parts.append(text[last:])
                pairs = []
                for p in s.iter('pair'):
                    st['cap_goc'] += 1
                    if p.get('e1') not in ents or p.get('e2') not in ents:
                        st['bo_cap_mat_thuc_the'] += 1; continue
                    lab = p.get('type') if p.get('ddi') == 'true' else 'no_relation'
                    if lab is None:
                        st['bo_cap_khong_loai'] += 1; continue
                    pairs.append({'label': lab, 'subject': names[p.get('e1')], 'object': names[p.get('e2')]})
                    st[f'cap_{lab}'] += 1
                out.append({'id': s.get('id'), 'doc': doc.get('id'), 'source': src, 'en': text, 'tagged_en': ''.join(parts),
                            'ents': {names[t]: {'type': ents[t][2], 'en': text[ents[t][0]:ents[t][1]]} for t in ents},
                            'pairs': pairs})
                st['cau'] += 1; st['thuc_the'] += len(ents)
        with open(HERE / f'sents_{split}.jsonl', 'w', encoding='utf-8') as fo:
            for o in out:
                fo.write(json.dumps(o, ensure_ascii=False) + '\n')
        print(f'{split}: {sum((len(o['en']) for o in out)):,} characters | {dict(st)}')


if __name__ == '__main__':
    main()
