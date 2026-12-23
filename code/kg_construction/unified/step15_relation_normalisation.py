#!/usr/bin/env python3
"""Stage 4, relation normalisation. UMLS edges between two CUI nodes are rebuilt from the MRREL statements of the
pair (step14_build_mrrel_lookup.py). Each statement "x RELA y" is mapped to a schema label and a direction
(relation_mapping_decisions.py), every resulting (subject, label, object) becomes one edge, and duplicate edges are
merged. The supporting UMLS statements are stored on the edge. Edges from the text sources are kept unchanged.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import gzip
import importlib.util
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(f'{PROJECT_ROOT}/UnifiedKG')
SRC = ROOT / 'ViUnifiedKG_before_relmap'
DST = ROOT / 'ViUnifiedKG'
LOOKUP = Path(f'{PROJECT_ROOT}/outputs/relmap/lookup.jsonl.gz')
spec = importlib.util.spec_from_file_location('dec', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'relation_mapping_decisions.py'))
dec = importlib.util.module_from_spec(spec); spec.loader.exec_module(dec)
D, SAB_RULES, DRUG_SABS = dec.D, dec.SAB_RULES, dec.DRUG_SABS
PENDING = {'CHO_hinh_thai': 'has_morphology', 'CHO_qua_trinh': 'umls_other'}
UMLS_SOURCES = ('umls_expansion', 'ner_enrichment_mrrel', 'umls_backfill_ner_enriched')
SOURCE_PRIORITY = {s: i for i, s in enumerate(UMLS_SOURCES)}


def is_umls(src):
    return src in SOURCE_PRIORITY


def decide(rel, rela, sab):
    k = rela or f'[REL={rel}]'
    t, d, _ = D.get(k, ('umls_other', 'giu', ''))
    if t == 'theo_sab':
        t, d, _ = SAB_RULES[k][0 if sab in DRUG_SABS else 1]
    return PENDING.get(t, t), d


def label_from_evidence(e):
    ev = e.get('evidence') if isinstance(e.get('evidence'), str) else ''
    if not ev or ev not in D:
        return e['relation']
    sabs = [s for s in (e.get('sources') or []) if not is_umls(s)]
    t, _ = decide('', ev, sabs[0] if sabs else '')
    return t


def main():
    DST.mkdir(exist_ok=True)
    if not (DST / 'nodes.jsonl').exists():
        os.link(SRC / 'nodes.jsonl', DST / 'nodes.jsonl')
    if not (DST / 'umls_mrrel_lookup.jsonl.gz').exists():
        shutil.copy(LOOKUP, DST / 'umls_mrrel_lookup.jsonl.gz')
    st = Counter()
    text_edges, flagged, other_umls = {}, [], []
    pair_srcs = defaultdict(set)
    pair_dir = {}
    blocked = set()
    for l in open(SRC / 'edges.jsonl', encoding='utf-8'):
        e = json.loads(l)
        s, o = e['subject_id'], e['object_id']
        if e.get('flag'):
            flagged.append(e); st['flagged edges (unchanged)'] += 1
            if is_umls(e['source']):
                blocked.add((s, label_from_evidence(e) if e['relation'] != 'related_to' else 'associated_with', o))
                blocked.add((s, e['relation'], o))
            continue
        if not is_umls(e['source']):
            text_edges[(s, e['relation'], o)] = e; st['edges from text sources'] += 1
            continue
        if s.startswith('cui:') and o.startswith('cui:'):
            pair_dir.setdefault(frozenset((s, o)), (s, o))
            pair_srcs[frozenset((s, o))].update([e['source']] + [x for x in (e.get('sources') or []) if is_umls(x)])
        else:
            other_umls.append(e)
    stm = defaultdict(set)
    noline = []
    for l in gzip.open(LOOKUP, 'rt', encoding='utf-8'):
        d = json.loads(l)
        s, o = 'cui:' + d['s'], 'cui:' + d['o']
        key = frozenset((s, o))
        for rel, rela, sab, _ in d['fwd']:
            stm[key].add((s, o, rel, rela, sab))
        for rel, rela, sab, _ in d['rev']:
            stm[key].add((o, s, rel, rela, sab))
        if not d['fwd']:
            noline.append((s, d['r'], o, d['src'], d['ev']))
    out = {}

    def add(s, r, o, src_set, umls_entry=None, base=None):
        k = (s, r, o)
        if k in blocked:
            st['blocked by a flagged duplicate'] += 1; return
        if k in text_edges:
            te = text_edges[k]
            te.setdefault('umls', [])
            if umls_entry and umls_entry not in te['umls']:
                te['umls'].append(umls_entry)
            te['sources'] = sorted(set(te.get('sources') or []) | src_set)
            st['merged into an edge from a text source'] += 1
            return
        if k not in out:
            srcs = sorted(src_set, key=lambda x: SOURCE_PRIORITY.get(x, 9))
            out[k] = base or {'id': f'relmap:{s}:{r}:{o}', 'subject_id': s, 'relation': r, 'object_id': o,
                              'source': srcs[0] if srcs else 'umls_expansion', 'article_title': '',
                              'sources': [], 'evidence': '', 'confidence': None, 'umls': []}
            out[k]['_src'] = set(src_set)
        else:
            out[k]['_src'] |= src_set
        if umls_entry and umls_entry not in out[k]['umls']:
            out[k]['umls'].append(umls_entry)

    for key, ss in stm.items():
        srcs = pair_srcs.get(key, {'umls_backfill_ner_enriched'})
        real, other = [], []
        for x, y, rel, rela, sab in sorted(ss):
            t, dr = decide(rel, rela, sab)
            a, b = (x, y) if dr == 'giu' else (y, x)
            if a == b:
                st['self-loop removed'] += 1; continue
            (other if t == 'umls_other' else real).append((a, t, b, {'rel': rel, 'rela': rela, 'sab': sab, 'reversed': dr != 'giu'}))
        if real:
            for a, t, b, u in real:
                add(a, t, b, srcs, u)
            st['"other" statement of a pair that already has a schema edge (no edge created)'] += len(other)
        elif other:
            a, b = pair_dir.get(key, (other[0][0], other[0][2]))
            for x, _, y, u in other:
                add(a, 'umls_other', b, srcs, {**u, 'reversed': (x, y) != (a, b)})
    for s, r, o, src, ev in noline:
        e = {'relation': r, 'evidence': ev, 'sources': []}
        add(s, label_from_evidence(e), o, {src}); st['no MRREL row: mapped from evidence'] += 1
    for e in other_umls:
        r = label_from_evidence(e)
        k = (e['subject_id'], r, e['object_id'])
        base = {**e, 'relation': r, 'umls': []}
        if r != e['relation']:
            base['relabel_from'] = e['relation']
        add(*k, {e['source']}, base=base); st['endpoint is not a CUI: mapped from evidence'] += 1
    nsab = lambda e: len({u['sab'] for u in e.get('umls', [])})
    for (s, r, o), e in list(out.items()):
        if r != 'is_a' or e.get('flag'):
            continue
        if (o, 'is_a', s) in text_edges:
            e['flag'] = 'isa_cycle_loser'; st['bidirectional is_a: loses to an edge from a text source'] += 1
        elif (o, 'is_a', s) in out and not out[(o, 'is_a', s)].get('flag') and s < o:
            f = out[(o, 'is_a', s)]; a, b = nsab(e), nsab(f)
            if a == b:
                e['flag'] = f['flag'] = 'isa_cycle_novote'; st['bidirectional is_a: tied vote (both flagged)'] += 1
            else:
                (f if a > b else e)['flag'] = 'isa_cycle_loser'; st['bidirectional is_a: decided by vocabulary vote'] += 1
    with open(DST / 'edges.jsonl', 'w', encoding='utf-8') as fo:
        for e in text_edges.values():
            fo.write(json.dumps(e, ensure_ascii=False) + '\n')
        for e in out.values():
            srcset = e.pop('_src')
            e['sources'] = sorted(srcset | {u['sab'] for u in e.get('umls', [])})
            fo.write(json.dumps(e, ensure_ascii=False) + '\n')
        for e in flagged:
            fo.write(json.dumps(e, ensure_ascii=False) + '\n')
    rel_count = Counter(k[1] for k, e in out.items() if not e.get('flag')) + Counter(r for _, r, _ in text_edges)
    st['rebuilt UMLS edges'] = len(out)
    st['rebuilt UMLS edges flagged'] = sum(1 for e in out.values() if e.get('flag'))
    st['total edges'] = len(out) + len(text_edges) + len(flagged)
    stats = {'counts': dict(st), 'per relation (not flagged)': dict(rel_count.most_common())}
    json.dump(stats, open(DST / 'stats.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    (DST / 'README.md').write_text(__doc__ + '\nStatistics: ' + json.dumps(dict(st), ensure_ascii=False, indent=1) + '\n',
                                   encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=1)[:4000])


if __name__ == '__main__':
    main()
