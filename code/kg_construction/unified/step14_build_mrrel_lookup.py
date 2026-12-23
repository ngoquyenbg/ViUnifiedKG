#!/usr/bin/env python3
"""Stage 4, relation normalisation (input). For every UMLS edge between two CUI nodes, collect the MRREL rows of the
pair in both directions:
  fwd : rows with CUI1 = object and CUI2 = subject, read as "subject RELA object";
  rev : rows with CUI1 = subject and CUI2 = object, read as "object RELA subject".
Each entry is [REL, RELA, SAB, number of rows].

  python step14_build_mrrel_lookup.py <graph dir> <MRREL.RRF> <out.jsonl.gz>
"""
import gzip
import json
import sys
from collections import defaultdict

UMLS_SRC = {'umls_expansion', 'umls_backfill_ner_enriched', 'ner_enrichment_mrrel'}


def main(graph_dir, mrrel, out):
    edges, pairs = [], set()
    for line in open(f'{graph_dir}/edges.jsonl', encoding='utf-8'):
        e = json.loads(line)
        if e.get('source') not in UMLS_SRC or 'flag' in e:
            continue
        s, o = e['subject_id'], e['object_id']
        if not (s.startswith('cui:') and o.startswith('cui:')):
            continue
        s, o = s[4:], o[4:]
        edges.append((s, o, e['relation'], e['source'], e.get('evidence', '')))
        pairs.add((s, o))
    print(len(edges), 'edges,', len(pairs), 'pairs', flush=True)
    rows = defaultdict(dict)
    for k, line in enumerate(open(mrrel, encoding='utf-8')):
        f = line.split('|')
        c1, c2 = f[0], f[4]
        if (c2, c1) in pairs or (c1, c2) in pairs:
            key = (f[3], f[7], f[10])
            d = rows[(c1, c2)]
            d[key] = d.get(key, 0) + 1
        if k % 20_000_000 == 0:
            print(k, flush=True)
    with gzip.open(out, 'wt', encoding='utf-8') as w:
        for s, o, r, src, ev in edges:
            fwd = [[*key, n] for key, n in rows.get((o, s), {}).items()]
            rev = [[*key, n] for key, n in rows.get((s, o), {}).items()]
            w.write(json.dumps({'s': s, 'o': o, 'r': r, 'src': src, 'ev': ev, 'fwd': fwd, 'rev': rev},
                               ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:4])
