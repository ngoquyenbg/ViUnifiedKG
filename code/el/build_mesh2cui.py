#!/usr/bin/env python3
"""MeSH code -> CUI mapping from the UMLS MRCONSO table (rows with SAB = MSH), used as the EL gold standard on BC5CDR
and NCBI-disease.

  python build_mesh2cui.py <MRCONSO.RRF> $PROJECT_ROOT/UnifiedKG/kg_quality/mesh2cui.tsv
"""
import sys

pairs = set()
for line in open(sys.argv[1], encoding='utf-8'):
    f = line.split('|')
    if f[11] == 'MSH':
        pairs.add((f[13], f[0]))
with open(sys.argv[2], 'w', encoding='utf-8') as out:
    for code, cui in sorted(pairs):
        out.write(f'{code}\t{cui}\n')
print(len(pairs), 'pairs')
