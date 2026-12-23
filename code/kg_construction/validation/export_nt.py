#!/usr/bin/env python3
"""Export the graph to N-Triples for VANILLA and Trav-SHACL.

  full.nt   : all edges that are not flagged, rdf:type from the entity types, and a resource type for every node.
  subset.nt : rdf:type and the relations constrained by the SHACL shapes (for validation with rdflib).

  python export_nt.py <out dir> <graph dir>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

SNAP = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG_before_relmap')
OUT = Path(sys.argv[1])
P = 'http://unifiedkg.org/'
RDF_TYPE = '<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>'
SUBSET_REL = {'treated_by_drug', 'treated_by_procedure', 'contraindicated_for', 'diagnosed_by',
              'has_finding', 'alleviates', 'is_a', 'part_of', 'affects', 'caused_by', 'has_ingredient', 'has_procedure_site'}

ent = lambda x: f'<{P}e/{quote(x, safe=":")}>'
rel = lambda x: f'<{P}{quote(x, safe="")}>'
cls = lambda x: f'<{P}{quote(x.replace(" ", ""), safe="")}>'

OUT.mkdir(parents=True, exist_ok=True)
st = Counter()
nodes = set()
with open(OUT / 'full.nt', 'w', encoding='utf-8') as fa, open(OUT / 'subset.nt', 'w', encoding='utf-8') as fs:
    for l in open(SNAP / 'nodes.jsonl', encoding='utf-8'):
        n = json.loads(l)
        nodes.add(n['id'])
        s = ent(n['id'])
        for t in ['Resource'] + list(n.get('entity_types') or []):
            line = f'{s} {RDF_TYPE} {cls(t)} .\n'
            fa.write(line); fs.write(line); st['type'] += 1
    for l in open(SNAP / 'edges.jsonl', encoding='utf-8'):
        e = json.loads(l)
        if e.get('flag'):
            st['flag'] += 1; continue
        if e['subject_id'] not in nodes or e['object_id'] not in nodes:
            st['dangling'] += 1
        line = f'{ent(e["subject_id"])} {rel(e["relation"])} {ent(e["object_id"])} .\n'
        fa.write(line); st['edge'] += 1
        if e['relation'] in SUBSET_REL:
            fs.write(line); st['subset_edge'] += 1
print(dict(st), 'nodes', len(nodes))
