"""Independent count (plain Python) of the violations of the SHACL shapes, per subject node, to cross-check
Trav-SHACL.

  python ref_check.py <graph dir> <out.json>
"""
import json, sys
from collections import defaultdict
SNAP = sys.argv[1]; OUT = sys.argv[2]
PROB = {'Disease', 'Finding'}
DOM = {'treated_by_drug': ('TreatedByDrug', PROB, {'Drug'}), 'treated_by_procedure': ('TreatedByProcedure', PROB, {'TherapeuticProcedure'}),
       'contraindicated_for': ('Contraindicated', {'Drug'}, PROB), 'diagnosed_by': ('DiagnosedBy', PROB, {'DiagnosticTest', 'TherapeuticProcedure'}),
       'has_finding': ('HasFinding', PROB, PROB), 'alleviates': ('Alleviates', {'Drug', 'TherapeuticProcedure', 'Food'}, PROB),
       'part_of': ('PartOf', {'Anatomy'}, {'Anatomy'}), 'affects': ('Affects', {'Disease', 'Finding', 'Pathogen'}, {'Anatomy'}),
       'caused_by': ('CausedBy', PROB, {'Pathogen', 'Disease', 'Finding', 'Drug'}), 'has_ingredient': ('HasIngredient', {'Drug'}, {'Drug'}),
       'has_procedure_site': ('HasProcedureSite', {'TherapeuticProcedure', 'DiagnosticTest'}, {'Anatomy'})}
T = {}
for l in open(f'{SNAP}/nodes.jsonl'):
    n = json.loads(l); T[n['id']] = set(t.replace(' ', '') for t in (n.get('entity_types') or []))
out = defaultdict(set); E = defaultdict(set); ecnt = defaultdict(int); tot = defaultdict(int)
for l in open(f'{SNAP}/edges.jsonl'):
    e = json.loads(l)
    if e.get('flag'): continue
    a, r, b = e['subject_id'], e['relation'], e['object_id']
    if r in DOM:
        nm, sd, so = DOM[r]; tot[nm] += 1
        if not T[a] & sd: out[nm + 'Domain'].add(a); ecnt[nm + 'Domain'] += 1
        if not T[b] & so: out[nm + 'Range'].add(a); ecnt[nm + 'Range'] += 1
    if r in ('treated_by_drug', 'contraindicated_for', 'alleviates', 'is_a', 'part_of'): E[r].add((a, b))
for a, b in E['treated_by_drug']:
    if (b, a) in E['contraindicated_for']: out['TreatedAndContraindicated'].add(a)
for a, b in E['alleviates'] & E['contraindicated_for']: out['AlleviatesAndContraindicated'].add(a)
for r, nm in (('is_a', 'IsaCycle2'), ('part_of', 'PartOfCycle2')):
    for a, b in E[r]:
        if a != b and (b, a) in E[r]: out[nm].add(a)
for a, b in E['is_a']:
    if a == b: out['IsaSelfLoop'].add(a)
json.dump({'nodes': {k: sorted(v) for k, v in out.items()}, 'edges_violating': dict(ecnt), 'edges_total': dict(tot)}, open(OUT, 'w'))
print({k: len(v) for k, v in sorted(out.items())})
