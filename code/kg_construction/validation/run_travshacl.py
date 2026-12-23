"""Validate an N-Triples graph against the SHACL shapes with the Trav-SHACL wrapper of VANILLA (VANILLA_DIR).

  python run_travshacl.py <subset.nt> <shapes dir> <tag>
"""
import sys, time, json
from rdflib import Graph
sys.path.insert(0, __import__('os').environ.get('VANILLA_DIR', '../VANILLA') + '/KG_Normalization')
from Validation import travshacl
nt, shapes, tag = sys.argv[1], sys.argv[2], sys.argv[3]
t = time.time(); g = Graph(); g.parse(nt, format='nt'); print('loaded', len(g), 'triples', round(time.time()-t), 's', flush=True)
t = time.time(); r = travshacl(g, shapes, tag); print('validation', round(time.time()-t), 's', flush=True)
json.dump(r, open(f'result_{tag}.json', 'w'), default=str, indent=1)
print(type(r), str(r)[:2000])
