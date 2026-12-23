"""Run the VANILLA rule application and validation (KG_Normalization, VANILLA_DIR) on the graph. Rules above the
PCA confidence threshold predict new edges, and the graph extended with these edges is validated against the SHACL
shapes. The graph is loaded once instead of once per rule.

  python vanilla_driver.py <rules.csv> <full.nt> <subset.nt> <shapes dir> <tag> <PCA threshold>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import sys, time, logging, os
from rdflib import Graph, URIRef
sys.path.insert(0, os.environ.get('VANILLA_DIR', f'{PROJECT_ROOT}/VANILLA') + '/KG_Normalization')
import Symbolic_predictions as sp
from Validation import travshacl

rules, nt, subset_nt, shapes, kg, thr = sys.argv[1:7]
P = 'http://unifiedkg.org/'
SUBSET_REL = {'treated_by_drug', 'treated_by_procedure', 'contraindicated_for', 'diagnosed_by', 'has_finding', 'alleviates', 'is_a', 'part_of', 'affects', 'caused_by', 'has_ingredient', 'has_procedure_site'}
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.FileHandler(f'{kg}_vanilla.log')])
sp.logger = logging.getLogger('vanilla')
t = time.time(); G = Graph(); G.parse(nt, format='nt'); print('loaded', len(G), round(time.time() - t), 's', flush=True)
sp.load_graph = lambda file: G
_orig = Graph.parse
def _parse(self, source=None, format=None, **kw):
    if source == nt:
        for tr in G: self.add(tr)
        return self
    return _orig(self, source, format=format, **kw)
Graph.parse = _parse
t = time.time()
df, enriched = sp.process_rules(rules, P, nt, f'Predictions/{kg}_predictions', kg, float(thr))
Graph.parse = _orig
print('prediction', len(df), round(time.time() - t), 's', flush=True)
df.to_csv(f'{kg}_all_predictions.tsv', sep='\t', index=False)
del enriched, G
V = Graph(); V.parse(subset_nt, format='nt'); n0 = len(V)
for _, r in df[df.predicate.isin(SUBSET_REL)].iterrows():
    V.add((URIRef(P + r.subject), URIRef(P + r.predicate), URIRef(P + r.object)))
print('graph validated', n0, '->', len(V), flush=True)
t = time.time(); travshacl(V, shapes, kg); print('validation', round(time.time() - t), 's', flush=True)
