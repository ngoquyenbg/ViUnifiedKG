"""Merge VietMedKG disease nodes with the same CUI. Output: build/vietmedkg_paper_schema_linked/."""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import sys, json
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vietmedkg'))
import build_vietmedkg_paper_schema_linked as m

NODES_PATH = Path(f'{PROJECT_ROOT}/UnifiedKG/build/vietmedkg_paper_schema/nodes.jsonl')
EDGES_PATH = Path(f'{PROJECT_ROOT}/UnifiedKG/build/vietmedkg_paper_schema/edges.jsonl')
OUT_DIR = Path(f'{PROJECT_ROOT}/UnifiedKG/build/vietmedkg_paper_schema_linked')
OUT_DIR.mkdir(parents=True, exist_ok=True)

nodes, edges = m.build_linked_graph(NODES_PATH, EDGES_PATH)

n_disease = sum(1 for n in nodes.values() if n['entity_types'] == ['disease'])
n_linked = sum(1 for n in nodes.values() if n.get('linked'))
print(f"Total nodes: {len(nodes)} (disease: {n_disease}, linked: {n_linked}, {100*n_linked/n_disease:.1f}% of diseases)")
print(f"Edges: {len(edges)}")

with open(OUT_DIR / 'nodes.jsonl', 'w', encoding='utf-8') as f:
    for node in nodes.values():
        f.write(json.dumps(node, ensure_ascii=False) + '\n')
with open(OUT_DIR / 'edges.jsonl', 'w', encoding='utf-8') as f:
    for edge in edges:
        f.write(json.dumps(edge, ensure_ascii=False) + '\n')
print(f"Written -> {OUT_DIR}")
