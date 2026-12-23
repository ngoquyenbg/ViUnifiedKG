"""Build the VietMedKG graph with prevention entities and CUIs from the linking output.
Output: build/vietmedkg_paper_schema/.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import sys, json
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vietmedkg'))
import build_vietmedkg_paper_schema as m

MERGED_LINKED = Path(f'{PROJECT_ROOT}/UnifiedKG/build/merged_linked/vietmedkg_linked_merged.jsonl')
OUT_DIR = Path(f'{PROJECT_ROOT}/UnifiedKG/build/vietmedkg_paper_schema')
OUT_DIR.mkdir(parents=True, exist_ok=True)

reg = m.Registry()
edges = m.extract(reg)
nodes = reg.nodes
n_prevention = m.apply_prevention_extraction(reg, edges)
print(f"Prevention extraction: {n_prevention} advice bundles enriched")

n_backfilled = m.backfill_cui(nodes, linked_path=MERGED_LINKED)
print(f"CUI backfill (from MERGED linked file): {n_backfilled} nodes linked")

n_with_cui = sum(1 for n in nodes.values() if n.get('cui'))
print(f"Total nodes: {len(nodes)}  (with CUI: {n_with_cui})")
print(f"Total edges: {len(edges)}")

m.write_jsonl(OUT_DIR / 'nodes.jsonl', nodes.values())
m.write_jsonl(OUT_DIR / 'edges.jsonl', edges)
print(f"Written -> {OUT_DIR}")
