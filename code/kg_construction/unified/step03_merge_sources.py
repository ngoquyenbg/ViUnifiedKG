"""Merge the three sources by CUI into one graph (build_unified_graph.py, wikipedia/build_graph.py).
Output: build/full/{nodes.jsonl, edges.jsonl}.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import sys, json
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wikipedia'))
import build_graph as bg
import build_unified_graph as ug

VIMEDKGWIKI_DIR = Path(f'{PROJECT_ROOT}/ViMedKGWiki')
MERGED_DIR = Path(f'{PROJECT_ROOT}/UnifiedKG/build/merged_linked')
VMK_LINKED_DIR = Path(f'{PROJECT_ROOT}/UnifiedKG/build/vietmedkg_paper_schema_linked')
OUT_DIR = Path(f'{PROJECT_ROOT}/UnifiedKG/build/full')
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRIPLES_WP = VIMEDKGWIKI_DIR / 'extraction' / 'triples_flat.jsonl'
TRIPLES_WD = VIMEDKGWIKI_DIR / 'data' / 'triples' / 'triples_raw_wikidata.jsonl'
VIETMEDKG_NODES = VMK_LINKED_DIR / 'nodes.jsonl'
VIETMEDKG_EDGES = VMK_LINKED_DIR / 'edges.jsonl'

CUI_SOURCES = [
    VIMEDKGWIKI_DIR / 'data' / 'entity_links' / 'wikidata_lookup.jsonl',
    MERGED_DIR / 'vietmedkg_linked_merged.jsonl',
    MERGED_DIR / 'wikipedia_linked_merged.jsonl',
]

bg.TRIPLES_WP = TRIPLES_WP
bg.TRIPLES_WD = TRIPLES_WD
bg.CUI_SOURCES = CUI_SOURCES
bg.OUT_DIR = OUT_DIR

cui_cache = bg.load_cui_cache()
print(f"cui_cache: {len(cui_cache)} vi_terms")

canonical = ug.build_unified_canonical_cui(TRIPLES_WP, TRIPLES_WD, VIETMEDKG_NODES, cui_cache)
print(f"Canonical CUI map: {len(canonical)} vi_terms")
registry = bg.NodeRegistry(canonical)

wp_edges = bg.process_wikipedia(registry, cui_cache)
wd_edges = bg.process_wikidata(registry, cui_cache)

for line in open(TRIPLES_WD):
    obj = json.loads(line)
    if obj.get('kind') == 'entity':
        registry.add(obj, 'wikidata', cui_cache)

import types

def process_vietmedkg_fixed(registry, cui_cache, nodes_path, edges_path):
    BUNDLE_TYPES = {'treatment', 'symptom', 'medicine', 'advice'}
    BUNDLE_RELATIONS = {'HAS_TREATMENT', 'HAS_SYMPTOM', 'USE_MEDICINE', 'HAS_ADVICE'}
    id_to_key = {}
    bundle_attrs_by_id = {}
    with open(nodes_path, encoding='utf-8') as f:
        for line in f:
            node = json.loads(line)
            vi_terms = node.get('vi_terms') or []
            if not vi_terms:
                continue
            raw_etype = (node.get('entity_types') or [''])[0]
            if raw_etype in BUNDLE_TYPES:
                bundle_attrs_by_id[node['id']] = {
                    attr: node[attr] for attr in ug.VIETMEDKG_SCALAR_ATTRS
                    if node.get(attr)
                }
                continue
            etype = ug.VIETMEDKG_TYPE_MAP.get(raw_etype, raw_etype)
            text_en = node.get('text_en', '')
            primary = {'text': vi_terms[0], 'type': etype, 'text_en': text_en}
            key = registry.add(primary, 'vietmedkg', cui_cache)
            if key:
                id_to_key[node['id']] = key
                node_obj = registry.nodes[key]
                for extra_vi in vi_terms[1:]:
                    if extra_vi and extra_vi not in node_obj['vi_terms']:
                        node_obj['vi_terms'].append(extra_vi)
                for attr in ug.VIETMEDKG_SCALAR_ATTRS:
                    val = node.get(attr)
                    if val and not node_obj.get(attr):
                        node_obj[attr] = val

    n_folded = 0
    with open(edges_path, encoding='utf-8') as f:
        for line in f:
            e = json.loads(line)
            if e['relation'] not in BUNDLE_RELATIONS:
                continue
            attrs = bundle_attrs_by_id.get(e['object_id'])
            if not attrs:
                continue
            dis_key = id_to_key.get(e['subject_id'])
            if not dis_key:
                continue
            dis_node = registry.nodes[dis_key]
            for attr, val in attrs.items():
                if val and not dis_node.get(attr):
                    dis_node[attr] = val
            n_folded += 1
    print(f"VietMedKG: folded {n_folded} bundle nodes' scalar fields onto their disease node")

    edges = []
    with open(edges_path, encoding='utf-8') as f:
        for line in f:
            e = json.loads(line)
            if e['relation'] in BUNDLE_RELATIONS:
                continue
            subj_key = id_to_key.get(e['subject_id'])
            obj_key = id_to_key.get(e['object_id'])
            if not subj_key or not obj_key:
                continue
            relation = ug.VIETMEDKG_RELATION_MAP.get(e['relation'], e['relation'])
            edges.append({
                'id': e['id'], 'subject_id': subj_key, 'relation': relation,
                'object_id': obj_key, 'source': 'vietmedkg',
                'article_title': e.get('article_title', ''),
                'sources': e.get('sources', []), 'evidence': e.get('evidence', ''),
                'confidence': e.get('confidence'),
            })
    print(f"VietMedKG: {len(edges)} edges")
    return edges

vmk_edges = process_vietmedkg_fixed(registry, cui_cache, VIETMEDKG_NODES, VIETMEDKG_EDGES)

all_edges = wp_edges + wd_edges + vmk_edges
nodes = registry.finalize()
bg.enrich_nodes(nodes, bg.load_enrichment())

n_with_cui = sum(1 for n in nodes.values() if n['cui'])
n_multi_src = sum(1 for n in nodes.values() if len(n['sources']) > 1)
print(f"\nGraph summary:")
print(f"  Nodes: {len(nodes)}  (with CUI: {n_with_cui}, multi-source: {n_multi_src})")
print(f"  Edges: {len(all_edges)}  (wikipedia: {len(wp_edges)}, wikidata: {len(wd_edges)}, vietmedkg: {len(vmk_edges)})")

with open(OUT_DIR / 'nodes.jsonl', 'w', encoding='utf-8') as f:
    for node in nodes.values():
        f.write(json.dumps(node, ensure_ascii=False) + '\n')
with open(OUT_DIR / 'edges.jsonl', 'w', encoding='utf-8') as f:
    for edge in all_edges:
        f.write(json.dumps(edge, ensure_ascii=False) + '\n')

text2node = defaultdict(set)
for node in nodes.values():
    for vi in node['vi_terms']:
        text2node[vi].add(node['id'])
    for en in node['en_terms']:
        text2node[en].add(node['id'])
text2node = {t: sorted(ids) for t, ids in text2node.items()}
with open(OUT_DIR / 'text2node.json', 'w', encoding='utf-8') as f:
    json.dump(text2node, f, ensure_ascii=False)

print(f"Written -> {OUT_DIR}")
