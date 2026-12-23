"""Functions for merging Wikipedia, Wikidata and VietMedKG into one graph. A canonical CUI is chosen for every
Vietnamese term by voting over all sources (the CUI assigned most often wins), then terms with the same CUI are
merged into one node.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

VIMEDKGWIKI_DIR = Path(f'{PROJECT_ROOT}/ViMedKGWiki')
VIETMEDKG_DIR = Path(f'{PROJECT_ROOT}/VietMedKG')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wikipedia'))
import build_graph as bg

BASE = Path(PROJECT_ROOT, 'UnifiedKG')
OUT_DIR = BASE / 'graph'
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRIPLES_WP = VIMEDKGWIKI_DIR / 'extraction' / 'triples_flat.jsonl'
TRIPLES_WD = VIMEDKGWIKI_DIR / 'data' / 'triples' / 'triples_raw_wikidata.jsonl'
VIETMEDKG_NODES = VIETMEDKG_DIR / 'graph_paper_schema_linked' / 'nodes.jsonl'
VIETMEDKG_EDGES = VIETMEDKG_DIR / 'graph_paper_schema_linked' / 'edges.jsonl'

CUI_SOURCES = [
    VIMEDKGWIKI_DIR / 'data' / 'entity_links' / 'wikidata_lookup.jsonl',
    VIETMEDKG_DIR / 'data' / 'linked' / 'vietmedkg_linked.jsonl',
    VIMEDKGWIKI_DIR / 'data' / 'entity_links' / 'wikipedia_linked.jsonl',
]

VIETMEDKG_TYPE_MAP = {
    'disease': 'Disease',
    'symptom': 'Finding',
    'treatment': 'TherapeuticProcedure',
    'medicine': 'Drug',
}
VIETMEDKG_RELATION_MAP = {
    'HAS_SYMPTOM': 'has_finding',
    'HAS_TREATMENT': 'treated_by_procedure',
    'USE_MEDICINE': 'treated_by_drug',
    'IS_LINKED_WITH': 'associated_with',
    'HAS_ADVICE': 'has_advice',
}

VIETMEDKG_SCALAR_ATTRS = [
    'description', 'disease_type', 'cause',
    'cure_method', 'cure_department', 'cure_probability',
    'disease_symptom', 'check_method', 'people_easy_get',
    'drug_common', 'drug_detail', 'drug_recommend',
    'nutrition_do_eat', 'nutrition_not_eat', 'nutrition_recommend_meal',
    'disease_prevention',
]

bg.TRIPLES_WP = TRIPLES_WP
bg.TRIPLES_WD = TRIPLES_WD
bg.CUI_SOURCES = CUI_SOURCES
bg.OUT_DIR = OUT_DIR


def build_unified_canonical_cui(triples_wp_path: Path, triples_wd_path: Path,
                                 vietmedkg_nodes_path: Path, cui_cache: dict) -> dict:
    votes = defaultdict(Counter)
    source_cuis = defaultdict(set)

    def note(entity):
        vi = (entity.get('text') or '').strip()
        if not vi or bg.is_generic_reference(vi):
            return
        cui = entity.get('umls_cui')
        if cui and cui != 'null':
            votes[vi][cui] += 1
            source_cuis[vi].add(cui)

    for line in open(triples_wp_path):
        obj = json.loads(line)
        if not obj.get('biomedical'):
            continue
        note(obj['subject']); note(obj['object'])
    for line in open(triples_wd_path):
        obj = json.loads(line)
        if 'subject' in obj:
            note(obj['subject']); note(obj['object'])
        else:
            note(obj)
    for line in open(vietmedkg_nodes_path):
        node = json.loads(line)
        cui = node.get('cui')
        for vi in node.get('vi_terms', []):
            note({'text': vi, 'umls_cui': cui})

    for vi, rec in cui_cache.items():
        if rec.get('cui') and not bg.is_generic_reference(vi):
            votes[vi][rec['cui']] += 1

    canonical = {}
    for vi, counter in votes.items():
        best = max(counter.items(),
                   key=lambda kv: (kv[1], kv[0] in source_cuis[vi], kv[0]))
        canonical[vi] = best[0]
    return canonical


def process_vietmedkg(registry, cui_cache: dict, nodes_path: Path, edges_path: Path) -> list[dict]:
    id_to_key = {}
    with open(nodes_path, encoding='utf-8') as f:
        for line in f:
            node = json.loads(line)
            vi_terms = node.get('vi_terms') or []
            if not vi_terms:
                continue
            raw_etype = (node.get('entity_types') or [''])[0]
            etype = VIETMEDKG_TYPE_MAP.get(raw_etype, raw_etype)
            text_en = node.get('text_en', '')
            is_bundle = raw_etype != 'disease'
            primary_text = node['id'] if is_bundle else vi_terms[0]
            primary = {'text': primary_text, 'type': etype, 'text_en': text_en}
            key = registry.add(primary, 'vietmedkg', cui_cache)
            if key:
                id_to_key[node['id']] = key
                node_obj = registry.nodes[key]
                if is_bundle:
                    node_obj['vi_terms'] = list(vi_terms)
                else:
                    for extra_vi in vi_terms[1:]:
                        if extra_vi and extra_vi not in node_obj['vi_terms']:
                            node_obj['vi_terms'].append(extra_vi)
                for attr in VIETMEDKG_SCALAR_ATTRS:
                    val = node.get(attr)
                    if val and not node_obj.get(attr):
                        node_obj[attr] = val

    edges = []
    with open(edges_path, encoding='utf-8') as f:
        for line in f:
            e = json.loads(line)
            subj_key = id_to_key.get(e['subject_id'])
            obj_key = id_to_key.get(e['object_id'])
            if not subj_key or not obj_key:
                continue
            relation = VIETMEDKG_RELATION_MAP.get(e['relation'], e['relation'])
            edges.append({
                'id': e['id'], 'subject_id': subj_key, 'relation': relation,
                'object_id': obj_key, 'source': 'vietmedkg',
                'article_title': e.get('article_title', ''),
                'sources': e.get('sources', []), 'evidence': e.get('evidence', ''),
                'confidence': e.get('confidence'),
            })
    print(f"VietMedKG: {len(edges)} edges")
    return edges


def main():
    cui_cache = bg.load_cui_cache()
    canonical = build_unified_canonical_cui(TRIPLES_WP, TRIPLES_WD, VIETMEDKG_NODES, cui_cache)
    print(f"Canonical CUI map: {len(canonical)} vi_terms")
    registry = bg.NodeRegistry(canonical)

    wp_edges = bg.process_wikipedia(registry, cui_cache)
    wd_edges = bg.process_wikidata(registry, cui_cache)

    for line in open(TRIPLES_WD):
        obj = json.loads(line)
        if obj.get('kind') == 'entity':
            registry.add(obj, 'wikidata', cui_cache)

    vmk_edges = process_vietmedkg(registry, cui_cache, VIETMEDKG_NODES, VIETMEDKG_EDGES)

    all_edges = wp_edges + wd_edges + vmk_edges
    nodes = registry.finalize()
    bg.enrich_nodes(nodes, bg.load_enrichment())

    n_with_cui = sum(1 for n in nodes.values() if n['cui'])
    n_multi_src = sum(1 for n in nodes.values() if len(n['sources']) > 1)
    print(f"\nGraph summary:")
    print(f"  Nodes: {len(nodes)}  (with CUI: {n_with_cui}, multi-source: {n_multi_src})")
    print(f"  Edges: {len(all_edges)}  (wikipedia: {len(wp_edges)}, "
          f"wikidata: {len(wd_edges)}, vietmedkg: {len(vmk_edges)})")

    nodes_path = OUT_DIR / 'nodes.jsonl'
    with open(nodes_path, 'w', encoding='utf-8') as f:
        for node in nodes.values():
            f.write(json.dumps(node, ensure_ascii=False) + '\n')
    print(f"Nodes -> {nodes_path}")

    edges_path = OUT_DIR / 'edges.jsonl'
    with open(edges_path, 'w', encoding='utf-8') as f:
        for edge in all_edges:
            f.write(json.dumps(edge, ensure_ascii=False) + '\n')
    print(f"Edges -> {edges_path}")

    text2node = defaultdict(set)
    for node in nodes.values():
        for vi in node['vi_terms']:
            text2node[vi].add(node['id'])
        for en in node['en_terms']:
            text2node[en].add(node['id'])
    text2node = {t: sorted(ids) for t, ids in text2node.items()}
    map_path = OUT_DIR / 'text2node.json'
    with open(map_path, 'w', encoding='utf-8') as f:
        json.dump(text2node, f, ensure_ascii=False)
    print(f"text2node -> {map_path} ({len(text2node)} texts)")


if __name__ == '__main__':
    main()
