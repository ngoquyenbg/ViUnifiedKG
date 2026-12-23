"""Merge VietMedKG disease nodes that are linked to the same CUI and redirect their edges."""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from pathlib import Path

BASE = Path(PROJECT_ROOT, 'VietMedKG')
NODES_PATH = BASE / 'graph_paper_schema' / 'nodes.jsonl'
EDGES_PATH = BASE / 'graph_paper_schema' / 'edges.jsonl'
OUT_DIR = BASE / 'graph_paper_schema_linked'


def build_linked_graph(nodes_path: Path, edges_path: Path):
    merged: dict[str, dict] = {}
    bundle_nodes: dict[str, dict] = {}
    id_to_key: dict[str, str] = {}

    with open(nodes_path, encoding='utf-8') as f:
        for line in f:
            node = json.loads(line)
            if node['entity_types'] != ['disease']:
                bundle_nodes[node['id']] = node
                id_to_key[node['id']] = node['id']
                continue

            cui = node.get('cui')
            key = f"cui:{cui}" if cui else node['id']
            id_to_key[node['id']] = key

            if key not in merged:
                merged[key] = {
                    'id': key, 'entity_types': ['disease'], 'paper_label': node['paper_label'],
                    'cui': None, 'umls_pref_name': '', 'text_en': '',
                    'semantic_types': [], 'linked': False,
                    'vi_terms': [], 'sources': set(),
                    'description': '', 'disease_type': '', 'cause': '',
                }
            m = merged[key]
            for vi in node.get('vi_terms', []):
                if vi not in m['vi_terms']:
                    m['vi_terms'].append(vi)
            m['sources'].update(node.get('sources', []))
            if cui and not m['cui']:
                m['cui'] = cui
                m['linked'] = True
            if not m['umls_pref_name'] and node.get('umls_pref_name'):
                m['umls_pref_name'] = node['umls_pref_name']
            if not m['text_en'] and node.get('text_en'):
                m['text_en'] = node['text_en']
            if not m['semantic_types'] and node.get('semantic_types'):
                m['semantic_types'] = node['semantic_types']
            for attr in ('description', 'disease_type', 'cause'):
                if not m.get(attr) and node.get(attr):
                    m[attr] = node[attr]

    for node in merged.values():
        node['sources'] = sorted(node['sources'])

    all_nodes = {**merged, **bundle_nodes}

    edges = []
    with open(edges_path, encoding='utf-8') as f:
        for line in f:
            e = json.loads(line)
            subj_key = id_to_key.get(e['subject_id'])
            obj_key = id_to_key.get(e['object_id'])
            if not subj_key or not obj_key:
                continue
            new_e = dict(e)
            new_e['subject_id'] = subj_key
            new_e['object_id'] = obj_key
            edges.append(new_e)

    return all_nodes, edges


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nodes, edges = build_linked_graph(NODES_PATH, EDGES_PATH)

    n_disease = sum(1 for n in nodes.values() if n['entity_types'] == ['disease'])
    n_linked = sum(1 for n in nodes.values() if n.get('linked'))
    print(f"Total nodes: {len(nodes)} (disease: {n_disease}, linked: {n_linked}, "
          f"{100 * n_linked / n_disease:.1f}% of diseases)")
    print(f"Edges: {len(edges)}")

    nodes_path = OUT_DIR / 'nodes.jsonl'
    with open(nodes_path, 'w', encoding='utf-8') as f:
        for node in nodes.values():
            f.write(json.dumps(node, ensure_ascii=False) + '\n')
    print(f"Nodes -> {nodes_path}")

    edges_path = OUT_DIR / 'edges.jsonl'
    with open(edges_path, 'w', encoding='utf-8') as f:
        for edge in edges:
            f.write(json.dumps(edge, ensure_ascii=False) + '\n')
    print(f"Edges -> {edges_path}")


if __name__ == '__main__':
    main()
