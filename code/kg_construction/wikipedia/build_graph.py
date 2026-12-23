"""Graph building blocks shared by the unified build: node registry keyed by CUI (or Vietnamese term when there is
no CUI), CUI cache loading, node enrichment, and conversion of Wikipedia and Wikidata triples into nodes and edges.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import sys
from collections import defaultdict
from pathlib import Path

BASE       = Path(PROJECT_ROOT, 'ViMedKGWiki')
DATA       = BASE / 'data'
TRIPLES_WP = BASE / 'extraction' / 'triples_flat.jsonl'
TRIPLES_WD = DATA / 'triples' / 'triples_raw_wikidata.jsonl'
CUI_SOURCES = [
    DATA / 'triples' / 'kg_missing_cuis.jsonl',
    DATA / 'entity_links' / 'wikidata_lookup.jsonl',
    DATA / 'entity_links' / 'wikipedia_linked.jsonl',
]
VI_SYNONYM = Path(f'{PROJECT_ROOT}/experiments/vi_synonym.jsonl')
ADJUDICATED = DATA / 'graph' / 'adjudicated_cui.json'
ENRICH_SOURCES = [
    Path(f'{PROJECT_ROOT}/experiments/umls_enriched_all.jsonl'),
    Path(f'{PROJECT_ROOT}/NER/VI/Conll/umls_enriched_all.jsonl'),
]
OUT_DIR    = DATA / 'graph'
OUT_DIR.mkdir(parents=True, exist_ok=True)

GENERIC_REFERENCE_TERMS = {
    'căn bệnh này', 'bệnh này', 'hội chứng này', 'rối loạn này', 'virus này',
    'vi khuẩn này', 'chứng rối loạn này', 'thuốc này', 'chứng bệnh này',
}


def is_generic_reference(vi: str) -> bool:
    return vi.lower().strip() in GENERIC_REFERENCE_TERMS


def load_cui_cache():
    cache = {}
    for path in CUI_SOURCES:
        if not path.exists():
            continue
        n = 0
        for line in open(path):
            r = json.loads(line)
            vi = r.get('vi')
            if not vi:
                continue
            if r.get('cui') or vi not in cache:
                cache[vi] = r
                n += 1
        print(f"CUI source {path.name}: {n} records")
    n_hits = sum(1 for r in cache.values() if r.get('cui'))
    print(f"CUI cache: {len(cache)} vi_terms, {n_hits} with CUI")
    return cache

def load_vi_synonym():
    m = {}
    if not VI_SYNONYM.exists():
        return m
    for line in open(VI_SYNONYM):
        s = json.loads(line)
        cui = s.get('cui')
        if not cui:
            continue
        for t in s.get('vi_terms_existing', []):
            if t:
                m.setdefault(t.lower().strip(), cui)
    return m


def build_canonical_cui(cui_cache: dict) -> dict:
    from collections import Counter
    votes        = defaultdict(Counter)
    source_cuis  = defaultdict(set)
    all_vi       = set()

    def note(entity):
        vi = (entity.get('text') or '').strip()
        if not vi or is_generic_reference(vi):
            return
        all_vi.add(vi)
        cui = entity.get('umls_cui')
        if cui and cui != 'null':
            votes[vi][cui] += 1
            source_cuis[vi].add(cui)

    for line in open(TRIPLES_WP):
        obj = json.loads(line)
        if not obj.get('biomedical'):
            continue
        note(obj['subject']); note(obj['object'])
    for line in open(TRIPLES_WD):
        obj = json.loads(line)
        if 'subject' in obj:
            note(obj['subject']); note(obj['object'])
        else:
            note(obj)

    for vi, rec in cui_cache.items():
        if rec.get('cui') and not is_generic_reference(vi):
            votes[vi][rec['cui']] += 1

    canonical = {}
    for vi, counter in votes.items():
        best = max(counter.items(),
                   key=lambda kv: (kv[1], kv[0] in source_cuis[vi], kv[0]))
        canonical[vi] = best[0]

    overrides = []
    if ADJUDICATED.exists():
        adj = json.load(open(ADJUDICATED))
        for vi, rec in adj.items():
            new_cui = rec.get('cui')
            if not new_cui:
                continue
            old = canonical.get(vi)
            if new_cui != old:
                overrides.append({'vi_term': vi, 'old_cui': old,
                                  'new_cui': new_cui, 'method': rec.get('method')})
                canonical[vi] = new_cui
    log_path = OUT_DIR / 'adjudicated_overrides.jsonl'
    with open(log_path, 'w') as f:
        for o in overrides:
            f.write(json.dumps(o, ensure_ascii=False) + '\n')
    print(f"Adjudicated override: {len(overrides)} vi_terms corrected -> {log_path.name}")
    return canonical


class NodeRegistry:
    def __init__(self, canonical_cui: dict):
        self.nodes = {}
        self.canon = canonical_cui

    def add(self, entity: dict, source: str, cui_cache: dict):
        vi = entity.get('text', '').strip()
        if not vi:
            return None

        cui = self.canon.get(vi) or ''

        if vi in cui_cache and cui_cache[vi].get('cui') == cui and cui:
            cached = cui_cache[vi]
            entity = dict(entity)
            entity['umls_cui'] = cui
            entity['umls_pref_name'] = cached.get('pref_name', '') or entity.get('umls_pref_name', '')
            if not entity.get('text_en') and cached.get('en'):
                entity['text_en'] = cached['en']
            entity['semantic_types'] = cached.get('semantic_types', []) or entity.get('semantic_types', [])
            entity['link_source'] = cached.get('source')

        qid = entity.get('qid')
        if cui and cui != 'null':
            key = f"cui:{cui}"
        elif qid:
            key = f"qid:{qid}"
        else:
            key = f"vi:{vi}"

        if key not in self.nodes:
            self.nodes[key] = {
                'id':             key,
                'cui':            None,
                'umls_pref_name': '',
                'text_en':        '',
                'semantic_types': [],
                'vi_terms':       [],
                'en_terms':       [],
                'entity_types':   set(),
                'sources':        set(),
                'link_sources':   set(),
                'qids':           set(),
                'mesh_ids':       set(),
                'icd10_codes':    set(),
            }

        node = self.nodes[key]

        if cui and cui != 'null':
            if not node['cui']:
                node['cui'] = cui
            pref = entity.get('umls_pref_name', '')
            if pref and not node['umls_pref_name']:
                node['umls_pref_name'] = pref

        en = (entity.get('text_en') or entity.get('label_en') or '').strip()
        if en:
            if not node['text_en']:
                node['text_en'] = en
            if en not in node['en_terms']:
                node['en_terms'].append(en)

        sem = entity.get('semantic_types') or []
        if sem and len(sem) > len(node['semantic_types']):
            node['semantic_types'] = sem

        if vi and vi not in node['vi_terms']:
            node['vi_terms'].append(vi)
        if entity.get('type'):
            node['entity_types'].add(entity['type'])
        node['sources'].add(source)
        if entity.get('link_source'):
            node['link_sources'].add(entity['link_source'])
        if entity.get('qid'):
            node['qids'].add(entity['qid'])
        if entity.get('mesh_id'):
            node['mesh_ids'].add(entity['mesh_id'])
        if entity.get('icd10'):
            node['icd10_codes'].add(entity['icd10'])

        return key

    def finalize(self):
        for node in self.nodes.values():
            for f in ('entity_types', 'sources', 'link_sources',
                      'qids', 'mesh_ids', 'icd10_codes'):
                node[f] = sorted(node[f])
            node['linked'] = node['cui'] is not None
        return self.nodes


def load_enrichment():
    enr = {}

    def add(cui, pref, sem, defs):
        if not cui:
            return
        e = enr.setdefault(cui, {'pref_name': '', 'semantic_types': [], 'definitions': []})
        if pref and not e['pref_name']:
            e['pref_name'] = pref
        for x in (sem or []):
            if x not in e['semantic_types']:
                e['semantic_types'].append(x)
        for x in (defs or []):
            if x and x not in e['definitions']:
                e['definitions'].append(x)

    for p in ENRICH_SOURCES:
        if p.exists():
            for l in open(p):
                o = json.loads(l)
                add(o.get('cui'), o.get('pref_name'), o.get('semantic_types'), o.get('definitions'))
    if VI_SYNONYM.exists():
        for l in open(VI_SYNONYM):
            o = json.loads(l)
            add(o.get('cui'), o.get('en_original'), o.get('semantic_types'),
                [o['definition']] if o.get('definition') else [])
    if ADJUDICATED.exists():
        for rec in json.load(open(ADJUDICATED)).values():
            add(rec.get('cui'), rec.get('pref'), None, None)
    return enr


def enrich_nodes(nodes, enr):
    n_pref = n_sem = n_def = 0
    for node in nodes.values():
        info = enr.get(node.get('cui'))
        if not info:
            continue
        if info['pref_name'] and node['umls_pref_name'] != info['pref_name']:
            node['umls_pref_name'] = info['pref_name']; n_pref += 1
        if not node['semantic_types'] and info['semantic_types']:
            node['semantic_types'] = info['semantic_types']; n_sem += 1
        if info['definitions']:
            node['definitions'] = info['definitions'][:3]; n_def += 1
    print(f"Enrichment: {n_pref} pref_name set, {n_sem} semantic_types, {n_def} definitions added")


def process_wikipedia(registry, cui_cache):
    edges = []
    skipped = 0
    for line in open(TRIPLES_WP):
        obj = json.loads(line)
        if not obj.get('biomedical'):
            skipped += 1
            continue

        subj_key = registry.add(obj['subject'], 'wikipedia', cui_cache)
        obj_key  = registry.add(obj['object'],  'wikipedia', cui_cache)
        if not subj_key or not obj_key:
            continue

        edges.append({
            'id':           obj['id'],
            'subject_id':   subj_key,
            'relation':     obj['relation'],
            'object_id':    obj_key,
            'source':       'wikipedia',
            'article_title': obj.get('article_title', ''),
            'sources':      obj.get('sources', []),
            'evidence':     obj.get('evidence', ''),
            'confidence':   obj.get('confidence'),
        })

    print(f"Wikipedia: {len(edges)} edges, {skipped} non-biomedical skipped")
    return edges


def process_wikidata(registry, cui_cache):
    edges = []
    for line in open(TRIPLES_WD):
        obj = json.loads(line)
        if 'subject' not in obj or 'object' not in obj:
            continue

        subj_key = registry.add(obj['subject'], 'wikidata', cui_cache)
        obj_key  = registry.add(obj['object'],  'wikidata', cui_cache)
        if not subj_key or not obj_key:
            continue

        edges.append({
            'id':           obj.get('id', ''),
            'subject_id':   subj_key,
            'relation':     obj['relation'],
            'object_id':    obj_key,
            'source':       'wikidata',
            'article_title': obj.get('article_title', ''),
            'sources':      obj.get('sources', []),
            'evidence':     obj.get('evidence', ''),
            'confidence':   obj.get('confidence'),
        })

    print(f"Wikidata: {len(edges)} edges")
    return edges


def main():
    cui_cache = load_cui_cache()
    canonical = build_canonical_cui(cui_cache)
    print(f"Canonical CUI map: {len(canonical)} vi_terms")
    registry  = NodeRegistry(canonical)

    wp_edges = process_wikipedia(registry, cui_cache)
    wd_edges = process_wikidata(registry, cui_cache)

    for line in open(TRIPLES_WD):
        obj = json.loads(line)
        if obj.get('kind') == 'entity':
            registry.add(obj, 'wikidata', cui_cache)

    all_edges = wp_edges + wd_edges
    nodes = registry.finalize()

    enrich_nodes(nodes, load_enrichment())

    n_with_cui = sum(1 for n in nodes.values() if n['cui'])
    n_multi_vi = sum(1 for n in nodes.values() if len(n['vi_terms']) > 1)
    n_both_src  = sum(1 for n in nodes.values() if len(n['sources']) == 2)
    print(f"\nGraph summary:")
    print(f"  Nodes: {len(nodes)}")
    print(f"    with CUI: {n_with_cui}")
    print(f"    multiple vi_terms: {n_multi_vi}")
    print(f"    in both sources: {n_both_src}")
    print(f"  Edges: {len(all_edges)}")

    nodes_path = OUT_DIR / 'nodes.jsonl'
    with open(nodes_path, 'w') as f:
        for node in nodes.values():
            f.write(json.dumps(node, ensure_ascii=False) + '\n')
    print(f"\nNodes → {nodes_path}")

    edges_path = OUT_DIR / 'edges.jsonl'
    with open(edges_path, 'w') as f:
        for edge in all_edges:
            f.write(json.dumps(edge, ensure_ascii=False) + '\n')
    print(f"Edges → {edges_path}")

    text2node = defaultdict(set)
    for node in nodes.values():
        for vi in node['vi_terms']:
            text2node[vi].add(node['id'])
        for en in node['en_terms']:
            text2node[en].add(node['id'])
    text2node = {t: sorted(ids) for t, ids in text2node.items()}
    n_ambig = sum(1 for ids in text2node.values() if len(ids) > 1)
    map_path = OUT_DIR / 'text2node.json'
    with open(map_path, 'w') as f:
        json.dump(text2node, f, ensure_ascii=False)
    print(f"text2node → {map_path}  ({len(text2node)} texts, {n_ambig} map to >1 node)")


if __name__ == '__main__':
    main()
