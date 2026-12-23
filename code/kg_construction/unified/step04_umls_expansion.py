"""Stage 4, one-hop expansion. Every concept directly related in MRREL to a node with a CUI is added with the
corresponding relation. Only relations from seven vocabularies are used (SNOMED CT, MeSH, RxNorm, ICD-10-CM, NCI
Thesaurus, MED-RT, OMIM).
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')
CUI_ONLY_DIR = BASE / 'dedup' / 'cui_only'
OUT_DIR = BASE / 'dedup' / 'umls_expanded'
OUT_DIR.mkdir(parents=True, exist_ok=True)

UMLS_DIR = Path(f'{PROJECT_ROOT}/UMLS/downloads')
MRREL_PATH = UMLS_DIR / 'MRREL.RRF'
MRCONSO_PATH = UMLS_DIR / 'MRCONSO.RRF'
MRSTY_PATH = UMLS_DIR / 'MRSTY.RRF'

REPUTABLE_SABS = {'SNOMEDCT_US', 'MSH', 'RXNORM', 'ICD10CM', 'NCI', 'MED-RT', 'OMIM'}

RELA_TO_RELATION = {
    'isa': 'is_a', 'inverse_isa': 'is_a',
    'has_finding_site': 'part_of', 'finding_site_of': 'part_of',
    'disease_has_primary_anatomic_site': 'part_of',
    'disease_has_associated_anatomic_site': 'part_of',
    'has_part': 'part_of', 'part_of': 'part_of',
    'has_associated_finding': 'has_finding', 'associated_finding_of': 'has_finding',
    'has_manifestation': 'has_finding', 'manifestation_of': 'has_finding',
    'disease_may_have_finding': 'has_finding',
    'has_associated_morphology': 'has_finding', 'associated_morphology_of': 'has_finding',
    'has_causative_agent': 'caused_by', 'causative_agent_of': 'caused_by',
    'pathological_process_of': 'caused_by',
    'may_treat': 'treated_by_drug', 'may_be_treated_by': 'treated_by_drug',
    'has_contraindicated_drug': 'contraindicated_for',
    'contraindicated_with_disease': 'contraindicated_for',
    'may_prevent': 'prevention_mentions', 'may_be_prevented_by': 'prevention_mentions',
}

SOURCE_PRIORITY = [
    'SNOMEDCT_US', 'MSH', 'ICD10CM', 'ICD10', 'ICD9CM', 'RXNORM', 'MTH',
    'NCI', 'LNC', 'CPT', 'HPO', 'OMIM', 'MDR', 'MED-RT',
]


def source_rank(src):
    try:
        return SOURCE_PRIORITY.index(src)
    except ValueError:
        return 500


def main():
    nodes = {}
    with open(CUI_ONLY_DIR / 'nodes.jsonl', encoding='utf-8') as f:
        for line in f:
            n = json.loads(line)
            nodes[n['id']] = n
    edges = []
    with open(CUI_ONLY_DIR / 'edges.jsonl', encoding='utf-8') as f:
        for line in f:
            edges.append(json.loads(line))

    existing_cuis = {n['cui'] for n in nodes.values()}
    print(f'Base graph: {len(nodes):,} nodes, {len(edges):,} edges, {len(existing_cuis):,} distinct CUIs')

    print('Scanning MRREL.RRF (66.2M rows)...')
    new_edges_raw = []
    touched_cuis = set()
    n_lines = 0
    n_matched = 0
    with open(MRREL_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            n_lines += 1
            if n_lines % 10_000_000 == 0:
                print(f'  ...{n_lines:,} scanned, {n_matched:,} matched so far')
            parts = line.rstrip('\n').split('|')
            if len(parts) < 11:
                continue
            sab = parts[10]
            if sab not in REPUTABLE_SABS:
                continue
            rela = parts[7]
            relation = RELA_TO_RELATION.get(rela)
            if not relation:
                continue
            cui1, cui2 = parts[0], parts[4]
            if cui1 not in existing_cuis and cui2 not in existing_cuis:
                continue
            if cui1 == cui2:
                continue
            new_edges_raw.append((cui1, cui2, relation, rela, sab))
            touched_cuis.add(cui1)
            touched_cuis.add(cui2)
            n_matched += 1
    print(f'MRREL scan done: {n_lines:,} lines, {n_matched:,} matching rows, '
          f'{len(touched_cuis):,} distinct CUIs touched')

    brand_new_cuis = touched_cuis - existing_cuis
    print(f'Brand-new CUIs to add as nodes: {len(brand_new_cuis):,}')

    print('Scanning MRCONSO.RRF for new-CUI preferred names...')
    name_by_cui = {}
    name_source = {}
    n_lines2 = 0
    with open(MRCONSO_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            n_lines2 += 1
            if n_lines2 % 5_000_000 == 0:
                print(f'  ...{n_lines2:,} MRCONSO lines scanned')
            parts = line.rstrip('\n').split('|')
            if len(parts) < 15 or parts[1] != 'ENG':
                continue
            cui = parts[0]
            if cui not in brand_new_cuis:
                continue
            sab, string = parts[11], parts[14]
            if cui not in name_by_cui or source_rank(sab) < source_rank(name_source[cui]):
                name_by_cui[cui] = string
                name_source[cui] = sab
    print(f'Names found for {len(name_by_cui):,}/{len(brand_new_cuis):,} new CUIs')

    print('Scanning MRSTY.RRF for semantic types...')
    sty_by_cui = defaultdict(list)
    with open(MRSTY_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.rstrip('\n').split('|')
            if len(parts) < 4:
                continue
            cui = parts[0]
            if cui in brand_new_cuis:
                sty_by_cui[cui].append(parts[3])

    n_new_nodes = 0
    n_no_name = 0
    for cui in brand_new_cuis:
        name = name_by_cui.get(cui)
        if not name:
            n_no_name += 1
            continue
        new_id = f'cui:{cui}'
        nodes[new_id] = {
            'id': new_id, 'cui': cui, 'umls_pref_name': name,
            'text_en': name.lower(), 'semantic_types': sty_by_cui.get(cui, []),
            'vi_terms': [], 'en_terms': [name],
            'entity_types': ['UMLS'], 'sources': ['umls_expansion'],
            'link_sources': ['umls_expansion:mrrel_1hop'],
            'qids': [], 'mesh_ids': [], 'icd10_codes': [], 'linked': True,
        }
        n_new_nodes += 1

    print(f'New nodes created: {n_new_nodes:,} (skipped {n_no_name:,} new CUIs with no ENG name found)')

    seen_edges = {(e['subject_id'], e['relation'], e['object_id']) for e in edges}
    n_new_edges = 0
    n_skipped_no_node = 0
    for cui1, cui2, relation, rela, sab in new_edges_raw:
        s_id, o_id = f'cui:{cui1}', f'cui:{cui2}'
        if s_id not in nodes or o_id not in nodes:
            n_skipped_no_node += 1
            continue
        key = (s_id, relation, o_id)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        edges.append({
            'id': f'umls:{cui1}:{relation}:{cui2}', 'subject_id': s_id, 'relation': relation,
            'object_id': o_id, 'source': 'umls_expansion',
            'article_title': '', 'sources': [sab], 'evidence': rela, 'confidence': None,
        })
        n_new_edges += 1

    print(f'New edges added: {n_new_edges:,} (skipped {n_skipped_no_node:,} -- endpoint had no name)')

    with open(OUT_DIR / 'nodes.jsonl', 'w', encoding='utf-8') as f:
        for n in nodes.values():
            f.write(json.dumps(n, ensure_ascii=False) + '\n')
    with open(OUT_DIR / 'edges.jsonl', 'w', encoding='utf-8') as f:
        for e in edges:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')

    text2node = defaultdict(set)
    for n in nodes.values():
        for vi in n['vi_terms']:
            text2node[vi].add(n['id'])
        for en in n['en_terms']:
            text2node[en].add(n['id'])
    text2node = {t: sorted(ids) for t, ids in text2node.items()}
    with open(OUT_DIR / 'text2node.json', 'w', encoding='utf-8') as f:
        json.dump(text2node, f, ensure_ascii=False)

    stats = {
        'base_nodes': len(nodes) - n_new_nodes, 'base_edges': len(edges) - n_new_edges,
        'new_nodes': n_new_nodes, 'new_edges': n_new_edges,
        'new_cuis_no_name_skipped': n_no_name,
        'final_nodes': len(nodes), 'final_edges': len(edges),
        'mrrel_rows_scanned': n_lines, 'mrrel_rows_matched': n_matched,
    }
    with open(BASE / 'dedup' / 'umls_expansion_stats.json', 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f'\nFinal umls_expanded/: {len(nodes):,} nodes, {len(edges):,} edges')
    print(f'Written -> {OUT_DIR}')


if __name__ == '__main__':
    main()
