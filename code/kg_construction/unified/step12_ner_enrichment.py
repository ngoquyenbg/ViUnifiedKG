"""Stage 4, entities from NER training sets. Gold entities of the training splits of ViMedNER, ViMQ, VietMed-NER
and the Vietnamese n2c2 2010 are linked to UMLS. An entity whose CUI is already in the graph becomes a new term of
that node, otherwise it becomes a new node. Entities without a CUI are not used.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')
UMLS_EXPANDED_DIR = BASE / 'dedup' / 'umls_expanded'
OUT_DIR = BASE / 'dedup' / 'ner_enriched'
OUT_DIR.mkdir(parents=True, exist_ok=True)

NER_ROOT = Path(f'{PROJECT_ROOT}/experiments')
N2C2_DIR = NER_ROOT / 'n2c2'
VI_SYNONYM_PATH = NER_ROOT / 'vi_synonym.jsonl'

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


STY_TO_TYPE = {}
for s in ['Disease or Syndrome', 'Neoplastic Process', 'Mental or Behavioral Dysfunction',
          'Congenital Abnormality', 'Acquired Abnormality', 'Pathologic Function',
          'Anatomical Abnormality', 'Cell or Molecular Dysfunction',
          'Experimental Model of Disease']:
    STY_TO_TYPE[s] = 'Disease'
for s in ['Sign or Symptom', 'Finding', 'Laboratory or Test Result', 'Clinical Attribute']:
    STY_TO_TYPE[s] = 'Finding'
for s in ['Bacterium', 'Virus', 'Fungus', 'Plant', 'Eukaryote', 'Fish', 'Bird', 'Mammal',
          'Reptile', 'Amphibian', 'Archaeon', 'Rickettsia or Chlamydia', 'Invertebrate',
          'Animal', 'Alga']:
    STY_TO_TYPE[s] = 'Pathogen'
for s in ['Pharmacologic Substance', 'Organic Chemical', 'Inorganic Chemical', 'Antibiotic',
          'Biologically Active Substance', 'Amino Acid, Peptide, or Protein', 'Clinical Drug',
          'Immunologic Factor', 'Hormone', 'Enzyme', 'Vitamin']:
    STY_TO_TYPE[s] = 'Drug'
for s in ['Body Part, Organ, or Organ Component', 'Tissue', 'Cell', 'Cell Component',
          'Body System', 'Anatomical Structure', 'Body Space or Junction',
          'Body Location or Region', 'Body Substance', 'Embryonic Structure']:
    STY_TO_TYPE[s] = 'Anatomy'
STY_TO_TYPE['Diagnostic Procedure'] = 'DiagnosticTest'
STY_TO_TYPE['Laboratory Procedure'] = 'DiagnosticTest'
STY_TO_TYPE['Therapeutic or Preventive Procedure'] = 'TherapeuticProcedure'
STY_TO_TYPE['Food'] = 'Food'

LABEL_FALLBACK_TYPE = {
    'Problem': 'Finding', 'Test': 'DiagnosticTest', 'Treatment': 'TherapeuticProcedure',
    'SYMPTOM_AND_DISEASE': 'Finding', 'MEDICAL_PROCEDURE': 'TherapeuticProcedure', 'DRUG': 'Drug',
    'DISEASE': 'Disease', 'SYMPTOM': 'Finding', 'CAUSE': 'Pathogen', 'DIAGNOSTIC': 'DiagnosticTest',
    'DISEASESYMTOM': 'Finding', 'DRUGCHEMICAL': 'Drug', 'DIAGNOSTICS': 'DiagnosticTest',
    'PREVENTIVEMED': 'TherapeuticProcedure', 'SURGERY': 'TherapeuticProcedure',
    'MEDDEVICETECHNIQUE': 'TherapeuticProcedure',
}


def norm_vi(term):
    return ' '.join(term.lower().replace('_', ' ').split())


def build_vi_term2cui():
    term2cui = {}
    for line in open(VI_SYNONYM_PATH, encoding='utf-8'):
        d = json.loads(line)
        cui = d.get('cui')
        if not cui:
            continue
        for vi_list in [d.get('vi_terms_existing', []), d.get('vi_translate', [])]:
            if isinstance(vi_list, str):
                vi_list = [vi_list]
            for term in vi_list or []:
                if term:
                    term2cui.setdefault(norm_vi(term), cui)
    return term2cui


def build_en_term2cui():
    term2cui = {}
    for line in open(N2C2_DIR / 'n2c2_umls_enriched.jsonl', encoding='utf-8'):
        d = json.loads(line)
        if d.get('cui'):
            term2cui[d['en_term'].lower().strip()] = d['cui']
    return term2cui


def collect_n2c2_entities(en_term2cui):
    vi_path = N2C2_DIR / 'n2c2_2010_train_vi_fixed_wseg_split.jsonl'
    en_path = N2C2_DIR / 'n2c2_2010_train_en.jsonl'
    en_by_line = []
    for line in open(en_path, encoding='utf-8'):
        r = json.loads(line)
        en_by_line.append({e['id']: e.get('en_term', '') for e in r.get('entities', [])})

    out = []
    for i, line in enumerate(open(vi_path, encoding='utf-8')):
        rec = json.loads(line)
        tokens = rec.get('vi_sentence_str', '').split()
        en_ents = en_by_line[i] if i < len(en_by_line) else {}
        for e in rec.get('entities', []):
            en_term = en_ents.get(e['id'], '').lower().strip()
            cui = en_term2cui.get(en_term)
            if not cui:
                continue
            s, e_idx = e.get('vi_start_token_idx', 0), e.get('vi_end_token_idx', 0)
            surface = norm_vi(' '.join(tokens[s:e_idx + 1]))
            if surface:
                out.append((cui, surface, e['label']))
    return out


def collect_transition_ner_entities(train_path, vi_term2cui):
    out = []
    for line in open(train_path, encoding='utf-8'):
        rec = json.loads(line)
        words = rec.get('vi_sentence_str', '').lower().split()
        for e in rec.get('entities', []):
            s, e_idx = e.get('vi_start_token_idx', 0), e.get('vi_end_token_idx', 0)
            surface = norm_vi(' '.join(words[s:e_idx + 1]))
            cui = vi_term2cui.get(surface)
            if cui:
                out.append((cui, surface, e['label']))
    return out


def main():
    print('Loading base graph (umls_expanded/)...')
    nodes = {}
    with open(UMLS_EXPANDED_DIR / 'nodes.jsonl', encoding='utf-8') as f:
        for line in f:
            n = json.loads(line)
            nodes[n['id']] = n
    edges = []
    with open(UMLS_EXPANDED_DIR / 'edges.jsonl', encoding='utf-8') as f:
        for line in f:
            edges.append(json.loads(line))
    existing_cuis = {n['cui'] for n in nodes.values() if n.get('cui')}
    print(f'  base: {len(nodes):,} nodes, {len(edges):,} edges, {len(existing_cuis):,} distinct CUIs')

    print('Building CUI-resolution gazetteers...')
    vi_term2cui = build_vi_term2cui()
    en_term2cui = build_en_term2cui()
    print(f'  vi_term2cui: {len(vi_term2cui):,} terms   en_term2cui: {len(en_term2cui):,} terms')

    print('Collecting TRAIN-split gold entities per dataset...')
    per_dataset = {
        'n2c2': collect_n2c2_entities(en_term2cui),
        'vimedner': collect_transition_ner_entities(
            NER_ROOT / 'vimedner' / 'train_fixed_verified_wseg.jsonl', vi_term2cui),
        'vietmedner': collect_transition_ner_entities(
            NER_ROOT / 'VietMedNer' / 'train_fixed_verified_wseg.jsonl', vi_term2cui),
        'vimq': collect_transition_ner_entities(
            NER_ROOT / 'vimq' / 'train_fixed_verified_wseg.jsonl', vi_term2cui),
    }
    for ds, ents in per_dataset.items():
        print(f'  {ds}: {len(ents):,} CUI-linked entity mentions')

    cui_surfaces = defaultdict(set)
    cui_labels = defaultdict(Counter)
    cui_datasets = defaultdict(set)
    for ds, ents in per_dataset.items():
        for cui, surface, label in ents:
            cui_surfaces[cui].add(surface)
            cui_labels[cui][label] += 1
            cui_datasets[cui].add(ds)

    entity_cuis = set(cui_surfaces.keys())
    print(f'\nDistinct CUIs across all 4 train splits: {len(entity_cuis):,}')

    print('Scanning MRSTY.RRF for entity-CUI semantic types...')
    sty_by_cui = defaultdict(list)
    with open(MRSTY_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.rstrip('\n').split('|')
            if len(parts) < 4:
                continue
            if parts[0] in entity_cuis:
                sty_by_cui[parts[0]].append(parts[3])

    def entity_type_for(cui):
        for sty in sty_by_cui.get(cui, []):
            if sty in STY_TO_TYPE:
                return STY_TO_TYPE[sty]
        top_label = cui_labels[cui].most_common(1)[0][0] if cui_labels[cui] else None
        return LABEL_FALLBACK_TYPE.get(top_label)

    n_merged = n_new_vi_terms_added = 0
    brand_new_entity_cuis = set()
    for cui in entity_cuis:
        node_id = f'cui:{cui}'
        etype = entity_type_for(cui)
        if cui in existing_cuis:
            n = nodes[node_id]
            existing_norm = {norm_vi(t) for t in n.get('vi_terms', [])}
            added_any = False
            for surface in cui_surfaces[cui]:
                if surface not in existing_norm:
                    n.setdefault('vi_terms', []).append(surface)
                    existing_norm.add(surface)
                    n_new_vi_terms_added += 1
                    added_any = True
            if etype and etype not in (n.get('entity_types') or []):
                n.setdefault('entity_types', []).append(etype)
            if added_any:
                n.setdefault('link_sources', []).append(
                    f'ner_train_entities:{"+".join(sorted(cui_datasets[cui]))}')
            n_merged += 1
        else:
            brand_new_entity_cuis.add(cui)

    print(f'Merged into existing nodes (by CUI): {n_merged:,} '
          f'(+{n_new_vi_terms_added:,} new vi_terms added)')
    print(f'Brand-new entity CUIs (not in base graph): {len(brand_new_entity_cuis):,}')

    print('Scanning MRREL.RRF (1-hop walk seeded from entity CUIs)...')
    new_edges_raw = []
    touched_cuis = set()
    n_lines = n_matched = 0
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
            if cui1 not in entity_cuis and cui2 not in entity_cuis:
                continue
            if cui1 == cui2:
                continue
            new_edges_raw.append((cui1, cui2, relation, rela, sab))
            touched_cuis.add(cui1)
            touched_cuis.add(cui2)
            n_matched += 1
    print(f'MRREL scan done: {n_lines:,} lines, {n_matched:,} matching rows, '
          f'{len(touched_cuis):,} distinct CUIs touched')

    all_new_cuis = (brand_new_entity_cuis | touched_cuis) - existing_cuis
    print(f'Total brand-new CUIs needing a node (entities + MRREL neighbors): {len(all_new_cuis):,}')

    print('Scanning MRCONSO.RRF for new-CUI preferred names...')
    name_by_cui, name_source = {}, {}
    with open(MRCONSO_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.rstrip('\n').split('|')
            if len(parts) < 15 or parts[1] != 'ENG':
                continue
            cui = parts[0]
            if cui not in all_new_cuis:
                continue
            sab, string = parts[11], parts[14]
            if cui not in name_by_cui or source_rank(sab) < source_rank(name_source[cui]):
                name_by_cui[cui] = string
                name_source[cui] = sab
    print(f'Names found for {len(name_by_cui):,}/{len(all_new_cuis):,} new CUIs')

    print('Scanning MRSTY.RRF for new-CUI semantic types (non-entity neighbors)...')
    neighbor_only_cuis = all_new_cuis - entity_cuis
    with open(MRSTY_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.rstrip('\n').split('|')
            if len(parts) < 4:
                continue
            if parts[0] in neighbor_only_cuis:
                sty_by_cui[parts[0]].append(parts[3])

    n_new_entity_nodes = n_new_neighbor_nodes = n_no_name = 0
    for cui in all_new_cuis:
        name = name_by_cui.get(cui)
        if not name:
            n_no_name += 1
            continue
        new_id = f'cui:{cui}'
        is_entity = cui in entity_cuis
        etype = entity_type_for(cui) if is_entity else None
        nodes[new_id] = {
            'id': new_id, 'cui': cui, 'umls_pref_name': name,
            'text_en': name.lower(),
            'semantic_types': sty_by_cui.get(cui, []),
            'vi_terms': sorted(cui_surfaces[cui]) if is_entity else [],
            'en_terms': [name],
            'entity_types': [etype] if etype else ['UMLS'],
            'sources': ['ner_train_entities'] if is_entity else ['umls_expansion'],
            'link_sources': ([f'ner_train_entities:{"+".join(sorted(cui_datasets[cui]))}']
                              if is_entity else ['umls_expansion:mrrel_1hop_ner_enrichment']),
            'qids': [], 'mesh_ids': [], 'icd10_codes': [], 'linked': True,
        }
        if is_entity:
            n_new_entity_nodes += 1
        else:
            n_new_neighbor_nodes += 1

    print(f'New nodes created: {n_new_entity_nodes:,} from NER entities, '
          f'{n_new_neighbor_nodes:,} pure MRREL neighbors '
          f'(skipped {n_no_name:,} CUIs with no ENG name found)')

    seen_edges = {(e['subject_id'], e['relation'], e['object_id']) for e in edges}
    n_new_edges = n_skipped_no_node = 0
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
            'id': f'ner_enrich:{cui1}:{relation}:{cui2}', 'subject_id': s_id, 'relation': relation,
            'object_id': o_id, 'source': 'ner_enrichment_mrrel',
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
        for vi in n.get('vi_terms', []):
            text2node[vi].add(n['id'])
        for en in n.get('en_terms', []):
            text2node[en].add(n['id'])
    text2node = {t: sorted(ids) for t, ids in text2node.items()}
    with open(OUT_DIR / 'text2node.json', 'w', encoding='utf-8') as f:
        json.dump(text2node, f, ensure_ascii=False)

    stats = {
        'per_dataset_entity_mentions': {ds: len(ents) for ds, ents in per_dataset.items()},
        'distinct_entity_cuis': len(entity_cuis),
        'merged_into_existing_nodes': n_merged,
        'new_vi_terms_added_to_existing_nodes': n_new_vi_terms_added,
        'brand_new_entity_nodes': n_new_entity_nodes,
        'brand_new_neighbor_only_nodes': n_new_neighbor_nodes,
        'new_cuis_no_name_skipped': n_no_name,
        'new_edges': n_new_edges,
        'mrrel_rows_scanned': n_lines, 'mrrel_rows_matched': n_matched,
        'base_nodes': len(nodes) - n_new_entity_nodes - n_new_neighbor_nodes,
        'base_edges': len(edges) - n_new_edges,
        'final_nodes': len(nodes), 'final_edges': len(edges),
    }
    with open(BASE / 'dedup' / 'ner_enrichment_stats.json', 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f'\n=== Summary ===')
    print(f'Distinct CUI-linked entities (train, all 4 datasets): {len(entity_cuis):,}')
    print(f'  merged into an EXISTING node (duplicate CUI): {n_merged:,}')
    print(f'  brand-new node (new CUI to the graph):        {n_new_entity_nodes:,}')
    print(f'New relations added (1-hop MRREL from entity CUIs): {n_new_edges:,}')
    print(f'Final ner_enriched/: {len(nodes):,} nodes, {len(edges):,} edges')
    print(f'Written -> {OUT_DIR}')


if __name__ == '__main__':
    main()
