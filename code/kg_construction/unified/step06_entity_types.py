"""Quality control, first step. For nodes from Wikidata, whose CUIs come from codes stored in Wikidata, the entity
type is set from the UMLS semantic type of the CUI (MRSTY) when the two disagree.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')
DEDUP = BASE / 'dedup'
MRSTY_PATH = Path(f'{PROJECT_ROOT}/UMLS/downloads/MRSTY.RRF')

GRAPH_DIRS = ['full', 'clean', 'cui_only', 'umls_expanded', 'clean_umls_edges']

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


def main():
    nodes = {}
    with open(DEDUP / 'clean_umls_edges' / 'nodes.jsonl', encoding='utf-8') as f:
        for line in f:
            n = json.loads(line)
            nodes[n['id']] = n

    wikidata_nodes = [n for n in nodes.values() if n.get('cui') and n.get('sources') == ['wikidata']]
    print(f'Wikidata-sourced CUI nodes (all entity_types): {len(wikidata_nodes):,}')

    by_current_type = Counter()
    for n in wikidata_nodes:
        by_current_type[tuple(n.get('entity_types', []))] += 1
    print('Current entity_types breakdown (wikidata-sourced):')
    for t, c in by_current_type.most_common():
        print(f'  {t}: {c:,}')

    sty_by_cui = {}
    need_lookup = set()
    for n in wikidata_nodes:
        if n.get('semantic_types'):
            sty_by_cui[n['cui']] = n['semantic_types'][0]
        else:
            need_lookup.add(n['cui'])
    print(f'\nAlready have semantic_types cached: {len(sty_by_cui):,}')
    print(f'Need MRSTY lookup: {len(need_lookup):,}')

    with open(MRSTY_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            parts = line.rstrip('\n').split('|')
            if len(parts) < 4:
                continue
            cui = parts[0]
            if cui in need_lookup and cui not in sty_by_cui:
                sty_by_cui[cui] = parts[3]
    print(f'Total with a known real semantic type: {len(sty_by_cui):,}/{len(wikidata_nodes):,}')

    corrections = {}
    n_checked_by_orig_type = Counter()
    n_mismatch_by_orig_type = Counter()
    n_no_good_bucket = Counter()
    for n in wikidata_nodes:
        cui = n['cui']
        real_sty = sty_by_cui.get(cui)
        if not real_sty:
            continue
        orig_types = tuple(n.get('entity_types', []))
        n_checked_by_orig_type[orig_types] += 1
        mapped = STY_TO_TYPE.get(real_sty)
        if mapped is None:
            n_no_good_bucket[real_sty] += 1
            continue
        if list(orig_types) != [mapped]:
            n_mismatch_by_orig_type[orig_types] += 1
            corrections[cui] = (mapped, real_sty)

    print(f'\nTotal corrections to apply: {len(corrections):,}')
    print('\nMismatch rate by ORIGINAL tagged type:')
    for t, checked in n_checked_by_orig_type.most_common():
        mism = n_mismatch_by_orig_type.get(t, 0)
        print(f'  {t}: {mism:,}/{checked:,} mismatched ({100*mism/checked:.1f}%)')

    print(f'\nReal semantic types with NO good existing bucket (left as-is): '
          f'{sum(n_no_good_bucket.values()):,} nodes')
    for s, c in n_no_good_bucket.most_common(15):
        print(f'  {s}: {c:,}')

    audit_path = DEDUP / 'entity_type_corrections.jsonl'
    with open(audit_path, 'w', encoding='utf-8') as f:
        for n in wikidata_nodes:
            cui = n['cui']
            if cui in corrections:
                new_type, real_sty = corrections[cui]
                f.write(json.dumps({
                    'cui': cui, 'vi': n['vi_terms'][0] if n['vi_terms'] else n['en_terms'][0],
                    'original_entity_types': n.get('entity_types'),
                    'real_semantic_type': real_sty, 'corrected_entity_type': new_type,
                }, ensure_ascii=False) + '\n')
    print(f'\nAudit trail -> {audit_path}')

    for gdir in GRAPH_DIRS:
        nodes_path = DEDUP / gdir / 'nodes.jsonl'
        if not nodes_path.exists():
            continue
        out_lines = []
        n_fixed = 0
        with open(nodes_path, encoding='utf-8') as f:
            for line in f:
                n = json.loads(line)
                cui = n.get('cui')
                if cui in corrections:
                    new_type, real_sty = corrections[cui]
                    n['entity_type_original'] = n.get('entity_types')
                    n['entity_types'] = [new_type]
                    n['umls_semantic_type_verified'] = real_sty
                    n_fixed += 1
                out_lines.append(n)
        with open(nodes_path, 'w', encoding='utf-8') as f:
            for n in out_lines:
                f.write(json.dumps(n, ensure_ascii=False) + '\n')
        print(f'{gdir}/nodes.jsonl: {n_fixed:,} nodes corrected')


if __name__ == '__main__':
    main()
