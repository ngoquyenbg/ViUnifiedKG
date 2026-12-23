"""Quality control, second step (selection). Select automatically linked nodes from VietMedKG and Wikipedia whose
entity type disagrees with the semantic type of the CUI and whose English name does not overlap the UMLS name of
the CUI, as candidates for verification.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import re
from pathlib import Path

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')

STY_TO_TYPE = {}
for s in ['Disease or Syndrome', 'Neoplastic Process', 'Mental or Behavioral Dysfunction',
          'Congenital Abnormality', 'Acquired Abnormality', 'Pathologic Function',
          'Anatomical Abnormality', 'Cell or Molecular Dysfunction', 'Experimental Model of Disease']:
    STY_TO_TYPE[s] = 'Disease'
for s in ['Sign or Symptom', 'Finding', 'Laboratory or Test Result', 'Clinical Attribute']:
    STY_TO_TYPE[s] = 'Finding'
for s in ['Bacterium', 'Virus', 'Fungus', 'Plant', 'Eukaryote', 'Fish', 'Bird', 'Mammal',
          'Reptile', 'Amphibian', 'Archaeon', 'Rickettsia or Chlamydia', 'Invertebrate', 'Animal', 'Alga']:
    STY_TO_TYPE[s] = 'Pathogen'
for s in ['Pharmacologic Substance', 'Organic Chemical', 'Inorganic Chemical', 'Antibiotic',
          'Biologically Active Substance', 'Amino Acid, Peptide, or Protein', 'Clinical Drug',
          'Immunologic Factor', 'Hormone', 'Enzyme', 'Vitamin']:
    STY_TO_TYPE[s] = 'Drug'
for s in ['Body Part, Organ, or Organ Component', 'Tissue', 'Cell', 'Cell Component', 'Body System',
          'Anatomical Structure', 'Body Space or Junction', 'Body Location or Region',
          'Body Substance', 'Embryonic Structure']:
    STY_TO_TYPE[s] = 'Anatomy'
STY_TO_TYPE['Diagnostic Procedure'] = 'DiagnosticTest'
STY_TO_TYPE['Laboratory Procedure'] = 'DiagnosticTest'
STY_TO_TYPE['Therapeutic or Preventive Procedure'] = 'TherapeuticProcedure'
STY_TO_TYPE['Food'] = 'Food'

STOP = {'the', 'a', 'an', 'of', 'in', 'on', 'at', 'to', 'for', 'with', 'and', 'or', 'by', 'is', 'are'}


def toks(s):
    return set(w for w in re.findall(r'[a-z0-9]+', (s or '').lower()) if w not in STOP and len(w) > 1)


def main():
    nodes = {}
    with open(BASE / 'dedup' / 'clean_umls_edges' / 'nodes.jsonl', encoding='utf-8') as f:
        for line in f:
            n = json.loads(line)
            nodes[n['id']] = n

    non_wikidata_only = [n for n in nodes.values() if n.get('cui')
                         and tuple(sorted(n.get('sources', []))) != ('wikidata',)]
    sty_by_cui = {n['cui']: n['semantic_types'][0] for n in non_wikidata_only if n.get('semantic_types')}

    candidates = []
    for n in non_wikidata_only:
        orig = tuple(n.get('entity_types', []))
        real_sty = sty_by_cui.get(n['cui'])
        if not real_sty:
            continue
        mapped = STY_TO_TYPE.get(real_sty)
        if mapped is None or list(orig) == [mapped]:
            continue
        en = (n.get('en_terms') or [''])[0]
        pref = n.get('umls_pref_name', '')
        t1, t2 = toks(en), toks(pref)
        ratio = len(t1 & t2) / max(1, min(len(t1), len(t2))) if t1 and t2 else 0
        if ratio == 0:
            candidates.append({
                'node_id': n['id'], 'cui': n['cui'],
                'vi': n['vi_terms'][0] if n['vi_terms'] else en,
                'en': en, 'umls_pref_name': pref,
                'current_entity_type': list(orig),
            })

    print(f'Candidates: {len(candidates):,}')
    BATCH_SIZE = 30
    out_path = BASE / 'dedup' / 'link_verify_batches.jsonl'
    with open(out_path, 'w', encoding='utf-8') as f:
        for i in range(0, len(candidates), BATCH_SIZE):
            batch = candidates[i:i + BATCH_SIZE]
            f.write(json.dumps({'batch_id': i // BATCH_SIZE, 'records': batch}, ensure_ascii=False) + '\n')
    n_batches = (len(candidates) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f'{n_batches} batches -> {out_path}')


if __name__ == '__main__':
    main()
