"""Quality control, second step (application). A replacement CUI proposed by the model is accepted only if its
UMLS name (MRCONSO) matches the concept to be linked. Accepted replacements relink the node (merging it into an
existing node with the same CUI), otherwise the wrong CUI is removed and the node is kept.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')
DEDUP = BASE / 'dedup'
GRAPH_DIRS = ['full', 'clean', 'cui_only', 'umls_expanded', 'clean_umls_edges']
MRREL_PATH = Path(f'{PROJECT_ROOT}/UMLS/downloads/MRREL.RRF')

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


def dedup_list(items):
    seen = set()
    out = []
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def load_verify_results():
    relink = {}
    delink = set()
    for fname in ['link_verify_results.jsonl', 'link_verify_results_overlap.jsonl']:
        with open(DEDUP / fname, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                if r.get('correct') is True:
                    continue
                if r.get('new_cui') and r.get('new_cui_verified'):
                    relink[r['node_id']] = r['new_cui']
                else:
                    delink.add(r['node_id'])
    return relink, delink


def main():
    relink, delink = load_verify_results()
    print(f'To relink: {len(relink):,}  To delink (remove wrong CUI): {len(delink):,}')

    ref_dir = DEDUP / 'clean_umls_edges'
    nodes = {}
    with open(ref_dir / 'nodes.jsonl', encoding='utf-8') as f:
        for line in f:
            n = json.loads(line)
            nodes[n['id']] = n

    by_cui = {n['cui']: n for n in nodes.values() if n.get('cui')}
    redirect = {}
    n_relinked_merge = n_relinked_rekey = n_delinked = 0
    affected_new_cuis = set()

    for old_id in list(nodes.keys()):
        node = nodes.get(old_id)
        if node is None:
            continue
        if old_id in relink:
            new_cui = relink[old_id]
            affected_new_cuis.add(new_cui)
            if new_cui in by_cui and by_cui[new_cui]['id'] != old_id:
                canon = by_cui[new_cui]
                canon.setdefault('merged_from', []).append(
                    {'id': old_id, 'vi_term': node['vi_terms'][0] if node['vi_terms'] else '',
                     'reason': 'cui_relink_merge'})
                canon['vi_terms'] = dedup_list(canon['vi_terms'] + node['vi_terms'])
                canon['en_terms'] = dedup_list(canon['en_terms'] + node['en_terms'])
                canon['sources'] = dedup_list(canon['sources'] + node.get('sources', []))
                redirect[old_id] = canon['id']
                del nodes[old_id]
                n_relinked_merge += 1
            else:
                node['cui'] = new_cui
                node['link_sources'] = dedup_list(node.get('link_sources', []) + ['glm-5.2:relink'])
                new_id = f'cui:{new_cui}'
                del nodes[old_id]
                node['id'] = new_id
                nodes[new_id] = node
                by_cui[new_cui] = node
                redirect[old_id] = new_id
                n_relinked_rekey += 1
        elif old_id in delink:
            old_cui = node.get('cui')
            node['cui'] = None
            node['umls_pref_name'] = ''
            node['linked'] = False
            node['cui_removed_reason'] = 'glm-5.2:wrong_cui_no_replacement'
            node['cui_removed_was'] = old_cui
            new_id = f"vi:{node['vi_terms'][0]}" if node['vi_terms'] else old_id
            if new_id != old_id:
                del nodes[old_id]
                node['id'] = new_id
                nodes[new_id] = node
                redirect[old_id] = new_id
            n_delinked += 1

    print(f'Relinked (merged into existing): {n_relinked_merge:,}')
    print(f'Relinked (rekeyed): {n_relinked_rekey:,}')
    print(f'Delinked (wrong CUI removed): {n_delinked:,}')
    print(f'Distinct new CUIs to check for fresh MRREL edges: {len(affected_new_cuis):,}')

    edges = []
    with open(ref_dir / 'edges.jsonl', encoding='utf-8') as f:
        for line in f:
            edges.append(json.loads(line))
    seen_edges = set()
    out_edges = []
    for e in edges:
        s = redirect.get(e['subject_id'], e['subject_id'])
        o = redirect.get(e['object_id'], e['object_id'])
        if s not in nodes or o not in nodes:
            continue
        key = (s, e['relation'], o)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        ne = dict(e); ne['subject_id'] = s; ne['object_id'] = o
        out_edges.append(ne)

    all_cuis = {n['cui'] for n in nodes.values() if n.get('cui')}
    print('Scanning MRREL.RRF for edges involving newly-relinked CUIs...')
    seen_edge_keys = {(e['subject_id'], e['relation'], e['object_id']) for e in out_edges}
    cui_to_id = {n['cui']: n['id'] for n in nodes.values() if n.get('cui')}
    n_new_edges = 0
    n_lines = 0
    with open(MRREL_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            n_lines += 1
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
            if cui1 == cui2:
                continue
            touches_new = cui1 in affected_new_cuis or cui2 in affected_new_cuis
            if not touches_new or cui1 not in cui_to_id or cui2 not in cui_to_id:
                continue
            s_id, o_id = cui_to_id[cui1], cui_to_id[cui2]
            key = (s_id, relation, o_id)
            if key in seen_edge_keys:
                continue
            seen_edge_keys.add(key)
            out_edges.append({
                'id': f'umls:{cui1}:{relation}:{cui2}', 'subject_id': s_id, 'relation': relation,
                'object_id': o_id, 'source': 'umls_expansion',
                'article_title': '', 'sources': [sab], 'evidence': rela, 'confidence': None,
            })
            n_new_edges += 1
    print(f'MRREL scan done: {n_lines:,} lines. New edges from relinked CUIs: {n_new_edges:,}')

    with open(DEDUP / 'link_redirect_map.json', 'w', encoding='utf-8') as f:
        json.dump(redirect, f, ensure_ascii=False, indent=1)

    with open(ref_dir / 'nodes.jsonl', 'w', encoding='utf-8') as f:
        for n in nodes.values():
            f.write(json.dumps(n, ensure_ascii=False) + '\n')
    with open(ref_dir / 'edges.jsonl', 'w', encoding='utf-8') as f:
        for e in out_edges:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')

    text2node = defaultdict(set)
    for n in nodes.values():
        for vi in n['vi_terms']:
            text2node[vi].add(n['id'])
        for en in n['en_terms']:
            text2node[en].add(n['id'])
    text2node = {t: sorted(ids) for t, ids in text2node.items()}
    with open(ref_dir / 'text2node.json', 'w', encoding='utf-8') as f:
        json.dump(text2node, f, ensure_ascii=False)

    degree = defaultdict(int)
    for e in out_edges:
        degree[e['subject_id']] += 1
        degree[e['object_id']] += 1
    n_isolated = sum(1 for n in nodes.values() if n.get('cui') and degree[n['id']] == 0)
    n_cui = sum(1 for n in nodes.values() if n.get('cui'))
    print(f'\nFinal {ref_dir.name}/: {len(nodes):,} nodes ({n_cui:,} CUI, {100*n_cui/len(nodes):.1f}%), '
          f'{len(out_edges):,} edges')
    print(f'Isolated CUI nodes now: {n_isolated:,}')


if __name__ == '__main__':
    main()
