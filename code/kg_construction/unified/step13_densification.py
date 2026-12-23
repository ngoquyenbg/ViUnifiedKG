"""Stage 4, densification. Add every MRREL relation between two nodes that are already in the graph, without
restricting the source vocabulary.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from pathlib import Path

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')
NER_ENRICHED_DIR = BASE / 'dedup' / 'ner_enriched'
NODES_PATH = NER_ENRICHED_DIR / 'nodes.jsonl'
EDGES_PATH = NER_ENRICHED_DIR / 'edges.jsonl'
BACKUP_PATH = NER_ENRICHED_DIR / 'edges_backup_before_densification.jsonl'
MRREL_PATH = Path(f'{PROJECT_ROOT}/UMLS/downloads/MRREL.RRF')


def _unify(nid: str) -> str:
    return nid[4:] if nid.startswith('cui:') else nid


def load_existing_cuis():
    cuis = set()
    n_nodes = 0
    with open(NODES_PATH, encoding='utf-8') as f:
        for line in f:
            n_nodes += 1
            n = json.loads(line)
            if n.get('cui'):
                cuis.add(n['cui'])
    return cuis, n_nodes


def load_existing_edges():
    triples = set()
    deg = {}
    n_edges = 0
    with open(EDGES_PATH, encoding='utf-8') as f:
        for line in f:
            n_edges += 1
            e = json.loads(line)
            s, o = _unify(e['subject_id']), _unify(e['object_id'])
            triples.add((s, e['relation'], o))
            deg[e['subject_id']] = deg.get(e['subject_id'], 0) + 1
            deg[e['object_id']] = deg.get(e['object_id'], 0) + 1
    return triples, deg, n_edges


def main():
    print('Loading dedup/ner_enriched/nodes.jsonl CUIs...')
    existing_cuis, n_nodes = load_existing_cuis()
    print(f'  {n_nodes:,} total nodes, {len(existing_cuis):,} with a CUI')

    print('Loading dedup/ner_enriched/edges.jsonl (existing triples + degree)...')
    existing_triples, deg, n_edges_before = load_existing_edges()
    print(f'  {n_edges_before:,} existing edges, {len(existing_triples):,} distinct (subj,rel,obj) triples')

    isolated_before = sum(1 for c in existing_cuis if deg.get(f'cui:{c}', 0) == 0)
    print(f'  isolated CUI nodes before backfill: {isolated_before:,} '
          f'({100*isolated_before/n_nodes:.2f}% of all {n_nodes:,} nodes)')

    print(f'\nBacking up edges.jsonl -> {BACKUP_PATH.name} ...')
    if not BACKUP_PATH.exists():
        import shutil
        shutil.copy(EDGES_PATH, BACKUP_PATH)
        print('  done')
    else:
        print('  backup already exists, skipping (not overwriting)')

    print(f'\nScanning raw MRREL.RRF ({MRREL_PATH}) for both-known relations...')
    print('  (no SAB filter, no suppress filter -- matching the proven '
          'kg_expanded/backfill_original_umls_edges.py approach)')
    new_triples = set()
    rescued_cuis = set()
    n_rows = 0
    n_both_known = 0
    with open(MRREL_PATH, encoding='utf-8', errors='replace') as f:
        for line in f:
            n_rows += 1
            if n_rows % 10_000_000 == 0:
                print(f'  ...scanned {n_rows:,} rows, both-known: {n_both_known:,}, '
                      f'new triples so far: {len(new_triples):,}')
            parts = line.rstrip('\n').split('|')
            if len(parts) < 11:
                continue
            cui1, rel, cui2, rela, sab = parts[0], parts[3], parts[4], parts[7], parts[10]
            if cui1 == cui2:
                continue
            if cui1 not in existing_cuis or cui2 not in existing_cuis:
                continue
            n_both_known += 1
            rel_label = rela or rel
            triple = (cui1, rel_label, cui2)
            if triple not in existing_triples:
                new_triples.add(triple)
                rescued_cuis.add(cui1)
                rescued_cuis.add(cui2)

    print(f'\n  scanned {n_rows:,} rows total, {n_both_known:,} both-known rows')
    print(f'  new (subj, rel, obj) triples to add: {len(new_triples):,}')
    distinct_pairs = {(s, o) for s, _, o in new_triples}
    print(f'  distinct (subj, obj) pairs among those: {len(distinct_pairs):,}')

    newly_rescued = sum(1 for c in rescued_cuis if deg.get(f'cui:{c}', 0) == 0)
    print(f'  previously-isolated CUIs that gain >=1 edge: {newly_rescued:,} '
          f'({100*newly_rescued/isolated_before:.1f}% of the {isolated_before:,} isolated CUI nodes)')

    print(f'\nAppending to {EDGES_PATH} ...')
    with open(EDGES_PATH, 'a', encoding='utf-8') as f:
        for s, rel, o in sorted(new_triples):
            f.write(json.dumps({
                'id': f'umls_backfill:{s}:{rel}:{o}',
                'subject_id': f'cui:{s}',
                'relation': rel,
                'object_id': f'cui:{o}',
                'source': 'umls_backfill_ner_enriched',
                'article_title': '',
                'sources': [],
                'evidence': '',
                'confidence': None,
            }, ensure_ascii=False) + '\n')
    n_edges_after = n_edges_before + len(new_triples)
    print(f'  edges.jsonl: {n_edges_before:,} -> {n_edges_after:,} lines (+{len(new_triples):,})')
    print(f'  isolated nodes: {isolated_before:,} -> {isolated_before - newly_rescued:,} '
          f'({100*(isolated_before - newly_rescued)/n_nodes:.2f}% of all nodes)')
    print('Done.')


if __name__ == '__main__':
    main()
