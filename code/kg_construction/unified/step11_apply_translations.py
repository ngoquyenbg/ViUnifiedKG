"""Stage 4, translation. Write the translations of step05_translate_new_nodes.py into the vi_terms of the expanded
nodes.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from pathlib import Path

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')
TRANSLATIONS_PATH = BASE / 'dedup' / 'translation_results.jsonl'
NODES_PATH = BASE / 'dedup' / 'umls_expanded' / 'nodes.jsonl'


def main():
    print('Loading translations...')
    cui2vi = {}
    n_ok = n_bad = 0
    for line in open(TRANSLATIONS_PATH, encoding='utf-8'):
        r = json.loads(line)
        if r.get('status') == 'ok' and r.get('vi'):
            cui2vi[r['cui']] = r['vi'].strip()
            n_ok += 1
        else:
            n_bad += 1
    print(f'  {n_ok} usable translations, {n_bad} skipped (bad status/empty)')

    print('Applying to nodes.jsonl...')
    tmp_path = NODES_PATH.with_suffix('.jsonl.tmp')
    n_total = n_updated = n_already_had_vi = n_no_translation = 0
    with open(NODES_PATH, encoding='utf-8') as fin, open(tmp_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            n = json.loads(line)
            n_total += 1
            if n.get('sources') == ['umls_expansion']:
                if n.get('vi_terms'):
                    n_already_had_vi += 1
                else:
                    vi = cui2vi.get(n.get('cui'))
                    if vi:
                        n['vi_terms'] = [vi]
                        n_updated += 1
                    else:
                        n_no_translation += 1
            fout.write(json.dumps(n, ensure_ascii=False) + '\n')

    tmp_path.replace(NODES_PATH)
    print(f'  total nodes: {n_total}')
    print(f'  updated with translated vi_terms: {n_updated}')
    print(f'  already had vi_terms (skipped): {n_already_had_vi}')
    print(f'  no translation available (left empty): {n_no_translation}')
    print(f'Written -> {NODES_PATH}')


if __name__ == '__main__':
    main()
