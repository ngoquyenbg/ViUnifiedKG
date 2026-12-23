"""Link VietMedKG nodes to UMLS with the procedure of wikipedia/entity_linking.py.
Output: data/linked/vietmedkg_linked.jsonl (one record per Vietnamese term).
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'wikipedia'))
from entity_linking import link_entity

BASE = Path(PROJECT_ROOT, 'VietMedKG')
NODES_PATH = BASE / 'graph' / 'nodes.jsonl'
OUT_FILE = BASE / 'data' / 'linked' / 'vietmedkg_linked.jsonl'


def collect_vi_terms(nodes_path: Path) -> list[tuple[str, str]]:
    pairs = []
    for line in open(nodes_path, encoding='utf-8'):
        node = json.loads(line)
        text_en = node.get('text_en', '')
        if not text_en:
            continue
        for vi in node.get('vi_terms', []):
            pairs.append((vi, text_en))
    return pairs


def filter_todo(pairs: list[tuple[str, str]], done: set[str]) -> list[tuple[str, str]]:
    return [(vi, en) for vi, en in pairs if vi not in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if OUT_FILE.exists():
        for line in open(OUT_FILE):
            done.add(json.loads(line)['vi'])
    print(f"Already linked: {len(done)}")

    pairs = collect_vi_terms(NODES_PATH)
    todo = filter_todo(pairs, done)
    if args.limit:
        todo = todo[:args.limit]
    print(f"Nodes' vi_terms: {len(pairs)} | to link: {len(todo)}  (workers={args.workers})")

    write_lock = threading.Lock()
    n_done = 0
    with open(OUT_FILE, 'a', encoding='utf-8') as fout, \
         ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(link_entity, {'vi': vi, 'en': en, 'mesh_id': None, 'qid': None}, True): vi
            for vi, en in todo
        }
        for fut in as_completed(futures):
            vi = futures[fut]
            try:
                result = fut.result()
            except Exception as ex:
                print(f"  [error] {vi}: {ex}")
                continue
            with write_lock:
                fout.write(json.dumps(result, ensure_ascii=False) + '\n')
                fout.flush()
                n_done += 1
                if n_done % 200 == 0:
                    print(f"[{n_done}/{len(todo)}] linked")

    print(f"Done. {n_done}/{len(todo)} vi_terms linked -> {OUT_FILE}")


if __name__ == '__main__':
    main()
