"""Flatten the extracted Wikipedia triples into one file and link the entities to UMLS.

Entities are deduplicated by (English term, type), each unique pair is linked with entity_linking.link_entity(), and
the CUI is propagated back to every Vietnamese surface form of the pair.
Output: extraction/triples_flat.jsonl, data/entity_links/wikipedia_linked.jsonl.

  python flatten_link_triples.py [--workers 16]
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from entity_linking import link_entity

BASE = Path(PROJECT_ROOT, 'ViMedKGWiki')
TRIPLES_DIR = BASE / 'extraction' / 'triples'
FLAT_OUT = BASE / 'extraction' / 'triples_flat.jsonl'
LINKED_OUT = BASE / 'data' / 'entity_links' / 'wikipedia_linked.jsonl'


def flatten_section(sec: dict) -> tuple[list[dict], dict[tuple[str, str], set[str]]]:
    ent_lookup: dict[str, list[dict]] = {}
    for e in sec.get('entities', []):
        if e.get('text'):
            ent_lookup.setdefault(e['text'], []).append(e)
    mentions: dict[tuple[str, str], set] = {}

    def note_mention(text_en, etype, vi):
        if not text_en:
            return
        key = (text_en.strip().lower(), etype or '')
        mentions.setdefault(key, set()).add(vi)

    def resolve(text, etype):
        candidates = ent_lookup.get(text, [])
        e = next((c for c in candidates if c.get('type') == etype), None) if etype else None
        if e is None and candidates:
            e = candidates[0]
        text_en = (e or {}).get('text_en') or ''
        t = etype or (e or {}).get('type') or ''
        note_mention(text_en, t, text)
        return {'text': text, 'type': t, 'text_en': text_en}

    flat = []
    for i, tr in enumerate(sec.get('triples', [])):
        subj = resolve(tr['subject'], tr.get('subject_type'))
        obj = resolve(tr['object'], tr.get('object_type'))
        flat.append({
            'id': f"{sec['section_id']}_t{i}",
            'subject': subj, 'relation': tr['relation'], 'object': obj,
            'article_title': sec.get('article_title', ''),
            'sources': [], 'evidence': '', 'confidence': tr.get('confidence'),
            'biomedical': True,
        })

    for e in sec.get('entities', []):
        note_mention(e.get('text_en'), e.get('type', ''), e.get('text', ''))

    return flat, mentions


def flatten_all() -> dict[tuple[str, str], set]:
    all_mentions: dict[tuple[str, str], set] = {}
    n_flat = 0
    FLAT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(FLAT_OUT, 'w', encoding='utf-8') as fout:
        for fp in sorted(TRIPLES_DIR.glob('*.jsonl')):
            for line in open(fp, encoding='utf-8'):
                sec = json.loads(line)
                flat, mentions = flatten_section(sec)
                for row in flat:
                    fout.write(json.dumps(row, ensure_ascii=False) + '\n')
                    n_flat += 1
                for key, vis in mentions.items():
                    all_mentions.setdefault(key, set()).update(vis)
    print(f"Flattened: {n_flat} triples -> {FLAT_OUT}")
    print(f"Unique (text_en,type) pairs: {len(all_mentions)}")
    return all_mentions


def select_todo(mentions: dict[tuple[str, str], set], done: set[str]) -> list[tuple[str, set]]:
    return [(text_en, vi_set) for (text_en, _etype), vi_set in mentions.items()
            if not vi_set.issubset(done)]


def link_and_propagate(mentions: dict[tuple[str, str], set], workers: int = 16) -> int:
    LINKED_OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if LINKED_OUT.exists():
        for line in open(LINKED_OUT):
            done.add(json.loads(line)['vi'])
    print(f"Already linked: {len(done)}")

    todo = select_todo(mentions, done)
    print(f"To link: {len(todo)} unique pairs "
          f"({sum(len(v) for _, v in todo)} vi_terms)")

    write_lock = threading.Lock()
    n_done = 0
    with open(LINKED_OUT, 'a', encoding='utf-8') as fout, \
         ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(link_entity, {'vi': sorted(vi_set)[0], 'en': text_en,
                                       'mesh_id': None, 'qid': None}, True): vi_set
            for text_en, vi_set in todo
        }
        for fut in as_completed(futures):
            vi_set = futures[fut]
            try:
                result = fut.result()
            except Exception as ex:
                print(f"  [error] {sorted(vi_set)[0]}: {ex}")
                continue
            with write_lock:
                for vi in vi_set:
                    rec = dict(result)
                    rec['vi'] = vi
                    fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                n_done += 1
                if n_done % 200 == 0:
                    print(f"[{n_done}/{len(todo)}] pairs linked")

    print(f"Done. {n_done}/{len(todo)} unique pairs linked -> {LINKED_OUT}")
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--flatten-only', action='store_true',
                     help='only write triples_flat.jsonl, skip CUI linking')
    args = ap.parse_args()

    mentions = flatten_all()
    if not args.flatten_only:
        link_and_propagate(mentions, workers=args.workers)


if __name__ == '__main__':
    main()
