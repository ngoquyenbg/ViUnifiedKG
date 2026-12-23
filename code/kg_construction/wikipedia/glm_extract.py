"""Extract entities and relation triples from each Wikipedia section with GLM-5.2.

Each section is sent with the corresponding section of the English article (bilingual context) and the fixed prompt
prompts/extraction_prompt.txt. The model returns JSON with entities (Vietnamese term, English translation, one
of seven entity types) and triples (one of ten core relation labels).
Output: extraction/triples/<article id>.jsonl. Resumable per article.

  python glm_extract.py --workers 8 --key-file <file with the API key>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.stdout.reconfigure(line_buffering=True)

BASE      = Path(PROJECT_ROOT, 'ViMedKGWiki')
SECTIONS_DIR = BASE / 'wikipedia_sections'
RESULT    = BASE / 'extraction'
SECTIONS  = SECTIONS_DIR / 'sections.jsonl'
TRIP_DIR  = RESULT / 'triples'
TRIP_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS  = RESULT / 'progress.log'
SYS_PROMPT = (BASE / 'prompts' / 'extraction_prompt.txt').read_text(encoding='utf-8')

NV_URL   = 'https://api.int2.net/v1/chat/completions'
NV_MODEL = 'glm-5.2'
NV_KEY = ""

ENTITY_TYPES = {"Disease", "Finding", "Drug", "DiagnosticTest",
                "TherapeuticProcedure", "Anatomy", "Pathogen"}
RELATION_SCHEMA = {
    "caused_by":            ({"Disease"},                    {"Pathogen", "Disease"}),
    "has_finding":          ({"Disease"},                    {"Finding"}),
    "affects":              ({"Disease", "Pathogen"},        {"Anatomy"}),
    "treated_by_drug":      ({"Disease", "Finding"},         {"Drug"}),
    "treated_by_procedure": ({"Disease", "Finding"},         {"TherapeuticProcedure"}),
    "diagnosed_by":         ({"Disease"},                    {"DiagnosticTest", "Finding"}),
    "alleviates":           ({"Drug"},                       {"Finding"}),
    "is_a":                 ({"Disease", "Anatomy"},         {"Disease", "Anatomy"}),
    "part_of":              ({"Anatomy"},                    {"Anatomy"}),
    "associated_with":      ({"Disease", "Drug", "Finding"}, {"Disease", "Drug", "Finding", "Anatomy"}),
}

SESSION = requests.Session()
_progress_lock = threading.Lock()


def call_glm(vi_text, section_title, article_title, en_title, en_reference):
    ref = (f'## English reference article ({en_title}) — use for text_en:\n{en_reference}'
           if en_reference else '(No English article available — translate text_en yourself)')
    user = (f'Article: {article_title}\nSection: {section_title}\n'
            f'## Vietnamese section text:\n{vi_text}\n{ref}')
    payload = {'model': NV_MODEL,
               'messages': [{'role': 'system', 'content': SYS_PROMPT},
                            {'role': 'user', 'content': user}],
               'temperature': 0.0, 'max_tokens': 2048,
               'chat_template_kwargs': {'enable_thinking': False}}
    for _ in range(3):
        try:
            r = SESSION.post(NV_URL, headers={'Authorization': f'Bearer {NV_KEY}',
                             'Content-Type': 'application/json'}, json=payload, timeout=60)
            if r.status_code == 429:
                time.sleep(5); continue
            r.raise_for_status()
            txt = r.json()['choices'][0]['message']['content']
            if not txt:
                continue
            s = txt.find('{'); e = txt.rfind('}') + 1
            if s >= 0 and e > s:
                return json.loads(txt[s:e])
        except Exception as ex:
            time.sleep(3)
    return None


def valid_triple(t, ent_types):
    rel = t.get('relation')
    sch = RELATION_SCHEMA.get(rel)
    if not sch:
        return False
    st, ot = t.get('subject_type'), t.get('object_type')
    if st not in sch[0] or ot not in sch[1]:
        return False
    return t.get('subject') in ent_types and t.get('object') in ent_types


def extract_section(sec):
    rec = {'page_id': sec['page_id'], 'article_title': sec['article_title'],
           'section_id': sec['section_id'], 'section_title': sec['section_title'],
           'entities': [], 'triples': []}
    out = call_glm(sec['vi_text'], sec['section_title'], sec['article_title'],
                   sec.get('en_title'), sec.get('en_reference'))
    if not out:
        return rec, True
    ent_names = set()
    for e in out.get('entities', []):
        if e.get('type') in ENTITY_TYPES and e.get('text'):
            rec['entities'].append({'text': e['text'], 'text_en': e.get('text_en', ''),
                                    'type': e['type']})
            ent_names.add(e['text'])
    for t in out.get('triples', []):
        if valid_triple(t, ent_names):
            rec['triples'].append({'subject': t['subject'], 'subject_type': t['subject_type'],
                                   'relation': t['relation'],
                                   'object': t['object'], 'object_type': t['object_type'],
                                   'confidence': 0.75})
    return rec, False


def process_article(pid, secs, workers):
    n_ent = n_trip = n_err = 0
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rec, err in pool.map(extract_section, secs):
            records.append(rec)
            n_ent += len(rec['entities']); n_trip += len(rec['triples'])
            n_err += int(err)
    def _idx(r):
        try:
            return int(r['section_id'].rsplit('_s', 1)[1])
        except Exception:
            return 0
    records.sort(key=_idx)
    tmp = TRIP_DIR / f'.{pid}.jsonl.tmp'
    with open(tmp, 'w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    import os
    os.replace(tmp, TRIP_DIR / f'{pid}.jsonl')
    return n_ent, n_trip, n_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='max articles (0=all)')
    ap.add_argument('--workers', type=int, default=6, help='parallel sections per article')
    ap.add_argument("--num-workers", type=int, default=1, help="number of shards/workers")
    ap.add_argument("--worker-id", type=int, default=0, help="worker index (0-based)")
    ap.add_argument("--key-file", type=str, default=".int2_key", help="path to file containing int2.net API key")
    args = ap.parse_args()
    global NV_KEY
    NV_KEY = (BASE / args.key_file).read_text().strip()

    by_pid = defaultdict(list)
    order = []
    for l in open(SECTIONS):
        o = json.loads(l)
        if o['page_id'] not in by_pid:
            order.append((o['page_id'], o['article_title']))
        by_pid[o['page_id']].append(o)

    done = {int(p.stem) for p in TRIP_DIR.glob('*.jsonl')}
    todo = [(pid, title) for pid, title in order if pid not in done]
    if args.num_workers > 1:
        todo = [todo[i] for i in range(len(todo)) if i % args.num_workers == args.worker_id]
    if args.limit:
        todo = todo[:args.limit]
    total = len(order)
    print(f'Articles: {total} | done: {len(done)} | processing now: {len(todo)}')

    n_done = len(done)
    for pid, title in todo:
        ne, nt, nerr = process_article(pid, by_pid[pid], args.workers)
        n_done += 1
        line = (f'[{n_done}/{total}] pid={pid} — {title} | '
                f'sections={len(by_pid[pid])} entities={ne} triples={nt}'
                + (f' errors={nerr}' if nerr else ''))
        with _progress_lock, open(PROGRESS, 'a') as pf:
            pf.write(line + '\n')
        print(line)

    print('Done.')


if __name__ == '__main__':
    main()
