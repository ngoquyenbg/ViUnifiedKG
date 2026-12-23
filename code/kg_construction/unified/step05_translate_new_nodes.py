"""Stage 4, translation. GLM-5.2 translates the UMLS preferred names of the concepts added by the expansion into
Vietnamese. Each term is sent with its semantic type. Resumable, one output line per term.
Requires LLM_API_KEY (and LLM_API_URL for a different endpoint).
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import sys
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.stdout.reconfigure(line_buffering=True)

BASE = Path(PROJECT_ROOT, 'UnifiedKG/build')
NODES_PATH = BASE / 'dedup' / 'umls_expanded' / 'nodes.jsonl'
OUT_PATH = BASE / 'dedup' / 'translation_results.jsonl'

NV_URL = os.environ.get('LLM_API_URL', 'https://api.int2.net/v1/chat/completions')
NV_MODEL = 'glm-5.2'
NV_KEY = os.environ.get('LLM_API_KEY', '')

PROMPT_SIZE = 60

SYSTEM_PROMPT = """\
You are a professional medical translator (English -> Vietnamese), \
translating UMLS biomedical terms for a Vietnamese medical knowledge \
graph. You will be given a numbered list of English preferred terms \
(with a semantic type hint). For EACH term, give the standard, natural \
Vietnamese term used in Vietnamese clinical/scientific medical \
literature -- not a literal word-by-word translation. Keep drug/chemical \
proper names transliterated or kept as-is per common Vietnamese medical \
usage where there is no separate Vietnamese name.

Respond in strict JSON only, one entry per item, in order:
{"answers": [{"i": 0, "vi": "<Vietnamese term>"}, {"i": 1, "vi": "<Vietnamese term>"}, ...]}
No explanation, no extra text."""


def make_session():
    s = requests.Session()
    r = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
              allowed_methods=['POST'])
    s.mount('https://', HTTPAdapter(max_retries=r, pool_connections=8, pool_maxsize=8))
    return s


SESSION = make_session()


def format_prompt(records):
    lines = []
    for i, r in enumerate(records):
        sty = (r['semantic_types'] or ['?'])[0]
        lines.append(f"{i}. \"{r['name']}\" (type: {sty})")
    return '\n'.join(lines)


def call_glm(records):
    payload = {
        'model': NV_MODEL,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': format_prompt(records) + '\n\nReturn the answers array.'},
        ],
        'temperature': 0.0,
        'max_tokens': 6000,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    for attempt in range(3):
        try:
            resp = SESSION.post(
                NV_URL,
                headers={'Authorization': f'Bearer {NV_KEY}', 'Content-Type': 'application/json'},
                json=payload, timeout=180)
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content'].strip()
            s = text.find('{'); e = text.rfind('}') + 1
            if s >= 0 and e > s:
                parsed = json.loads(text[s:e])
                answers = parsed.get('answers')
                if answers and len(answers) == len(records):
                    return {a['i']: a.get('vi') for a in answers}
        except Exception as ex:
            print(f'  [warn] prompt attempt {attempt + 1}: {ex}')
            time.sleep(2)
    return None


def main():
    targets = []
    with open(NODES_PATH, encoding='utf-8') as f:
        for line in f:
            n = json.loads(line)
            if n.get('sources') == ['umls_expansion']:
                targets.append({'node_id': n['id'], 'cui': n['cui'], 'name': n['umls_pref_name'],
                                 'semantic_types': n.get('semantic_types', [])})
    print(f'Total new nodes to translate: {len(targets):,}')

    done_ids = set()
    if OUT_PATH.exists():
        with open(OUT_PATH, encoding='utf-8') as f:
            for line in f:
                done_ids.add(json.loads(line)['node_id'])
        print(f'Already done (resuming): {len(done_ids):,}')

    remaining = [r for r in targets if r['node_id'] not in done_ids]
    print(f'Remaining: {len(remaining):,}')
    if not remaining:
        print('Nothing to do.')
        return

    n_prompts = 0
    n_translated = 0
    with open(OUT_PATH, 'a', encoding='utf-8') as out:
        for b_start in range(0, len(remaining), PROMPT_SIZE):
            batch = remaining[b_start:b_start + PROMPT_SIZE]
            answers = call_glm(batch)
            n_prompts += 1
            if answers is None:
                for r in batch:
                    out.write(json.dumps({'node_id': r['node_id'], 'vi': None, 'status': 'failed',
                                           'source': 'glm-5.2:umls_expansion_translation'},
                                          ensure_ascii=False) + '\n')
                out.flush()
                print(f'[prompt {n_prompts}] FAILED ({len(batch)} records)')
                continue
            this_ok = 0
            for i, r in enumerate(batch):
                vi = answers.get(i)
                rec = {'node_id': r['node_id'], 'cui': r['cui'], 'en': r['name'], 'vi': vi,
                       'status': 'ok' if vi else 'no_translation',
                       'source': 'glm-5.2:umls_expansion_translation'}
                if vi:
                    this_ok += 1
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            out.flush()
            n_translated += this_ok
            n_done_total = len(done_ids) + b_start + len(batch)
            print(f'[prompt {n_prompts}] {this_ok}/{len(batch)} translated '
                  f'(progress: {n_done_total:,}/{len(targets):,})')

    print(f'\nDone this run. Translated: {n_translated:,} across {n_prompts} prompts.')
    print(f'Written -> {OUT_PATH}')


if __name__ == '__main__':
    main()
