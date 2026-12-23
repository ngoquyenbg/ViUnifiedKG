"""Translate the Vietnamese terms of VietMedKG nodes into standard English medical terms with GLM-5.2. The English
terms are the queries for UMLS linking.

  python translate_terms_glm.py --key-file <file with the API key>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.stdout.reconfigure(line_buffering=True)

BASE = Path(PROJECT_ROOT, 'VietMedKG')
NODES_PATH = BASE / 'graph' / 'nodes.jsonl'
PROGRESS = BASE / 'graph' / 'translate_progress.log'

NV_URL = 'https://api.int2.net/v1/chat/completions'
NV_MODEL = 'glm-5.2'
NV_KEY_FILE = Path(f'{PROJECT_ROOT}/ViMedKGWiki/.int2_key')

BATCH_SIZE = 10

SYS_PROMPT = """You are a medical translator. Translate Vietnamese medical terms
(diseases, symptoms/findings, therapeutic procedures) into standard
English medical terminology, as used in UMLS/clinical literature.

Rules:
1. Use the standard English medical term, not a literal word-by-word translation.
   E.g. "Chứng lắng đọng protein phế nang" -> "Pulmonary alveolar proteinosis"
   (not "Alveolar protein deposition disease").
2. If a term is ambiguous or you are unsure, give your best standard medical
   translation anyway — do not skip any term.
3. Return valid JSON only, no explanation.

Input: a numbered list of Vietnamese terms.
Output: {"translations": [{"id": <number>, "en": "<English medical term>"}]}
"""

DRUG_SYS_PROMPT = """You are a translator specializing in Traditional Chinese/
Vietnamese Medicine (Đông y / TCM) pharmacology. These terms name herbs,
ingredients, patent formulas, or drug products from a Vietnamese-translated
Chinese TCM dataset — some are single herbs with standard names, some are
Western drugs, and some are proprietary Chinese formula/brand names.

Rules:
1. If it is a single medicinal herb or ingredient with an established
   botanical or pharmacological English/Latin name, use that name.
   E.g. "Xuyên tâm liên" -> "Andrographis paniculata".
2. If it is a Western drug name (INN or close variant), normalize to the
   standard INN name, keeping dosage-form words in English
   (tablet/injection/syrup/pill/granule).
   E.g. "Viên nén bumetanil" -> "Bumetanide tablet".
3. If it is a proprietary TCM formula or patent product name with no real
   English equivalent, give the Chinese pinyin name only if you can
   confidently infer it (romanized, capitalized, e.g. "Liuwei Dihuang
   Wan"). Do NOT invent or guess an unrelated specific English drug or
   disease name just to fill the field.
4. If you cannot confidently do 1-3, return the original Vietnamese term
   unchanged rather than fabricate a translation. Do not skip any term —
   always return something for every id.
5. Return valid JSON only, no explanation.

Input: a numbered list of Vietnamese drug/herb terms.
Output: {"translations": [{"id": <number>, "en": "<English/Latin name,
pinyin name, or the original Vietnamese term if uncertain>"}]}
"""

SESSION = requests.Session()


def call_glm(vi_terms_batch, sys_prompt):
    lines = [f'{i}. {term}' for i, term in vi_terms_batch]
    user = '\n'.join(lines)
    payload = {
        'model': NV_MODEL,
        'messages': [{'role': 'system', 'content': sys_prompt},
                     {'role': 'user', 'content': user}],
        'temperature': 0.0, 'max_tokens': 2048,
        'chat_template_kwargs': {'enable_thinking': False},
    }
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
                data = json.loads(txt[s:e])
                return {int(t['id']): t['en'] for t in data.get('translations', []) if t.get('en')}
        except Exception:
            time.sleep(3)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='max nodes (0=all)')
    ap.add_argument('--key-file', type=str, default=str(NV_KEY_FILE))
    args = ap.parse_args()

    global NV_KEY
    NV_KEY = Path(args.key_file).read_text().strip()

    nodes = [json.loads(l) for l in open(NODES_PATH, encoding='utf-8')]
    total = len(nodes)

    todo_idx = [i for i, n in enumerate(nodes) if not n.get('text_en') and n.get('vi_terms')]
    if args.limit:
        todo_idx = todo_idx[:args.limit]
    drug_idx = [i for i in todo_idx if 'Drug' in (nodes[i].get('entity_types') or [])]
    drug_set = set(drug_idx)
    other_idx = [i for i in todo_idx if i not in drug_set]
    print(f'Nodes: {total} | already translated: {total - len([n for n in nodes if not n.get("text_en")])} | '
          f'to translate: {len(todo_idx)} (drug/herb: {len(drug_idx)}, other: {len(other_idx)})')

    state = {'n_done': 0, 'n_ok': 0}
    total_todo = len(todo_idx)

    def run_group(indices, sys_prompt):
        for batch_start in range(0, len(indices), BATCH_SIZE):
            batch_node_idx = indices[batch_start:batch_start + BATCH_SIZE]
            batch = [(j, nodes[ni]['vi_terms'][0]) for j, ni in enumerate(batch_node_idx)]
            result = call_glm(batch, sys_prompt)
            if result:
                for j, ni in enumerate(batch_node_idx):
                    en = result.get(j)
                    if en:
                        nodes[ni]['text_en'] = en
                        state['n_ok'] += 1
            state['n_done'] += len(batch_node_idx)
            line = f"[{state['n_done']}/{total_todo}] batch_ok={bool(result)} total_translated={state['n_ok']}"
            with open(PROGRESS, 'a') as pf:
                pf.write(line + '\n')
            print(line)

            if state['n_done'] % 500 < BATCH_SIZE:
                with open(NODES_PATH, 'w', encoding='utf-8') as f:
                    for n in nodes:
                        f.write(json.dumps(n, ensure_ascii=False) + '\n')
                print(f"  checkpoint saved at {state['n_done']}")

    run_group(other_idx, SYS_PROMPT)
    run_group(drug_idx, DRUG_SYS_PROMPT)

    with open(NODES_PATH, 'w', encoding='utf-8') as f:
        for n in nodes:
            f.write(json.dumps(n, ensure_ascii=False) + '\n')

    print(f"Done. {state['n_ok']}/{total_todo} nodes translated.")


if __name__ == '__main__':
    main()
