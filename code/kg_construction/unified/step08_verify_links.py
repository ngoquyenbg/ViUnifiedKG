"""Quality control, second step (verification). GLM-5.2 assesses each candidate link and proposes a replacement CUI
for wrong links. Batches of 30 candidates, resumable.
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
IN_PATH = BASE / 'dedup' / 'link_verify_batches.jsonl'
OUT_PATH = BASE / 'dedup' / 'link_verify_results.jsonl'
VALID_CUIS_PATH = BASE / 'dedup' / 'umls_valid_cuis.txt'

NV_URL = os.environ.get('LLM_API_URL', 'https://api.int2.net/v1/chat/completions')
NV_MODEL = 'glm-5.2'
NV_KEY = os.environ.get('LLM_API_KEY', '')

PROMPT_SIZE = 30

SYSTEM_PROMPT = """\
You are a biomedical terminology auditor reviewing UMLS entity-linking \
decisions in a Vietnamese medical knowledge graph. You will be given a \
numbered list of terms, each already linked to a UMLS CUI with a given \
preferred name. Some links are CORRECT (same real-world concept, just \
worded differently -- synonym, singular/plural, translation variant, \
abbreviation). Others are WRONG (the CUI is actually a different \
real-world entity that only coincidentally shares a word or string with \
the term -- e.g. a place name like "Odisha" wrongly linked to "G6PD \
ORISSA PHENOTYPE", a genetic variant merely NAMED AFTER that place).

For EACH item:
- If the current link is correct: "correct": true.
- If wrong, but you are highly confident of the RIGHT UMLS CUI for this \
term: "correct": false, "new_cui": "<CUI>", "new_pref_name": "<name>".
- If wrong and there is no real UMLS-linkable concept here (not a \
genuine biomedical concept, or you don't know a confident correct CUI): \
"correct": false, "new_cui": null, "category": one of "recipe_or_food", \
"non_medical_entity", "garbled_text", "too_generic", "compound_multi_concept", \
"other", "reason": "<short reason>".

Do NOT invent a CUI number you are not confident about -- a wrong CUI is \
worse than none.

Respond in strict JSON only, one entry per item, in order:
{"answers": [
  {"i": 0, "correct": true, "reason": "<short reason>"},
  {"i": 1, "correct": false, "new_cui": "<CUI or null>", "new_pref_name": "<name or null>",
   "category": "<null if new_cui given>", "reason": "<short reason>"},
  ...
]}
No explanation outside the JSON."""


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
        lines.append(f"{i}. vi=\"{r['vi']}\" en=\"{r['en']}\" -> linked_to=\"{r['umls_pref_name']}\" "
                      f"(cui={r['cui']})")
    return '\n'.join(lines)


def call_glm(records):
    payload = {
        'model': NV_MODEL,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': format_prompt(records) + '\n\nReturn the answers array.'},
        ],
        'temperature': 0.0,
        'max_tokens': 3072,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    for attempt in range(3):
        try:
            resp = SESSION.post(
                NV_URL,
                headers={'Authorization': f'Bearer {NV_KEY}', 'Content-Type': 'application/json'},
                json=payload, timeout=150)
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content'].strip()
            s = text.find('{'); e = text.rfind('}') + 1
            if s >= 0 and e > s:
                parsed = json.loads(text[s:e])
                answers = parsed.get('answers')
                if answers and len(answers) == len(records):
                    return {a['i']: a for a in answers}
        except Exception as ex:
            print(f'  [warn] prompt attempt {attempt + 1}: {ex}')
            time.sleep(2)
    return None


def main():
    with open(VALID_CUIS_PATH, encoding='utf-8') as f:
        valid_cuis = set(line.strip() for line in f if line.strip())
    print(f'Valid CUIs loaded: {len(valid_cuis):,}')

    batches = [json.loads(l) for l in open(IN_PATH, encoding='utf-8')]
    all_records = [r for b in batches for r in b['records']]
    print(f'Total candidates: {len(all_records):,}')

    done_ids = set()
    if OUT_PATH.exists():
        with open(OUT_PATH, encoding='utf-8') as f:
            for line in f:
                done_ids.add(json.loads(line)['node_id'])
        print(f'Already done (resuming): {len(done_ids):,}')

    remaining = [r for r in all_records if r['node_id'] not in done_ids]
    print(f'Remaining: {len(remaining):,}')
    if not remaining:
        print('Nothing to do.')
        return

    n_prompts = 0
    n_wrong_recuied = 0
    n_wrong_no_cui = 0
    n_wrong_hallucinated = 0
    n_correct = 0
    with open(OUT_PATH, 'a', encoding='utf-8') as out:
        for b_start in range(0, len(remaining), PROMPT_SIZE):
            batch = remaining[b_start:b_start + PROMPT_SIZE]
            answers = call_glm(batch)
            n_prompts += 1
            if answers is None:
                for r in batch:
                    out.write(json.dumps({**r, 'status': 'failed'}, ensure_ascii=False) + '\n')
                out.flush()
                print(f'[prompt {n_prompts}] FAILED ({len(batch)} records)')
                continue
            this_correct = this_recuied = this_no_cui = this_halluc = 0
            for i, r in enumerate(batch):
                ans = answers.get(i, {})
                correct = ans.get('correct')
                rec = {**r, 'status': 'ok', 'correct': correct, 'reason': ans.get('reason')}
                if correct is True:
                    this_correct += 1
                elif correct is False:
                    new_cui = ans.get('new_cui')
                    if new_cui and new_cui not in ('null', 'None', ''):
                        if new_cui in valid_cuis:
                            rec['new_cui'] = new_cui
                            rec['new_pref_name'] = ans.get('new_pref_name')
                            rec['new_cui_verified'] = True
                            this_recuied += 1
                        else:
                            rec['new_cui'] = None
                            rec['new_cui_verified'] = False
                            rec['rejected_new_cui'] = new_cui
                            rec['category'] = 'hallucinated_new_cui'
                            this_halluc += 1
                    else:
                        rec['new_cui'] = None
                        rec['category'] = ans.get('category')
                        this_no_cui += 1
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            out.flush()
            n_correct += this_correct
            n_wrong_recuied += this_recuied
            n_wrong_no_cui += this_no_cui
            n_wrong_hallucinated += this_halluc
            n_done_total = len(done_ids) + b_start + len(batch)
            print(f'[prompt {n_prompts}] correct={this_correct} wrong_relinked={this_recuied} '
                  f'wrong_no_cui={this_no_cui} wrong_hallucinated={this_halluc} '
                  f'(progress: {n_done_total:,}/{len(all_records):,})')

    print(f'\nDone this run. Correct: {n_correct:,}, Wrong->relinked: {n_wrong_recuied:,}, '
          f'Wrong->no CUI (reason given): {n_wrong_no_cui:,}, '
          f'Wrong->hallucinated (rejected): {n_wrong_hallucinated:,}')
    print(f'Written -> {OUT_PATH}')


if __name__ == '__main__':
    main()
