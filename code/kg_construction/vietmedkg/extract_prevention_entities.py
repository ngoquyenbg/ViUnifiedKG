"""Extract the entities mentioned in the free-text prevention column of VietMedKG with GLM-5.2. Each entity gets one
of the entity types, and becomes a prevention_mentions_<type> edge from the disease.

  python extract_prevention_entities.py --key-file <file with the API key>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

import translate_terms_glm as tg
from translate_terms_glm import NV_KEY_FILE
from build_vietmedkg_paper_schema import PREVENTION_RELATION, TRIPLE_RELATION

BASE = Path(PROJECT_ROOT, 'VietMedKG')
PAPER_NODES_PATH = BASE / 'graph_paper_schema' / 'nodes.jsonl'
OUT_PATH = BASE / 'data' / 'linked' / 'vietmedkg_prevention_extracted.jsonl'
PROGRESS = BASE / 'graph_paper_schema' / 'extract_prevention_progress.log'

BATCH_SIZE = 5

ALLOWED_TYPES = sorted(PREVENTION_RELATION)
ALLOWED_TRIPLE_RELATIONS = sorted(TRIPLE_RELATION)

SYS_PROMPT = f"""You are a medical information extractor and translator. Each
input is a Vietnamese disease-prevention advice paragraph. Extract every
SPECIFIC named entity mentioned in it, giving its original Vietnamese
wording, its standard English medical term, and its type.

"type" must be exactly one of: {', '.join(ALLOWED_TYPES)}
- Drug: named medications/drugs (not generic phrases like "kháng sinh"
  alone unless it is the only specific term given).
- DiagnosticTest: named diagnostic tests, lab exams, or monitoring measurements.
- TherapeuticProcedure: named prevention actions, measures, or interventions
  (vaccination, isolation, disinfection, specific medical procedures) --
  NOT vague filler like "theo dõi sát" alone with no specific action named.
- Finding: named symptoms, signs, or complications to watch for or that may
  occur (e.g. "phù não", "suy hô hấp") -- a state or event happening TO the
  patient, not a named disease itself (a named disease is "Disease" below,
  even when mentioned as a risk factor/comorbidity, e.g. "tiểu đường" in a
  list of predisposing conditions is Disease, not Finding). Also distinct
  from TherapeuticProcedure, which are actions taken, not conditions observed.
- Disease: named diseases/conditions as a diagnosable entity in their own
  right (including comorbidities or risk-factor diseases mentioned, even if
  the paragraph's main subject is a different disease).
- Pathogen: named causative organisms (bacteria, viruses, parasites), e.g.
  "vi khuẩn ho gà".
- Anatomy: named body parts/organs/anatomical structures mentioned.
- Food: named individual foods/ingredients mentioned.
- Dish: named prepared dishes/meals mentioned.

Rules:
- Each extracted entity is an object {{"vi": "<original Vietnamese wording>",
  "en": "<standard English medical term>", "type": "<one of the types above>"}}
  -- use the standard English medical term as used in UMLS/clinical
  literature, not a literal word-by-word translation.
- If no entities are found, return an empty list.
- Do not invent entities not present in the text.

Also extract "triples": relations the text expresses BETWEEN two of the
entities you just extracted (not just that they're both mentioned -- an
actual stated relationship, e.g. a drug relieving a symptom, a pathogen
causing a disease, a test diagnosing a condition).

"relation" must be exactly one of: {', '.join(ALLOWED_TRIPLE_RELATIONS)}
Each has a FIXED subject -> object direction -- put entities in this order,
not just "whichever order reads naturally" in the Vietnamese sentence:
- alleviates:          (Drug or TherapeuticProcedure) -> (Finding or Disease it relieves/treats)
- caused_by:           (Disease or Finding)            -> (Pathogen/Drug/Disease that causes it)
- diagnosed_by:        (Disease or Finding)             -> (DiagnosticTest that detects it)
- affects:              (the agent acting)               -> (Anatomy or Finding it acts on)
- part_of:             (Anatomy)                          -> (the larger Anatomy structure it's
  physically/structurally part of), e.g. "tế bào hồng cầu" part_of "máu". ONLY for genuine
  anatomical containment between two Anatomy entities -- do NOT use it for "a disease/finding
  occurs at/in this body part" (e.g. "hen phế quản" is not part_of "phế quản"; that's a
  disease-affecting-an-organ relationship -- use "affects" instead, or omit the triple if
  neither direction reads naturally).
- associated_with:     generic co-occurrence/relation, either order
- contraindicated_for: (Drug or TherapeuticProcedure)   -> (Disease or Finding it should be avoided for)

Rules for triples:
- Each triple is an object {{"subject": "<vi wording, must exactly match one
  of this paragraph's OWN extracted entities>", "relation": "<one of the
  relations above>", "object": "<vi wording, must also match one of this
  paragraph's own extracted entities>"}}.
- Only extract a triple if the text actually states that relationship --
  do not invent one just because two entities appear in the same sentence.
- If no triples apply, return an empty list.
- Return valid JSON only, no explanation.

Input format: each paragraph is wrapped as:
<<<PARAGRAPH id=N>>>
<paragraph text>
<<<END>>>
A paragraph's own text may itself contain internal numbered sub-points
(e.g. "1. Kiểm soát... 2. Cắt đứt...") -- these are NOT separate paragraphs,
just part of that ONE paragraph's own content between its <<<PARAGRAPH>>>
and <<<END>>> tags. Return exactly ONE output object per <<<PARAGRAPH id=N>>>
block, using that block's N as "id" -- regardless of how many numbered
sub-points appear inside it. The number of output objects MUST equal the
number of <<<PARAGRAPH>>> blocks, with ids matching exactly.

Output: {{"extractions": [{{"id": <number>,
  "entities": [{{"vi": "...", "en": "...", "type": "..."}}],
  "triples": [{{"subject": "...", "relation": "...", "object": "..."}}]}}]}}
"""


MAX_CHUNK_CHARS = 3000
CHUNK_BATCH_SIZE = 2


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    lines = text.split('\n')
    chunks = []
    current, current_len = [], 0
    for line in lines:
        if current and current_len + len(line) + 1 > max_chars:
            chunks.append('\n'.join(current))
            current, current_len = [], 0
        current.append(line)
        current_len += len(line) + 1
    if current:
        chunks.append('\n'.join(current))

    final = []
    for c in chunks:
        if len(c) <= max_chars:
            final.append(c)
        else:
            final.extend(c[i:i + max_chars] for i in range(0, len(c), max_chars))
    return final


def merge_extraction_results(results: list[dict]) -> dict:
    seen_entities = {}
    seen_triples = {}
    for r in results:
        for e in r.get('entities', []):
            seen_entities.setdefault((e['vi'], e['type']), e)
        for t in r.get('triples', []):
            seen_triples.setdefault((t['subject'], t['relation'], t['object']), t)
    return {'entities': list(seen_entities.values()), 'triples': list(seen_triples.values())}


def process_long_text(text: str) -> dict:
    chunks = split_into_chunks(text)
    results = []
    n_failed = 0
    for start in range(0, len(chunks), CHUNK_BATCH_SIZE):
        sub = chunks[start:start + CHUNK_BATCH_SIZE]
        batch = list(enumerate(sub))
        result = call_glm_extract(batch)
        if result:
            results.extend(result.values())
        else:
            n_failed += len(sub)
    if n_failed:
        print(f'  [process_long_text] {n_failed}/{len(chunks)} chunks failed, merging the rest')
    return merge_extraction_results(results)


def collect_prevention_texts(nodes_path: Path) -> list[str]:
    seen = set()
    texts = []
    for line in open(nodes_path, encoding='utf-8'):
        node = json.loads(line)
        if node.get('entity_types') != ['advice']:
            continue
        text = node.get('disease_prevention', '').strip()
        if text and text not in seen:
            seen.add(text)
            texts.append(text)
    return texts


def _clean_entity_list(raw_list) -> list[dict]:
    out = []
    for item in raw_list or []:
        if isinstance(item, dict) and item.get('vi') and item.get('type') in ALLOWED_TYPES:
            out.append({'vi': item['vi'], 'en': item.get('en') or '', 'type': item['type']})
    return out


def _clean_triple_list(raw_list) -> list[dict]:
    out = []
    for item in raw_list or []:
        if (isinstance(item, dict) and item.get('subject') and item.get('object')
                and item.get('relation') in ALLOWED_TRIPLE_RELATIONS):
            out.append({'subject': item['subject'], 'relation': item['relation'],
                        'object': item['object']})
    return out


def parse_extractions(data: dict, expected_ids: set) -> dict | None:
    extractions = data.get('extractions', [])
    returned_ids = {int(x['id']) for x in extractions}
    if returned_ids != expected_ids:
        return None
    return {int(x['id']): {'entities': _clean_entity_list(x.get('entities')),
                            'triples': _clean_triple_list(x.get('triples'))}
            for x in extractions}


def call_glm_extract(batch):
    import requests
    expected_ids = {idx for idx, _ in batch}
    blocks = [f'<<<PARAGRAPH id={i}>>>\n{text}\n<<<END>>>' for i, text in batch]
    user = '\n'.join(blocks)
    payload = {
        'model': tg.NV_MODEL,
        'messages': [{'role': 'system', 'content': SYS_PROMPT},
                     {'role': 'user', 'content': user}],
        'temperature': 0.0, 'max_tokens': 6144,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    for _ in range(3):
        try:
            r = tg.SESSION.post(tg.NV_URL, headers={'Authorization': f'Bearer {tg.NV_KEY}',
                                 'Content-Type': 'application/json'}, json=payload, timeout=60)
            if r.status_code == 429:
                import time; time.sleep(5); continue
            r.raise_for_status()
            txt = r.json()['choices'][0]['message']['content']
            if not txt:
                continue
            s = txt.find('{'); e = txt.rfind('}') + 1
            if s >= 0 and e > s:
                data = json.loads(txt[s:e])
                result = parse_extractions(data, expected_ids)
                if result is not None:
                    return result
        except Exception:
            import time; time.sleep(3)
    return None


def append_records(records: list[dict]):
    with open(OUT_PATH, 'a', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='max texts (0=all)')
    ap.add_argument('--key-file', type=str, default=str(NV_KEY_FILE))
    args = ap.parse_args()

    tg.NV_KEY = Path(args.key_file).read_text().strip()

    already_cached = set()
    if OUT_PATH.exists():
        for line in open(OUT_PATH, encoding='utf-8'):
            already_cached.add(json.loads(line)['prevention_text'])

    texts = collect_prevention_texts(PAPER_NODES_PATH)
    todo = [t for t in texts if t not in already_cached]
    n_remaining = len(todo)
    if args.limit:
        todo = todo[:args.limit]
    short_todo = [t for t in todo if len(t) <= MAX_CHUNK_CHARS]
    long_todo = [t for t in todo if len(t) > MAX_CHUNK_CHARS]
    print(f'Unique prevention texts: {len(texts)} | already extracted: {len(texts) - n_remaining} | '
          f'to extract: {len(todo)} (long/chunked: {len(long_todo)})')

    state = {'n_done': 0, 'n_ok': 0}
    total_todo = len(todo)

    for start in range(0, len(short_todo), BATCH_SIZE):
        chunk = short_todo[start:start + BATCH_SIZE]
        batch = list(enumerate(chunk))
        result = call_glm_extract(batch)
        records = []
        if result:
            for j, text in enumerate(chunk):
                ext = result.get(j)
                if ext is not None:
                    records.append({'prevention_text': text, **ext})
                    state['n_ok'] += 1
            append_records(records)
        state['n_done'] += len(chunk)
        line = f"[{state['n_done']}/{total_todo}] batch_ok={bool(result)} total_extracted={state['n_ok']}"
        with open(PROGRESS, 'a') as pf:
            pf.write(line + '\n')
        print(line)

    for text in long_todo:
        result = process_long_text(text)
        append_records([{'prevention_text': text, **result}])
        state['n_done'] += 1
        state['n_ok'] += 1
        line = (f"[{state['n_done']}/{total_todo}] LONG TEXT (len={len(text)}) "
                f"entities={len(result['entities'])} triples={len(result['triples'])}")
        with open(PROGRESS, 'a') as pf:
            pf.write(line + '\n')
        print(line)

    print(f"Done. {state['n_ok']}/{total_todo} texts extracted -> {OUT_PATH}")


if __name__ == '__main__':
    main()
