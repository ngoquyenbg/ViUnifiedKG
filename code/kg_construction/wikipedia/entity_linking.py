"""Entity linking to UMLS, adapted from NSSC (candidate retrieval, string similarity filtering, LLM disambiguation).

For an entity without a CUI:
  1. a MeSH identifier from Wikidata is mapped to UMLS directly;
  2. candidates are retrieved from the UMLS search service for the English term and filtered by string similarity
     (threshold 0.80). A single remaining candidate is accepted, several candidates are disambiguated by GLM-5.2
     under a closed-set constraint, and with no candidate above 0.80 the candidate of the highest-priority
     vocabulary with similarity of at least 0.65 is taken;
  3. when no candidate is found, GLM-5.2 rewrites the query as a standard English medical name and step 2 is
     repeated.
Requires UMLS_API_KEY (UMLS Terminology Services) and the LLM API key in .int2_key.

  python entity_linking.py --source wikidata --no-llm      # Wikidata entities, lookup only
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import difflib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.stdout.reconfigure(line_buffering=True)

BASE       = Path(PROJECT_ROOT, 'ViMedKGWiki')
DATA       = BASE / 'data'
TRIPLES_WP = DATA / 'triples' / 'triples_classified.jsonl'
TRIPLES_WD = DATA / 'triples' / 'triples_raw_wikidata.jsonl'
OUT_DIR    = DATA / 'entity_links'
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE   = OUT_DIR / 'entity_links.jsonl'

UMLS_API_KEY   = os.environ.get('UMLS_API_KEY', '')
UMLS_BASE      = 'https://uts-ws.nlm.nih.gov/rest'
NV_URL   = 'https://api.int2.net/v1/chat/completions'
NV_MODEL = 'glm-5.2'
NV_KEY_FILE = BASE / '.int2_key'

SOURCE_PRIORITY = ['MSH', 'SNOMEDCT_US', 'NCI', 'ICD10CM', 'FMA', 'OMIM', 'HPO', 'GO']
SIM_HOLD        = 0.80
FALLBACK_SIM_FLOOR = 0.65

def make_session():
    s = requests.Session()
    r = Retry(total=3, backoff_factor=1,
              status_forcelist=[429, 500, 502, 503, 504],
              allowed_methods=['GET', 'POST'])
    s.mount('https://', HTTPAdapter(max_retries=r, pool_connections=64, pool_maxsize=64))
    return s

UMLS_SESSION  = make_session()
NV_SESSION    = make_session()

def read_nv_key():
    if NV_KEY_FILE.exists():
        return NV_KEY_FILE.read_text().strip()
    return ''

NV_KEY = read_nv_key()


def get_candidates(en_term: str, page_size: int = 10) -> list[dict]:
    try:
        r = UMLS_SESSION.get(
            f'{UMLS_BASE}/search/current',
            params={'apiKey': UMLS_API_KEY, 'string': en_term,
                    'returnIdType': 'concept', 'pageSize': page_size},
            timeout=(5, 30))
        r.raise_for_status()
        results = r.json()['result']['results']
        return results
    except Exception as e:
        print(f'  [warn] UMLS search "{en_term}": {e}')
        return []


def get_sem_types(cui: str) -> list[str]:
    try:
        r = UMLS_SESSION.get(
            f'{UMLS_BASE}/content/current/CUI/{cui}',
            params={'apiKey': UMLS_API_KEY}, timeout=(5, 30))
        return [st['name'] for st in r.json()['result'].get('semanticTypes', [])]
    except Exception:
        return []


def mesh_to_cui(mesh_id: str) -> tuple[str | None, str | None]:
    if not mesh_id:
        return None, None
    try:
        r = UMLS_SESSION.get(
            f'{UMLS_BASE}/search/current',
            params={'apiKey': UMLS_API_KEY, 'string': mesh_id,
                    'inputType': 'sourceUi', 'searchType': 'exact',
                    'sabs': 'MSH', 'returnIdType': 'concept'},
            timeout=(5, 30))
        r.raise_for_status()
        results = r.json()['result']['results']
        if results and results[0]['ui'] != 'NONE':
            return results[0]['ui'], results[0]['name']
    except Exception as e:
        print(f'  [warn] MeSH->CUI "{mesh_id}": {e}')
    return None, None


REFORMULATE_PROMPT = """\
You are a biomedical terminology normalizer for UMLS linking.
Given a Vietnamese biomedical term and its rough English gloss, output the single
best canonical English UMLS/MeSH-style term to search with.
Rules: use the standard clinical noun phrase (e.g. "HIV-infected person" -> "HIV Infections",
"malnourished child" -> "Child Nutrition Disorders"). If it is not a real biomedical
concept (a clause, a statistic, a proper name), return an empty string.
Respond in strict JSON only: {"term": "<canonical english term or empty>"}"""

def llm_reformulate(vi_term: str, en_term: str) -> str | None:
    if not NV_KEY:
        return None
    user_msg = f"Vietnamese: \"{vi_term}\"\nRough English: \"{en_term}\"\nCanonical UMLS term?"
    payload = {
        'model': NV_MODEL,
        'messages': [
            {'role': 'system', 'content': REFORMULATE_PROMPT},
            {'role': 'user',   'content': user_msg},
        ],
        'temperature': 0.0,
        'max_tokens': 48,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    for attempt in range(3):
        try:
            resp = NV_SESSION.post(
                NV_URL,
                headers={'Authorization': f'Bearer {NV_KEY}',
                         'Content-Type': 'application/json'},
                json=payload, timeout=60)
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content'].strip()
            s = text.find('{'); e = text.rfind('}') + 1
            if s >= 0 and e > s:
                term = (json.loads(text[s:e]).get('term') or '').strip()
                return term or None
        except Exception as ex:
            print(f'  [warn] reformulate attempt {attempt+1}: {ex}')
            time.sleep(2)
    return None


def string_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()

ADVERSE_EVENT_MARKERS = ('overdose', 'poisoning', 'adverse reaction', 'toxicity',
                         'allergy to', 'intoxication')


def _is_adverse_event_mismatch(term: str, candidate_name: str) -> bool:
    term_lower = term.lower()
    if any(m in term_lower for m in ADVERSE_EVENT_MARKERS):
        return False
    return any(m in candidate_name.lower() for m in ADVERSE_EVENT_MARKERS)


def filter_by_similarity(term: str, candidates: list[dict], hold: float = SIM_HOLD) -> list[dict]:
    scored = [(string_sim(term, c['name']), c) for c in candidates]
    scored.sort(key=lambda x: x[0], reverse=True)

    seen_cui = {}
    for sim, c in scored:
        cui = c['ui']
        if cui not in seen_cui:
            seen_cui[cui] = (sim, c)

    non_adverse = {cui: sc for cui, sc in seen_cui.items()
                   if not _is_adverse_event_mismatch(term, sc[1]['name'])}
    pool = non_adverse if non_adverse else seen_cui

    good = [(sim, c) for sim, c in pool.values() if sim >= hold]
    if good:
        good.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in good]

    plausible = [(sim, c) for sim, c in pool.values() if sim >= FALLBACK_SIM_FLOOR]
    for src in SOURCE_PRIORITY:
        for sim, c in plausible:
            if c.get('rootSource') == src:
                return [c]

    return [c for _, c in sorted(plausible, key=lambda x: x[0], reverse=True)]


SYSTEM_PROMPT = """\
You are a biomedical entity linker specializing in UMLS (Unified Medical Language System).
Given a biomedical term and a list of UMLS candidate concepts, return the single best matching CUI.
If none match, return null.
Always respond in strict JSON only: {"cui": "<CUI>"} or {"cui": null}
No explanation, no extra text."""

def llm_disambiguate(en_term: str, vi_term: str, candidates: list[dict]) -> str | None:
    if not NV_KEY:
        return None
    cand_text = '\n'.join(
        f"  CUI:{c['ui']} | source:{c.get('rootSource','')} | name:{c['name']}"
        for c in candidates[:8]
    )
    user_msg = (
        f"Term to link: \"{en_term}\""
        + (f" (Vietnamese: \"{vi_term}\")" if vi_term else "")
        + f"\n\nCandidates:\n{cand_text}\n\nReturn the best CUI."
    )
    payload = {
        'model': NV_MODEL,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user',   'content': user_msg},
        ],
        'temperature': 0.0,
        'max_tokens': 64,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    for attempt in range(3):
        try:
            resp = NV_SESSION.post(
                NV_URL,
                headers={'Authorization': f'Bearer {NV_KEY}',
                         'Content-Type': 'application/json'},
                json=payload, timeout=60)
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content'].strip()
            s = text.find('{'); e = text.rfind('}') + 1
            if s >= 0 and e > s:
                parsed = json.loads(text[s:e])
                return parsed.get('cui')
        except Exception as ex:
            print(f'  [warn] LLM attempt {attempt+1}: {ex}')
            time.sleep(2)
    return None


def _resolve_from_query(query: str, vi_term: str, base: dict, tag: str,
                        use_llm: bool = True) -> bool:
    candidates = get_candidates(query)
    if not candidates:
        return False

    base['candidates'] = [{'cui': c['ui'], 'name': c['name'],
                           'rootSource': c.get('rootSource', '')}
                          for c in candidates]

    filtered = filter_by_similarity(query, candidates)
    if not filtered:
        return False

    if len(filtered) == 1:
        best = filtered[0]
        base['cui']            = best['ui']
        base['pref_name']      = best['name']
        base['source']         = f'{tag}:string_match'
        base['semantic_types'] = get_sem_types(best['ui'])
        return True

    if use_llm:
        cui = llm_disambiguate(query, vi_term, filtered)
        if cui:
            matched = next((c for c in filtered if c['ui'] == cui), None)
            if matched is not None:
                base['cui']            = cui
                base['pref_name']      = matched['name']
                base['source']         = f'{tag}:llm'
                base['semantic_types'] = get_sem_types(cui)
                return True

    for src in SOURCE_PRIORITY:
        for c in filtered:
            if c.get('rootSource') == src:
                base['cui']            = c['ui']
                base['pref_name']      = c['name']
                base['source']         = f'{tag}:priority_fallback'
                base['semantic_types'] = get_sem_types(c['ui'])
                return True

    best = filtered[0]
    base['cui']            = best['ui']
    base['pref_name']      = best['name']
    base['source']         = f'{tag}:first_result'
    base['semantic_types'] = get_sem_types(best['ui'])
    return True


def link_entity(ent: dict, use_llm: bool = True) -> dict:
    vi_term = ent['vi']
    en_term = (ent.get('en') or '').strip()
    base = {'vi': vi_term, 'en': en_term, 'qid': ent.get('qid'),
            'mesh_id': ent.get('mesh_id'),
            'cui': None, 'pref_name': None,
            'semantic_types': [], 'source': None, 'candidates': []}

    mesh_id = ent.get('mesh_id')
    if mesh_id:
        cui, name = mesh_to_cui(mesh_id)
        if cui:
            base['cui']            = cui
            base['pref_name']      = name
            base['source']         = 'mesh'
            base['semantic_types'] = get_sem_types(cui)
            return base

    if not en_term:
        return base

    if _resolve_from_query(en_term, vi_term, base, tag='nssc', use_llm=use_llm):
        return base

    if use_llm:
        new_term = llm_reformulate(vi_term, en_term)
        if new_term:
            base['reformulated_to'] = new_term
            if _resolve_from_query(new_term, vi_term, base, tag='reformulated', use_llm=True):
                return base

    return base


def load_lookup_cache() -> set[str]:
    resolved = set()
    p = DATA / 'triples' / 'kg_missing_cuis.jsonl'
    if p.exists():
        for line in open(p):
            r = json.loads(line)
            if r.get('cui'):
                resolved.add(r['vi'])
    return resolved


def collect_entities() -> dict:
    seen = {}

    def add(e, source):
        vi = (e.get('text') or '').strip()
        if not vi:
            return
        cui = e.get('umls_cui')
        cui = cui if (cui and cui != 'null') else None
        en  = (e.get('text_en') or e.get('label_en') or '').strip()
        if vi not in seen:
            seen[vi] = {'vi': vi, 'en': en, 'src_cui': cui,
                        'mesh_id': e.get('mesh_id'), 'qid': e.get('qid'),
                        'sources': {source}}
        else:
            d = seen[vi]
            d['sources'].add(source)
            if cui and not d['src_cui']:  d['src_cui'] = cui
            if en and not d['en']:        d['en'] = en
            if e.get('mesh_id') and not d['mesh_id']: d['mesh_id'] = e.get('mesh_id')
            if e.get('qid') and not d['qid']:         d['qid'] = e.get('qid')

    for line in open(TRIPLES_WP):
        obj = json.loads(line)
        if not obj.get('biomedical'):
            continue
        add(obj['subject'], 'wikipedia'); add(obj['object'], 'wikipedia')

    for line in open(TRIPLES_WD):
        obj = json.loads(line)
        if 'subject' in obj:
            add(obj['subject'], 'wikidata'); add(obj['object'], 'wikidata')
        else:
            add(obj, 'wikidata')

    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch',   type=int, default=0, help='max entities to process (0=all)')
    parser.add_argument('--workers', type=int, default=16, help='concurrent worker threads')
    parser.add_argument('--source',  choices=['wikipedia', 'wikidata', 'both'], default='both',
                        help='only link entities that appear in this source')
    parser.add_argument('--no-llm',  action='store_true',
                        help='UMLS lookup only (MeSH + search + priority pick), no Gemma')
    parser.add_argument('--out',     default=str(OUT_FILE), help='output jsonl path')
    args = parser.parse_args()

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    use_llm  = not args.no_llm

    done = set()
    if out_file.exists():
        for line in open(out_file):
            done.add(json.loads(line)['vi'])
    print(f"Already linked: {len(done)}")

    lookup_resolved = load_lookup_cache()
    entities        = collect_entities()

    def src_match(e):
        if args.source == 'both':
            return True
        return args.source in e['sources']

    todo = [e for e in entities.values()
            if not e['src_cui'] and e['vi'] not in lookup_resolved
            and e['vi'] not in done and src_match(e)]
    if args.batch > 0:
        todo = todo[:args.batch]

    print(f"Source filter: {args.source} | use_llm: {use_llm}")
    print(f"To process now: {len(todo)}  (workers={args.workers})  -> {out_file}")

    n_found = n_mesh = n_llm = n_reform = n_notfound = n_done = 0
    write_lock = threading.Lock()

    with open(out_file, 'a') as fout, \
         ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(link_entity, ent, use_llm): ent for ent in todo}
        for fut in as_completed(futures):
            try:
                result = fut.result()
            except Exception as e:
                ent = futures[fut]
                print(f"  [error] {ent['vi']}: {e}")
                continue

            with write_lock:
                fout.write(json.dumps(result, ensure_ascii=False) + '\n')
                fout.flush()
                n_done += 1
                src = result['source'] or ''
                if result['cui']:
                    n_found += 1
                    if src == 'mesh':                 n_mesh   += 1
                    if src.endswith(':llm'):          n_llm    += 1
                    if src.startswith('reformulated'): n_reform += 1
                else:
                    n_notfound += 1
                if n_done % 200 == 0:
                    print(f"[{n_done}/{len(todo)}] found:{n_found} mesh:{n_mesh} "
                          f"llm:{n_llm} reform:{n_reform} notfound:{n_notfound}")

    total = n_found + n_notfound
    print(f"\nDone. Found: {n_found}/{total} ({100*n_found/max(1,total):.1f}%)")
    print(f"  via MeSH:          {n_mesh}")
    print(f"  via Gemma disambig: {n_llm}")
    print(f"  via reformulation:  {n_reform}")
    print(f"  unlinked:           {n_notfound}")
    print(f"Output: {out_file}")


if __name__ == '__main__':
    main()
