#!/usr/bin/env python3
"""Translate DDI 2013 into Vietnamese sentence by sentence, keeping drug entity positions with the tag <dK>. JSON
input, shuffled sentence order and per-sentence checks. The output keeps entity types and interaction relations.

  python translate_ddi_vi.py --stage gen|retry|verify|build --split train|test
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.stdout.reconfigure(line_buffering=True)
HERE = Path(PROJECT_ROOT, 'experiments/ddi')
SPLIT = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'train'
TAGGED = HERE / f'sents_{SPLIT}.jsonl'
RAW = HERE / f'vi_raw_{SPLIT}.jsonl'
VERIFY = HERE / f'vi_verify_{SPLIT}.jsonl'
FINAL = HERE / f'ddi_{SPLIT}_vi_wseg.jsonl'
API = 'http://localhost:8003/v1/chat/completions'
BATCH = 10
SEED = 2026
TAG = re.compile(r'</?(d\d+)>')

SYS = """You are a professional English->Vietnamese pharmacology translator. Translate each sentence (from DrugBank \
drug labels or MEDLINE abstracts about drug-drug interactions) into natural, accurate Vietnamese medical language. \
Sentences are independent; translate each one separately and completely.
The sentences contain XML-like tags: <dK>...</dK> marks a DRUG mention (a generic drug name, a brand name, a drug \
group such as "anticoagulants", or a substance not approved for human use). Tags may be nested.
Rules:
- Keep EVERY tag exactly once, with the same name, around the Vietnamese translation of the SAME phrase. Keep nesting.
- Do not add, remove or rename tags; do not put anything else inside tags.
- Drug and brand names: keep them unchanged (e.g. warfarin, Coumadin, naltrexone). Drug groups: translate to the \
Vietnamese term (e.g. "anticoagulants" -> "thuốc chống đông", "MAO inhibitors" -> "thuốc ức chế MAO").
- Keep interaction meaning exact: "should not be used with", "may increase plasma levels of", "is contraindicated" etc. \
must keep their strength and direction.
- Keep numbers, doses and units unchanged.
Input is JSON {"items": [{"i": 0, "en": "..."}, ...]}.
Answer in strict JSON only: {"items": [{"i": 0, "vi": "..."}, ...]} with one output item per input item."""

VSYS = """You review English->Vietnamese pharmacology translations. Each item has an English sentence and its Vietnamese \
translation, both with tags <dK>...</dK> marking drug mentions.
Answer "ok": true ONLY if: (a) the Vietnamese is faithful (no meaning added, lost or changed; interaction direction and \
strength preserved); (b) every Vietnamese tag wraps exactly the translation of the phrase inside the same English tag \
(no more, no less); (c) the Vietnamese is natural medical language.
Input is JSON {"items": [{"i": 0, "en": "...", "vi": "..."}, ...]}.
Strict JSON only: {"items": [{"i": 0, "ok": true, "why": "<=10 words"}, ...]}"""


def tags_ok(src, tgt):
    want = Counter(TAG.findall(src)); got = Counter(TAG.findall(tgt))
    if want != got or any(v != 2 for v in got.values()):
        return False
    stack = []
    for m in re.finditer(r'<(/?)(d\d+)>', tgt):
        if not m.group(1):
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            return False
    return not stack


def call(sysm, user, temp, seed, max_tokens=6500):
    r = requests.post(API, json={'model': MODEL, 'temperature': temp, 'seed': seed, 'max_tokens': max_tokens,
                                 'messages': [{'role': 'system', 'content': sysm}, {'role': 'user', 'content': user}],
                                 'chat_template_kwargs': {'enable_thinking': False}}, timeout=900)
    r.raise_for_status()
    t = r.json()['choices'][0]['message']['content']
    return json.loads(t[t.find('{'):t.rfind('}') + 1])['items']


def gen(limit, workers):
    rows = [json.loads(l) for l in open(TAGGED, encoding='utf-8')]
    import random
    # Consecutive sentences of the same document are not placed in the same batch.
    random.Random(SEED).shuffle(rows)
    by = defaultdict(list)
    for k, r in enumerate(rows):
        r['batch'] = f'b{k // BATCH:04d}'
        by[r['batch']].append(r)
    done = {json.loads(l)['batch'] for l in open(RAW, encoding='utf-8')} if RAW.exists() else set()
    todo = [b for b in sorted(by) if b not in done][:limit or None]
    print(f'{len(done)} batches translated, remaining {len(todo)}')

    def run(b):
        items = by[b]; res = {}
        pending = list(range(len(items)))
        for att in range(3):
            if not pending: break
            user = json.dumps({'items': [{'i': k, 'en': items[j]['tagged_en']} for k, j in enumerate(pending)]}, ensure_ascii=False)
            try:
                out = call(SYS, user, 0.2, SEED + att * 1000 + sum(map(ord, b)))
            except Exception as ex:
                print(f'  {b}: attempt {att + 1} errors ({str(ex)[:100]})'); time.sleep(10); continue
            nxt = []
            got = {x.get('i'): x.get('vi', '') for x in out if isinstance(x.get('i'), int)}
            for k, j in enumerate(pending):
                v = got.get(k, '')
                if v and tags_ok(items[j]['tagged_en'], v):
                    res[items[j]['id']] = v
                else:
                    nxt.append(j)
            pending = nxt
        return b, [{'id': items[j]['id'], 'tagged_vi': res.get(items[j]['id'])} for j in range(len(items))]

    with open(RAW, 'a', encoding='utf-8') as fo, ThreadPoolExecutor(workers) as ex:
        for b, out in ex.map(run, todo):
            fo.write(json.dumps({'batch': b, 'items': out}, ensure_ascii=False) + '\n'); fo.flush()
            print(f'  {b}: {sum((1 for x in out if x['tagged_vi']))}/{len(out)} sentences with valid tags')


def retry(workers):
    rows = [json.loads(l) for l in open(TAGGED, encoding='utf-8')]
    good = {x['id'] for l in open(RAW, encoding='utf-8') for x in json.loads(l)['items'] if x['tagged_vi']}
    done_r = {json.loads(l)['batch'] for l in open(RAW, encoding='utf-8')}
    todo = [r for r in rows if r['id'] not in good]
    jobs = [(f'r{k:04d}', todo[k:k + 1]) for k in range(0, len(todo), 1)]
    jobs = [j for j in jobs if j[0] not in done_r]
    print(f'{len(todo)} sentences to retranslate, {len(jobs)} batches')

    def run(job):
        b, items = job; res = {}
        for att in range(4):
            pend = [it for it in items if it['id'] not in res]
            if not pend: break
            user = json.dumps({'items': [{'i': k, 'en': it['tagged_en']} for k, it in enumerate(pend)]}, ensure_ascii=False)
            try:
                out = call(SYS, user, 0.4, SEED + 7919 * (att + 1) + sum(map(ord, b)), 4500)
            except Exception as ex:
                print(f'  {b}: attempt {att + 1} errors ({str(ex)[:100]})'); time.sleep(10); continue
            got = {x.get('i'): x.get('vi', '') for x in out if isinstance(x.get('i'), int)}
            for k, it in enumerate(pend):
                v = got.get(k, '')
                if v and tags_ok(it['tagged_en'], v):
                    res[it['id']] = v
        return b, [{'id': it['id'], 'tagged_vi': res.get(it['id'])} for it in items]

    with open(RAW, 'a', encoding='utf-8') as fo, ThreadPoolExecutor(workers) as ex:
        for b, out in ex.map(run, jobs):
            fo.write(json.dumps({'batch': b, 'items': out}, ensure_ascii=False) + '\n'); fo.flush()
            print(f'  {b}: {sum((1 for x in out if x['tagged_vi']))}/{len(out)} with valid tags')


def verify(workers):
    rows = {json.loads(l)['id']: json.loads(l) for l in open(TAGGED, encoding='utf-8')}
    done = {json.loads(l)['batch'] for l in open(VERIFY, encoding='utf-8')} if VERIFY.exists() else set()
    jobs = []
    for line in open(RAW, encoding='utf-8'):
        bt = json.loads(line)
        its = [x for x in bt['items'] if x['tagged_vi']]
        if bt['batch'] not in done and its:
            jobs.append((bt['batch'], its))
    print(f'{len(done)} batches verified, remaining {len(jobs)}')

    def run(job):
        b, its = job
        user = json.dumps({'items': [{'i': k, 'en': rows[x['id']]['tagged_en'], 'vi': x['tagged_vi']} for k, x in enumerate(its)]},
                          ensure_ascii=False)
        for att in range(3):
            try:
                out = call(VSYS, user, 0.0, SEED, 3000)
                res = [{'id': its[x['i']]['id'], 'ok': bool(x.get('ok')), 'why': x.get('why', '')}
                       for x in out if isinstance(x.get('i'), int) and 0 <= x['i'] < len(its)]
                if len(res) != len(its):
                    raise ValueError(f'returned {len(res)}/{len(its)}')
                return b, res
            except Exception as ex:
                print(f'  {b}: attempt {att + 1} errors ({str(ex)[:100]})'); time.sleep(10)
        return b, None

    with open(VERIFY, 'a', encoding='utf-8') as fo, ThreadPoolExecutor(workers) as ex:
        for b, out in ex.map(run, jobs):
            if out is None:
                print(f'  {b}: skipped'); continue
            fo.write(json.dumps({'batch': b, 'items': out}, ensure_ascii=False) + '\n'); fo.flush()
            print(f'  {b}: valid {sum((x['ok'] for x in out))}/{len(out)}')


def build():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
    import py_vncorenlp
    from build_fixed_wseg import char_offsets_of_tokens, build_char_to_token_index
    seg = py_vncorenlp.VnCoreNLP(save_dir=f'{PROJECT_ROOT}/resources/vncorenlp', annotators=['wseg'])
    rows = {json.loads(l)['id']: json.loads(l) for l in open(TAGGED, encoding='utf-8')}
    vi = {x['id']: x['tagged_vi'] for l in open(RAW, encoding='utf-8') for x in json.loads(l)['items'] if x['tagged_vi']}
    ok = {x['id']: x['ok'] for l in open(VERIFY, encoding='utf-8') for x in json.loads(l)['items']}
    LAB = None
    st = Counter()
    with open(FINAL, 'w', encoding='utf-8') as fo:
        for i, r in rows.items():
            if i not in vi: st['dich_loi_the'] += 1; continue
            if not ok.get(i): st['kiem_tra_loai'] += 1; continue
            tv = ' '.join(vi[i].replace('\\n', ' ').split())
            plain, spans, stack, pos = [], {}, [], 0
            for m in re.finditer(r'<(/?)(d\d+)>|[^<]+|<', tv):
                if m.group(2):
                    if m.group(1): spans[m.group(2)] = (stack.pop()[1], pos)
                    else: stack.append((m.group(2), pos))
                else:
                    plain.append(m.group(0)); pos += len(m.group(0))
            sent = ''.join(plain)
            ns = lambda q: len(sent[:q].replace(' ', ''))
            toks = ' '.join(seg.word_segment(sent)).split()
            offs = char_offsets_of_tokens(toks, strip_underscore=True)
            look = build_char_to_token_index(offs)
            ents, bad = [], False
            for k, (a_, b_) in spans.items():
                while a_ < b_ and sent[a_] == ' ': a_ += 1
                while b_ > a_ and sent[b_ - 1] == ' ': b_ -= 1
                if a_ >= b_: bad = True; break
                s_, e_ = look(ns(a_)), look(ns(b_) - 1)
                if offs[s_][0] != ns(a_) or offs[e_][1] != ns(b_):
                    bad = True; break
                ents.append({'id': k, 'label': r['ents'][k]['type'], 'vi_term': ' '.join(toks[s_:e_ + 1]),
                             'en_term': r['ents'][k]['en'], 'vi_start_token_idx': s_, 'vi_end_token_idx': e_})
            if bad: st['bien_tach_tu_lech'] += 1; continue
            fo.write(json.dumps({'id': i, 'doc': r['doc'], 'vi_sentence_str': ' '.join(toks), 'en_sentence_str': r['en'],
                                 'source': r['source'], 'entities': ents,
                                 'relations': [{'label': x['label'], 'subject_id': x['subject'], 'object_id': x['object']}
                                               for x in r['pairs'] if x['label'] != 'no_relation']}, ensure_ascii=False) + '\n')
            st['ghi'] += 1; st['de_cap'] += len(ents)
    for k in sorted(st):
        print(f'  {k}: {st[k]}')
    print(f'-> {FINAL}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['prep', 'gen', 'retry', 'verify', 'build'], required=True)
    ap.add_argument('--limit_batches', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--split', choices=['train', 'dev', 'test'], default='train')
    a = ap.parse_args()
    if a.stage in ('gen', 'retry', 'verify'):
        MODEL = requests.get(API.replace('/chat/completions', '/models'), timeout=10).json()['data'][0]['id']
    {'prep': lambda: print('use prep_ddi.py'), 'build': build}.get(a.stage, lambda: None)()
    if a.stage == 'gen':
        gen(a.limit_batches, a.workers)
    elif a.stage == 'retry':
        retry(a.workers)
    elif a.stage == 'verify':
        verify(a.workers)
