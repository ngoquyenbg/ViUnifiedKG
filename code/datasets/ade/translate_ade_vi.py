#!/usr/bin/env python3
"""Translate the ADE corpus into Vietnamese, keeping entity positions with the tags <dK> (drug) and <aK> (adverse
effect).

  prep   : group relations by sentence and insert tags into the English sentence.
  gen    : the large language model translates in batches and keeps the tags. Tag completeness and valid nesting
           are checked.
  retry  : retranslate one by one the sentences whose tags failed the check.
  verify : the model rates each translation (faithful meaning, tags around the right phrase, natural Vietnamese).
  build  : remove tags, segment words with VnCoreNLP and map entities to word indices.

  python translate_ade_vi.py --stage prep|gen|retry|verify|build [--workers 6]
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
HERE = Path(PROJECT_ROOT, 'experiments/ade')
SRC = HERE / 'ade_drug_ade_relation_en.jsonl'
TAGGED = HERE / 'ade_tagged_en.jsonl'
RAW = HERE / 'ade_vi_raw.jsonl'
VERIFY = HERE / 'ade_vi_verify.jsonl'
FINAL = HERE / 'ade_vi_wseg.jsonl'
API = 'http://localhost:8003/v1/chat/completions'
BATCH = 20
SEED = 2026
TAG = re.compile(r'</?([da]\d+)>')

SYS = """You are a professional English->Vietnamese medical translator. Translate each English sentence from a \
pharmacovigilance case report into natural, accurate Vietnamese medical language.
The sentences contain XML-like tags: <dK>...</dK> marks a DRUG, <aK>...</aK> marks an ADVERSE EFFECT. Tags may be \
nested (an adverse effect may contain the drug name).
Rules:
- Keep EVERY tag exactly once, with the same name, around the Vietnamese translation of the SAME phrase. Keep nesting.
- Do not add, remove or rename tags; do not put anything else inside tags.
- Drug names: keep the international generic name (e.g. azithromycin, codeine); translate drug classes \
(e.g. "corticosteroids" -> "corticosteroid", "antibiotics" -> "kháng sinh").
- Adverse effects: use the Vietnamese term Vietnamese clinicians use (e.g. ototoxicity -> độc tính trên tai).
- Translate the whole sentence faithfully; do not summarise or explain.
Answer in strict JSON only: {"items": [{"i": 0, "vi": "..."}, ...]}"""

VSYS = """You review English->Vietnamese medical translations. Each item has the English sentence and its Vietnamese \
translation, both with tags <dK>...</dK> (drug) and <aK>...</aK> (adverse effect).
Answer "ok": true ONLY if: (a) the Vietnamese sentence is faithful (no meaning added, lost or changed); (b) every \
Vietnamese tag wraps exactly the translation of the phrase inside the same English tag (no more, no less); (c) the \
Vietnamese is natural medical language.
Strict JSON only: {"items": [{"i": 0, "ok": true, "why": "<=10 words"}, ...]}"""


def prep():
    R = [json.loads(l) for l in open(SRC, encoding='utf-8')]
    by = defaultdict(lambda: {'D': {}, 'A': {}, 'rel': set()})
    skipped = 0
    for x in R:
        ds, de = x['indexes']['drug']['start_char'], x['indexes']['drug']['end_char']
        es, ee = x['indexes']['effect']['start_char'], x['indexes']['effect']['end_char']
        if not ds or not es:
            skipped += 1; continue
        s = by[x['text']]
        dk = [s['D'].setdefault((a, b), f'd{len(s["D"]) + 1}') for a, b in zip(ds, de)]
        ak = [s['A'].setdefault((a, b), f'a{len(s["A"]) + 1}') for a, b in zip(es, ee)]
        for d in dk:
            for a in ak:
                s['rel'].add((d, a))
    n = 0
    with open(TAGGED, 'w', encoding='utf-8') as fo:
        for idx, (text, s) in enumerate(sorted(by.items())):
            spans = [(a, b, k) for (a, b), k in s['D'].items()] + [(a, b, k) for (a, b), k in s['A'].items()]
            ins = []
            for a, b, k in spans:
                ins.append((a, 1, -(b - a), f'<{k}>')); ins.append((b, 0, (b - a), f'</{k}>'))
            out, last = [], 0
            for pos, kind, _, tok in sorted(ins):
                out.append(text[last:pos]); out.append(tok); last = pos
            out.append(text[last:])
            tagged = ''.join(out)
            ents = {k: {'type': 'Drug' if k[0] == 'd' else 'AE', 'en': text[a:b]} for a, b, k in spans}
            fo.write(json.dumps({'id': idx, 'batch': f'b{idx // BATCH:04d}', 'en': text, 'tagged_en': tagged,
                                 'ents': ents, 'rels': sorted(s['rel'])}, ensure_ascii=False) + '\n')
            n += 1
    print(f'{n} sentences with relations (dropped {skipped} records without offsets) -> {TAGGED}')


def tags_ok(src, tgt):
    want = Counter(TAG.findall(src)); got = Counter(TAG.findall(tgt))
    if want != got or any(v != 2 for v in got.values()):
        return False
    stack = []
    for m in re.finditer(r'<(/?)([da]\d+)>', tgt):
        if not m.group(1):
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            return False
    return not stack


def call(sysm, user, temp, seed, max_tokens=6000):
    r = requests.post(API, json={'model': MODEL, 'temperature': temp, 'seed': seed, 'max_tokens': max_tokens,
                                 'messages': [{'role': 'system', 'content': sysm}, {'role': 'user', 'content': user}],
                                 'chat_template_kwargs': {'enable_thinking': False}}, timeout=900)
    r.raise_for_status()
    t = r.json()['choices'][0]['message']['content']
    return json.loads(t[t.find('{'):t.rfind('}') + 1])['items']


def gen(limit, workers):
    rows = [json.loads(l) for l in open(TAGGED, encoding='utf-8')]
    by = defaultdict(list)
    for r in rows:
        by[r['batch']].append(r)
    done = {json.loads(l)['batch'] for l in open(RAW, encoding='utf-8')} if RAW.exists() else set()
    todo = [b for b in sorted(by) if b not in done][:limit or None]
    print(f'{len(done)} batches translated, remaining {len(todo)}')

    def run(b):
        items = by[b]; res = {}
        pending = list(range(len(items)))
        for att in range(3):
            if not pending: break
            user = '\n'.join(f'{k}. {items[j]["tagged_en"]}' for k, j in enumerate(pending))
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
    jobs = [(f'r{k // 4:04d}', todo[k:k + 4]) for k in range(0, len(todo), 4)]
    jobs = [j for j in jobs if j[0] not in done_r]
    print(f'{len(todo)} sentences to retranslate, {len(jobs)} batches')

    def run(job):
        b, items = job; res = {}
        for att in range(4):
            pend = [it for it in items if it['id'] not in res]
            if not pend: break
            user = '\n'.join(f'{k}. {it["tagged_en"]}' for k, it in enumerate(pend))
            try:
                out = call(SYS, user, 0.4, SEED + 7919 * (att + 1) + sum(map(ord, b)))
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
        user = '\n'.join(f'{k}. EN: {rows[x["id"]]["tagged_en"]}\n   VI: {x["tagged_vi"]}' for k, x in enumerate(its))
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
    vi = {}
    for l in open(RAW, encoding='utf-8'):
        for x in json.loads(l)['items']:
            if x['tagged_vi']: vi[x['id']] = x['tagged_vi']
    ok = {}
    for l in open(VERIFY, encoding='utf-8'):
        for x in json.loads(l)['items']:
            ok[x['id']] = x['ok']
    st = Counter()
    with open(FINAL, 'w', encoding='utf-8') as fo:
        for i, r in sorted(rows.items()):
            if i not in vi: st['dich_loi_the'] += 1; continue
            if not ok.get(i): st['kiem_tra_loai'] += 1; continue
            tv = vi[i]
            plain, spans, stack = [], {}, []
            pos = 0
            for m in re.finditer(r'<(/?)([da]\d+)>|[^<]+|<', tv):
                if m.group(2):
                    if m.group(1): spans[m.group(2)] = (stack.pop()[1], pos)
                    else: stack.append((m.group(2), pos))
                else:
                    plain.append(m.group(0)); pos += len(m.group(0))
            sent = ''.join(plain)
            ns = lambda p: len(sent[:p].replace(' ', ''))
            toks = ' '.join(seg.word_segment(sent)).split()
            offs = char_offsets_of_tokens(toks, strip_underscore=True)
            look = build_char_to_token_index(offs)
            ents, bad = [], False
            for k, (a, b) in spans.items():
                if sent[a:b].strip() == '':
                    bad = True; break
                while a < b and sent[a] == ' ': a += 1
                while b > a and sent[b - 1] == ' ': b -= 1
                s_, e_ = look(ns(a)), look(ns(b) - 1)
                if offs[s_][0] != ns(a) or offs[e_][1] != ns(b):
                    bad = True; break
                ents.append({'id': k, 'label': r['ents'][k]['type'], 'vi_term': ' '.join(toks[s_:e_ + 1]),
                             'en_term': r['ents'][k]['en'], 'vi_start_token_idx': s_, 'vi_end_token_idx': e_})
            if bad:
                st['bien_tach_tu_lech'] += 1; continue
            fo.write(json.dumps({'id': i, 'vi_sentence_str': ' '.join(toks), 'en_sentence_str': r['en'],
                                 'entities': ents,
                                 'relations': [{'label': 'ADE', 'subject_id': d, 'object_id': a} for d, a in r['rels']]},
                                ensure_ascii=False) + '\n')
            st['ghi'] += 1
    for k in sorted(st):
        print(f'  {k}: {st[k]}')
    print(f'-> {FINAL}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['prep', 'gen', 'retry', 'verify', 'build'], required=True)
    ap.add_argument('--limit_batches', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.stage in ('gen', 'retry', 'verify'):
        MODEL = requests.get(API.replace('/chat/completions', '/models'), timeout=10).json()['data'][0]['id']
    {'prep': prep, 'build': build}.get(a.stage, lambda: None)()
    if a.stage == 'gen':
        gen(a.limit_batches, a.workers)
    elif a.stage == 'retry':
        retry(a.workers)
    elif a.stage == 'verify':
        verify(a.workers)
