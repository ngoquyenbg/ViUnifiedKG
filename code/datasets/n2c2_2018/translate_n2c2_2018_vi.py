#!/usr/bin/env python3
"""Translate n2c2 2018 segments into Vietnamese, keeping entity positions with the tags <dK> (drug), <rK> (reason),
<aK> (adverse event), and keeping line breaks and de-identification labels [** ... **].

The stages gen / retry / verify / build are as in translate_ade_vi.py. For the full segment sets
(--split full_*), the input is sent to the model as JSON and segments are shuffled before batching.

  python translate_n2c2_2018_vi.py --stage gen|retry|verify|build --split full_test_ent [--workers 12]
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
HERE = Path(PROJECT_ROOT, 'experiments/n2c2_2018')
SPLIT = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'train'
TAGGED = HERE / f'segments_{SPLIT}.jsonl'
RAW = HERE / f'vi_raw_{SPLIT}.jsonl'
VERIFY = HERE / f'vi_verify_{SPLIT}.jsonl'
FINAL = HERE / f'n2c2_2018_{SPLIT}_vi_wseg.jsonl'
API = 'http://localhost:8003/v1/chat/completions'
BATCH = 6 if SPLIT.startswith('full') else 12
SEED = 2026
TAG = re.compile(r'</?([dra]\d+)>')

SYS = """You are a professional English->Vietnamese medical translator. Translate each English text segment from a \
hospital discharge summary into natural, accurate Vietnamese clinical language.
The segments contain XML-like tags: <dK>...</dK> marks a DRUG, <rK>...</rK> marks the REASON (indication) for a drug, \
<aK>...</aK> marks an ADVERSE DRUG EVENT. Tags may be nested.
Keep line breaks (write them as \\n in JSON), list numbering and de-identification placeholders like [**3-18**] or \
[**Hospital1 18**] exactly as they are. Keep common clinical abbreviations (e.g. PO, IV, prn) unchanged.
Rules:
- Keep EVERY tag exactly once, with the same name, around the Vietnamese translation of the SAME phrase. Keep nesting.
- Do not add, remove or rename tags; do not put anything else inside tags.
- Drug names: keep the international generic name (e.g. azithromycin, codeine); translate drug classes \
(e.g. "corticosteroids" -> "corticosteroid", "antibiotics" -> "kháng sinh").
- Reasons and adverse effects: use the Vietnamese term Vietnamese clinicians use.
- Translate the whole segment faithfully; do not summarise or explain.
- Use standard Vietnamese clinical terms, e.g. agitation/agitated -> kích động, protocol -> phác đồ, \
sedation -> an thần, pneumonia -> viêm phổi, hypertension -> tăng huyết áp, baseline -> mức nền, \
"was started on X" -> "được bắt đầu dùng X".
Answer in strict JSON only: {"items": [{"i": 0, "vi": "..."}, ...]}"""

VSYS = """You review English->Vietnamese clinical translations. Each item has the English segment and its Vietnamese \
translation, both with tags <dK>...</dK> (drug), <rK>...</rK> (reason/indication) and <aK>...</aK> (adverse event).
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
    for m in re.finditer(r'<(/?)([dra]\d+)>', tgt):
        if not m.group(1):
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            return False
    return not stack


FULL = SPLIT.startswith('full')


def fmt_gen(tagged_list):
    if FULL:
        return ('Translate the "en" field of EACH item separately (items are independent fragments); return one output '
                'item per input item, same "i".\n' + json.dumps({'items': [{'i': k, 'en': t} for k, t in enumerate(tagged_list)]},
                                                                ensure_ascii=False))
    return '\n'.join(f'{k}. {t}' for k, t in enumerate(tagged_list))


def fmt_verify(pairs):
    if FULL:
        return ('Judge EACH item separately.\n' +
                json.dumps({'items': [{'i': k, 'en': e, 'vi': v} for k, (e, v) in enumerate(pairs)]}, ensure_ascii=False))
    return '\n'.join(f'{k}. EN: {e}\n   VI: {v}' for k, (e, v) in enumerate(pairs))

def call(sysm, user, temp, seed, max_tokens=6000):
    r = requests.post(API, json={'model': MODEL, 'temperature': temp, 'seed': seed, 'max_tokens': max_tokens,
                                 'messages': [{'role': 'system', 'content': sysm}, {'role': 'user', 'content': user}],
                                 'chat_template_kwargs': {'enable_thinking': False}}, timeout=900)
    r.raise_for_status()
    t = r.json()['choices'][0]['message']['content']
    return json.loads(t[t.find('{'):t.rfind('}') + 1])['items']


def gen(limit, workers):
    rows = [json.loads(l) for l in open(TAGGED, encoding='utf-8')]
    if FULL:
        import random
        # Consecutive segments of the same document are not placed in the same batch.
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
            user = fmt_gen([items[j]['tagged_en'] for j in pending])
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
    jobs = [(f'r{k:04d}', [r]) for k, r in enumerate(todo)]
    jobs = [j for j in jobs if j[0] not in done_r]
    print(f'{len(todo)} segments to retranslate, {len(jobs)} batches')

    def run(job):
        b, items = job; res = {}
        for att in range(4):
            pend = [it for it in items if it['id'] not in res]
            if not pend: break
            user = fmt_gen([it['tagged_en'] for it in pend])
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
        user = fmt_verify([(rows[x['id']]['tagged_en'], x['tagged_vi']) for x in its])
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
    LAB = {'d': 'Drug', 'r': 'Reason', 'a': 'ADE'}
    st = Counter()
    with open(FINAL, 'w', encoding='utf-8') as fo:
        for i, r in rows.items():
            if i not in vi: st['dich_loi_the'] += 1; continue
            if not ok.get(i): st['kiem_tra_loai'] += 1; continue
            tv = ' '.join(vi[i].replace('\\n', ' ').split())
            plain, spans, stack, pos = [], {}, [], 0
            for m in re.finditer(r'<(/?)([dra]\d+)>|[^<]+|<', tv):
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
                ents.append({'id': k, 'label': LAB[k[0]], 'vi_term': ' '.join(toks[s_:e_ + 1]),
                             'en_term': r['ents'][k]['en'], 'vi_start_token_idx': s_, 'vi_end_token_idx': e_})
            if bad: st['bien_tach_tu_lech'] += 1; continue
            fo.write(json.dumps({'id': i, 'doc': r['doc'], 'vi_sentence_str': ' '.join(toks), 'en_sentence_str': r['en'],
                                 'entities': ents,
                                 'relations': [{'label': x['label'], 'subject_id': x['subject'], 'object_id': x['object']}
                                               for x in r['rels']]}, ensure_ascii=False) + '\n')
            st['ghi'] += 1; st['quan_he'] += len(r['rels'])
    for k in sorted(st):
        print(f'  {k}: {st[k]}')
    print(f'-> {FINAL}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['prep', 'gen', 'retry', 'verify', 'build'], required=True)
    ap.add_argument('--limit_batches', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--split', choices=['train', 'test'] + [f'full_{a}_{b}' for a in ('train', 'test') for b in ('ent', 'noent')],
                    default='train')
    a = ap.parse_args()
    if a.stage in ('gen', 'retry', 'verify'):
        MODEL = requests.get(API.replace('/chat/completions', '/models'), timeout=10).json()['data'][0]['id']
    {'prep': lambda: print('use prep_segments.py'), 'build': build}.get(a.stage, lambda: None)()
    if a.stage == 'gen':
        gen(a.limit_batches, a.workers)
    elif a.stage == 'retry':
        retry(a.workers)
    elif a.stage == 'verify':
        verify(a.workers)
