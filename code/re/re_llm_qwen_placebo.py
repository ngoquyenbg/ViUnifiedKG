#!/usr/bin/env python3
"""Placebo control for LLM-based RE on n2c2 2010. The system prompt is identical to the identity condition of
re_llm_qwen_kg.py, but the fields e1_concept and e2_concept are always empty, so the prompt contains no knowledge.
Same pairs, order and batch size. Writes llm_kg/re_qwen_placebo.jsonl.

  python re_llm_qwen_placebo.py [--workers 8]
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import re_llm_qwen_kg as Q

ap = argparse.ArgumentParser()
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()

path = Q.OUT / 're_qwen_placebo.jsonl'
done = {json.loads(l)['batch'] for l in open(path)} if path.exists() else set()
items = [(k, g, {**it, 'e1_concept': None, 'e2_concept': None}) for k, g, it in Q.build_items('none')]
batches = [items[i:i + Q.BATCH] for i in range(0, len(items), Q.BATCH)]
todo = [b for b in range(len(batches)) if b not in done]
print(f'{len(batches)} batches, remaining {len(todo)}', flush=True)
lock = threading.Lock(); cnt = [0]


def work(b):
    chunk = batches[b]
    pay = [{'i': j, **it} for j, (_, _, it) in enumerate(chunk)]
    res = Q.call('identity', pay)
    if res is None:
        res = {}
        for s0 in range(0, len(pay), Q.SUB):
            sub = [{**x, 'i': x['i'] - s0} for x in pay[s0:s0 + Q.SUB]]
            r_ = Q.call('identity', sub, tries=2)
            if r_ is None:
                return
            res.update({k + s0: v for k, v in r_.items()})
    rec = {'batch': b, 'idx': [k for k, _, _ in chunk], 'gold': [g for _, g, _ in chunk],
           'pred': [res.get(j, 'no_relation') for j in range(len(chunk))], 'parsed': len(res)}
    with lock:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        cnt[0] += 1
        if cnt[0] % 50 == 0:
            print(f'  {cnt[0]}/{len(todo)}', flush=True)


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(work, todo))
print('xong placebo', flush=True)
