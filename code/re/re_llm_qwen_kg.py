#!/usr/bin/env python3
"""Zero-shot RE on Vietnamese n2c2 2010 with Qwen3.8-27B (FP8, served with vLLM at http://localhost:8003).

The same pairs and order as the supervised model are used, with the same label constraints by entity type pair. The
three conditions differ only in the KG context, and all other instructions are identical:
  none     : no KG.
  identity : adds the UMLS preferred name and semantic type of the two entities.
  relation : also adds the relations between the two nodes (direct edges in both directions, or a path through one
             intermediate node).
Entities are linked through the CUI of the parallel English term, falling back to the Vietnamese term. Batches of 20
pairs, greedy decoding, thinking mode disabled. Results are appended batch by batch to
llm_kg/re_qwen_<cond>[_dev].jsonl, and a rerun skips completed batches.

  python re_llm_qwen_kg.py --cond none|identity|relation [--split test|dev] [--workers 8]
  python re_llm_qwen_kg.py --report
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import importlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(PROJECT_ROOT, 'experiments/n2c2/re')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = importlib.import_module('train_vi_bert_path_gnn_attnpool')
SNAP = Path(f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG')
M.KG_NODES, M.KG_EDGES = SNAP / 'nodes.jsonl', SNAP / 'edges.jsonl'
TEST_VI = M.BASE_DIR / 'n2c2_2010_test_vi_fixed_nogloss_wseg.jsonl'
TEST_EN = M.BASE_DIR / 'n2c2_2010_test_en.jsonl'
TRAIN_VI = M.BASE_DIR / 'n2c2_2010_train_vi_fixed_nogloss_wseg.jsonl'
TRAIN_EN = M.BASE_DIR / 'n2c2_2010_train_en.jsonl'
SPLIT = 'test'
OUT = HERE / 'llm_kg'
API = 'http://localhost:8003/v1/chat/completions'
BATCH = 20
SUB = 5
LABELS = ['TeRP', 'TrAP', 'PIP', 'TrCP', 'TeCP', 'TrIP', 'TrNAP', 'TrWP']

REL_DEFS = {
    'TeRP': 'Test Reveals Problem -- the test reveals or shows the problem',
    'TrAP': 'Treatment is Administered for Problem -- the treatment is given for/to address the problem',
    'PIP': 'Problem Indicates Problem -- one problem indicates, causes, or is a manifestation of the other, as stated in the sentence',
    'TrCP': 'Treatment Causes Problem -- the treatment causes the problem',
    'TeCP': 'Test is Conducted to investigate Problem -- the test is done to evaluate/rule out the problem',
    'TrIP': 'Treatment Improves Problem -- the treatment improves/resolves the problem',
    'TrNAP': 'Treatment is Not Administered because of Problem -- the treatment is withheld/stopped because of the problem',
    'TrWP': 'Treatment Worsens Problem -- the treatment worsens or fails to improve the problem',
    'no_relation': 'the sentence does not state any of the relations above between E1 and E2',
}
BASE_PROMPT = """You are performing clinical relation extraction on Vietnamese clinical notes (translated n2c2-2010 corpus). \
You are given numbered items, each with a sentence where two entity mentions are marked [E1]...[/E1] and [E2]...[/E2], \
their entity types, and the relation labels that are VALID for this entity-type pair (only pick from this list).

A relation is annotated ONLY when the sentence itself states it for this specific pair. Clinical notes often list several \
diagnoses, symptoms, tests or drugs together without relating them; such co-mentioned pairs are no_relation. In particular, \
output PIP only when the sentence explicitly connects the two problems (e.g. "do", "dẫn đến", "gây ra", "thứ phát", \
"biến chứng của", "kèm theo" linking these two mentions).

Relation label meanings:
""" + '\n'.join(f'- {k}: {v}' for k, v in REL_DEFS.items())
KG_PROMPT = {
    'identity': """

Each item also has knowledge from a UMLS-based medical knowledge graph: e1_concept / e2_concept give the normalized UMLS \
concept name and semantic type of each mention (null if the mention could not be linked). Use it to understand what the \
mentions refer to (e.g. abbreviations, informal or translated wording). The sentence remains the primary evidence.""",
    'relation': """

Each item also has knowledge from a UMLS-based medical knowledge graph: e1_concept / e2_concept give the normalized UMLS \
concept name and semantic type of each mention (null if not linked), and kg_relations lists relations recorded in the graph \
between the two concepts (direct edges, or a path through one intermediate concept if there is no direct edge; empty if none). \
Graph relations are GENERAL medical knowledge, not facts about this patient: a recorded relation can support a label only \
when the sentence also expresses it, and the absence of a graph relation does not rule out a relation (the graph is \
incomplete). The sentence remains the primary evidence.""",
}
TAIL = """

For each item output the single best label from its valid-label list ("no_relation" if none holds).
Respond in strict JSON only, one entry per item, in order:
{"answers": [{"i": 0, "label": "TrAP"}, {"i": 1, "label": "no_relation"}]}"""


def system_prompt(cond):
    return BASE_PROMPT + KG_PROMPT.get(cond, '') + TAIL


def fmt_sentence(ex):
    toks = [t.replace('_', ' ') for t in ex['tokens']]
    for s, e, tag in sorted([(*ex['e1_span'], 'E1'), (*ex['e2_span'], 'E2')], key=lambda x: -x[0]):
        toks[s:e + 1] = [f'[{tag}]'] + toks[s:e + 1] + [f'[/{tag}]']
    return ' '.join(toks)


def load_meta():
    meta = {}
    for line in open(M.KG_NODES, encoding='utf-8'):
        n = json.loads(line)
        nid = M._unify(n['cui'] if n.get('cui') else n['id'])
        name = n.get('umls_pref_name') or n.get('text_en') or (n.get('vi_terms') or [None])[0]
        st = (n.get('semantic_types') or [None])[0]
        meta[nid] = f'{name} ({st})' if name and st else name
    return meta


def kg_relations(graph, meta, n1, n2):
    if not n1 or not n2 or n1 == n2:
        return []
    nm = lambda x: meta.get(x) or x
    direct = set()
    for r, y in graph.get(n1, []):
        if y == n2:
            direct.add(f'E1 {r[:-4]} <- E2' if r.endswith('_inv') else f'E1 -{r}-> E2')
    if direct:
        return sorted(direct)
    hops = M.bidir_bfs_path(graph, n1, n2, max_depth=2)
    if not hops:
        return []
    chain, cur = ['E1'], n1
    for r, nxt in hops:
        chain.append(f'<-{r[:-4]}-' if r.endswith('_inv') else f'-{r}->')
        chain.append('E2' if nxt == n2 else nm(nxt))
    return [' '.join(chain)]


def call(cond, items, tries=4):
    msg = 'Classify the relation for each item:\n' + '\n'.join(json.dumps(it, ensure_ascii=False) for it in items)
    for attempt in range(tries):
        try:
            r = requests.post(API, json={'model': 'Qwen/Qwen3.6-27B-FP8', 'temperature': 0.0, 'max_tokens': 900,
                                         'chat_template_kwargs': {'enable_thinking': False},
                                         'messages': [{'role': 'system', 'content': system_prompt(cond)},
                                                      {'role': 'user', 'content': msg}]}, timeout=300)
            r.raise_for_status()
            txt = r.json()['choices'][0]['message']['content'].strip()
            txt = txt[txt.index('{'):txt.rindex('}') + 1]
            return {int(a['i']): a['label'] for a in json.loads(txt)['answers']}
        except Exception as e:
            print(f'  retry {attempt + 1}: {e}', flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def build_items(cond):
    exs = (M.load_examples_vi(TEST_VI, TEST_EN, Counter()) if SPLIT == 'test'
           else M.load_examples_vi_split(TRAIN_VI, TRAIN_EN, 0.1, 1234, Counter())[1])
    items = []
    if cond != 'none':
        graph = M.build_graph(); t2n = M.build_term2node(M.KG_NODES)
        e2c = M.build_en_term2cui(M.N2C2_UMLS_ENRICHED_PATH); meta = load_meta()
    st = Counter()
    for k, ex in enumerate(exs):
        it = {'sentence': fmt_sentence(ex), 'e1_type': ex['e1_type'], 'e2_type': ex['e2_type'],
              'valid_labels': sorted(M.TYPE_PAIR_ALLOWED_LABELS[(ex['e1_type'], ex['e2_type'])])}
        if cond != 'none':
            n1 = M.resolve_node(ex['e1_vi'], ex['e1_en'], t2n, e2c); n2 = M.resolve_node(ex['e2_vi'], ex['e2_en'], t2n, e2c)
            n1, n2 = (M._unify(n1) if n1 else None), (M._unify(n2) if n2 else None)
            it['e1_concept'] = meta.get(n1) if n1 else None
            it['e2_concept'] = meta.get(n2) if n2 else None
            st['both linked'] += bool(n1 and n2)
            if cond == 'relation':
                it['kg_relations'] = kg_relations(graph, meta, n1, n2)
                st['with KG relation'] += bool(it['kg_relations'])
        items.append((k, M.IDX2REL[ex['label']], it))
    print(f'{len(items)} pairs; {dict(st)}', flush=True)
    return items


def run(cond, workers):
    OUT.mkdir(exist_ok=True)
    path = OUT / (f're_qwen_{cond}.jsonl' if SPLIT == 'test' else f're_qwen_{cond}_{SPLIT}.jsonl')
    done = {json.loads(l)['batch'] for l in open(path)} if path.exists() else set()
    items = build_items(cond)
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    todo = [b for b in range(len(batches)) if b not in done]
    print(f'{len(batches)} batches, remaining {len(todo)}', flush=True)
    lock = threading.Lock(); cnt = [0]

    def work(b):
        chunk = batches[b]
        pay = [{'i': j, **it} for j, (_, _, it) in enumerate(chunk)]
        res = call(cond, pay)
        if res is None:
            res = {}
            for s0 in range(0, len(pay), SUB):
                sub = [{**x, 'i': x['i'] - s0} for x in pay[s0:s0 + SUB]]
                r_ = call(cond, sub, tries=2)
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
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    print('xong', cond, flush=True)


def report():
    res = {}
    for cond in ('none', 'identity', 'relation'):
        p = OUT / f're_qwen_{cond}.jsonl'
        if not p.exists():
            continue
        g, pr, parsed, n = [], [], 0, 0
        for l in open(p):
            r = json.loads(l); g += r['gold']; pr += r['pred']; parsed += r['parsed']; n += len(r['gold'])
        tp = Counter(); fp = Counter(); fn = Counter()
        for a, b in zip(g, pr):
            if b == a and a != 'no_relation': tp[a] += 1
            else:
                if b != 'no_relation': fp[b] += 1
                if a != 'no_relation': fn[a] += 1
        T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
        P = T / max(1, T + F); R = T / max(1, T + N)
        per = {lab: round(200 * tp[lab] / max(1, 2 * tp[lab] + fp[lab] + fn[lab]), 2) for lab in LABELS}
        res[cond] = {'n': n, 'P': round(100 * P, 2), 'R': round(100 * R, 2), 'F1': round(200 * P * R / max(1e-9, P + R), 2),
                     'parsable answers %': round(100 * parsed / max(1, n), 2), 'per label': per}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(OUT / 'report.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', choices=['none', 'identity', 'relation'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--split', choices=['test', 'dev'], default='test')
    a = ap.parse_args()
    SPLIT = a.split
    report() if a.report else run(a.cond, a.workers)
