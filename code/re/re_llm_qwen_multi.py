#!/usr/bin/env python3
"""Zero-shot RE with Qwen3.8-27B on Vietnamese n2c2 2018, BC5CDR and DDI, with the same design as
re_llm_qwen_kg.py (conditions none / identity / relation). Candidate pairs, gold labels and the linking of entities to
KG nodes are exactly those of the joint model (joint_ner_re.py).

  python re_llm_qwen_multi.py --ds n2c2_2018_full|bc5cdr|ddi --cond none|identity|relation [--split test|dev]
  python re_llm_qwen_multi.py --report     # pair-level F1, paired bootstrap over documents
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import random
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import re_llm_qwen_kg as Q

M = Q.M
HERE = Path(PROJECT_ROOT, 'experiments/n2c2/re')
JD = HERE.parent / 'joint'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'joint'))
import joint_ner_re as J

J.SNAP = Q.SNAP
J.KG_EMB = Q.SNAP / 'emb_uofam' / 'combo_rgcn2_d256+complex_d512_s42.npz'
OUT = HERE / 'llm_kg'
DS = {'n2c2_2018_full': 'n2c2full', 'bc5cdr': 'bc5cdr', 'ddi': 'ddi'}
DESC = {
    'n2c2_2018_full': ('Vietnamese discharge summaries (translated n2c2-2018 medication extraction). Entity types: Drug, '
                       'Reason (the condition a drug is given for), ADE (adverse drug event).',
                       {'Reason-Drug': 'the drug is given for this reason/indication, as stated in the text',
                        'ADE-Drug': 'this adverse event is caused by the drug, as stated in the text'}),
    'bc5cdr': ('Vietnamese PubMed abstracts (translated BioCreative V CDR). Entity types: Chemical, Disease.',
               {'CID': 'the chemical induces/causes the disease, as stated or clearly implied in the text'}),
    'ddi': ('Vietnamese drug labels and MEDLINE sentences (translated DDI corpus). Entity types: drug, brand, group '
            '(drug class), drug_n (substance not approved for human use). The relation is undirected.',
            {'advise': 'a recommendation or advice about using the two drugs together',
             'effect': 'the text describes the effect or pharmacodynamic consequence of the interaction',
             'mechanism': 'the text describes the pharmacokinetic mechanism of the interaction',
             'int': 'an interaction is stated without further detail'}),
}


def system_prompt(ds, cond):
    d, defs = DESC[ds]
    base = (f'You are performing relation extraction on {d} You are given numbered items, each with a sentence where two '
            'entity mentions are marked [E1]...[/E1] and [E2]...[/E2], their entity types, and the relation labels VALID for '
            'this pair (only pick from this list).\n\nA relation is annotated ONLY when the text itself states it for this '
            'specific pair; co-mentioned entities without such a statement are no_relation.\n\nRelation label meanings:\n'
            + '\n'.join(f'- {k}: {v}' for k, v in defs.items())
            + '\n- no_relation: the text does not state any of the relations above between E1 and E2')
    return base + Q.KG_PROMPT.get(cond, '') + Q.TAIL


def fmt(words, a, b):
    toks = [w.replace('_', ' ') for w in words]
    for s, e, tag in sorted([(a[0], a[1], 'E1'), (b[0], b[1], 'E2')], key=lambda x: -x[0]):
        toks[s:e + 1] = [f'[{tag}]'] + toks[s:e + 1] + [f'[/{tag}]']
    return ' '.join(toks)


def build(ds, cond, split='test'):
    raw = J.set_schema(ds, 0, 10)
    recs = J.load(raw[split])
    docs = [r.get('doc', i) for i, r in enumerate(raw[split])]
    if cond != 'none':
        J.KG(recs, 12)
        graph = M.build_graph(); meta = Q.load_meta()
    items, st = [], Counter()
    for ri, r in enumerate(recs):
        for a in r['ents']:
            for b in r['ents']:
                if a == b or (a[2], b[2]) not in J.TP_ALLOWED:
                    continue
                if J.UNDIRECTED and (b[0], b[1]) < (a[0], a[1]):
                    continue
                it = {'sentence': fmt(r['words'], a, b), 'e1_type': a[2], 'e2_type': b[2],
                      'valid_labels': sorted(J.TP_ALLOWED[(a[2], b[2])]) + ['no_relation']}
                if cond != 'none':
                    n1 = r['kg'].get((a[0], a[1])); n2 = r['kg'].get((b[0], b[1]))
                    n1 = M._unify(n1) if n1 else None; n2 = M._unify(n2) if n2 else None
                    it['e1_concept'] = meta.get(n1) if n1 else None
                    it['e2_concept'] = meta.get(n2) if n2 else None
                    st['both linked'] += bool(n1 and n2)
                    if cond == 'relation':
                        it['kg_relations'] = Q.kg_relations(graph, meta, n1, n2)
                        st['with KG relation'] += bool(it['kg_relations'])
                items.append(((ri, a, b), r['rels'].get((a, b), 'no_relation'), docs[ri], it))
    print(f'{ds} {cond}: {len(items)} pairs; {dict(st)}', flush=True)
    return items


def run(ds, cond, workers, split='test'):
    OUT.mkdir(exist_ok=True)
    path = OUT / (f're_qwen_{DS[ds]}_{cond}.jsonl' if split == 'test' else f're_qwen_{DS[ds]}_{cond}_{split}.jsonl')
    done = {json.loads(l)['batch'] for l in open(path)} if path.exists() else set()
    items = build(ds, cond, split)
    batches = [items[i:i + Q.BATCH] for i in range(0, len(items), Q.BATCH)]
    todo = [k for k in range(len(batches)) if k not in done]
    print(f'{len(batches)} batches, remaining {len(todo)}', flush=True)
    sysp = system_prompt(ds, cond)
    lock = threading.Lock(); cnt = [0]

    def call(pay, tries=4):
        import requests, time
        msg = 'Classify the relation for each item:\n' + '\n'.join(json.dumps(x, ensure_ascii=False) for x in pay)
        for t in range(tries):
            try:
                rr = requests.post(Q.API, json={'model': 'Qwen/Qwen3.6-27B-FP8', 'temperature': 0.0, 'max_tokens': 900,
                                                'chat_template_kwargs': {'enable_thinking': False},
                                                'messages': [{'role': 'system', 'content': sysp}, {'role': 'user', 'content': msg}]},
                                   timeout=300)
                rr.raise_for_status()
                txt = rr.json()['choices'][0]['message']['content'].strip()
                return {int(x['i']): x['label'] for x in json.loads(txt[txt.index('{'):txt.rindex('}') + 1])['answers']}
            except Exception as e:
                print(f'  retry {t + 1}: {e}', flush=True); time.sleep(5 * (t + 1))
        return None

    def work(k):
        chunk = batches[k]
        pay = [{'i': j, **it} for j, (_, _, _, it) in enumerate(chunk)]
        res = call(pay)
        if res is None:
            res = {}
            for s0 in range(0, len(pay), Q.SUB):
                r_ = call([{**x, 'i': x['i'] - s0} for x in pay[s0:s0 + Q.SUB]], tries=2)
                if r_ is None:
                    return
                res.update({kk + s0: v for kk, v in r_.items()})
        rec = {'batch': k, 'gold': [g for _, g, _, _ in chunk], 'doc': [d for _, _, d, _ in chunk],
               'pred': [res.get(j, 'no_relation') for j in range(len(chunk))],
               'valid': [res.get(j) in chunk[j][3]['valid_labels'] for j in range(len(chunk))]}
        with lock:
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            cnt[0] += 1
            if cnt[0] % 50 == 0:
                print(f'  {cnt[0]}/{len(todo)}', flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    print('xong', ds, cond, flush=True)


def f1c(c):
    return 200 * c[0] / max(1, 2 * c[0] + c[1] + c[2])


def cnt3(g, p):
    return (int(g == p and g != 'no_relation'), int(p != 'no_relation' and p != g), int(g != 'no_relation' and p != g))


def report():
    res = {}
    for ds, tag in DS.items():
        R = {}
        for cond in ('none', 'identity', 'relation'):
            p = OUT / f're_qwen_{tag}_{cond}.jsonl'
            if not p.exists():
                continue
            rows = sorted((json.loads(l) for l in open(p)), key=lambda r: r['batch'])
            need = {'n2c2full': 545, 'bc5cdr': 324, 'ddi': 261}[tag]
            if len({r['batch'] for r in rows}) != need:
                continue
            by = defaultdict(lambda: [0, 0, 0])
            for r in rows:
                for g, pr, d, v in zip(r['gold'], r['pred'], r['doc'], r['valid']):
                    pr = pr if v else 'no_relation'
                    for j, x in enumerate(cnt3(g, pr)):
                        by[d][j] += x
            R[cond] = by
        if not R:
            continue
        docs = sorted(next(iter(R.values())))
        out = {c: round(f1c([sum(b[d][j] for d in docs) for j in range(3)]), 2) for c, b in R.items()}
        rng = random.Random(0); boot = {}
        for a, b in (('identity', 'none'), ('relation', 'none'), ('relation', 'identity')):
            if a in R and b in R:
                le = 0
                for _ in range(1000):
                    s = [rng.choice(docs) for _ in docs]
                    le += f1c([sum(R[a][d][j] for d in s) for j in range(3)]) - f1c([sum(R[b][d][j] for d in s) for j in range(3)]) <= 0
                boot[f'{a} - {b}'] = {'delta': round(out[a] - out[b], 2), 'p': le / 1000}
        jt = {}
        for arm in ('nokg', 'kg'):
            fs = []
            for sd in (42, 7, 123):
                pth = JD / 'runs' / f'{tag}_{arm}_s{sd}_test_preds_last.jsonl'
                if not pth.exists():
                    continue
                c = [0, 0, 0]
                for l in open(pth):
                    r = json.loads(l)
                    gold = {(tuple(a), tuple(b)): lab for a, b, lab in r['gold_rels']}
                    pred = {(tuple(a), tuple(b)): lab for a, b, lab in r['oracle_rels']}
                    for k in set(gold) | set(pred):
                        for j, x in enumerate(cnt3(gold.get(k, 'no_relation'), pred.get(k, 'no_relation'))):
                            c[j] += x
                fs.append(round(f1c(c), 2))
            jt[arm] = fs
        res[ds] = {'qwen_khong_huan_luyen': out, 'bootstrap_theo_tai_lieu': boot, 'mo_hinh_dong_thoi_RE_gold_muc_cap': jt}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(OUT / 'report_multi.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', choices=list(DS))
    ap.add_argument('--cond', choices=['none', 'identity', 'relation'])
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--split', choices=['test', 'dev'], default='test')
    a = ap.parse_args()
    report() if a.report else run(a.ds, a.cond, a.workers, a.split)
