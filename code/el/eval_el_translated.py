#!/usr/bin/env python3
"""Entity linking on the translated test sets of BC5CDR and NCBI-disease, with the procedure of
eval_el_kg_llm_rerank_videf.py (same graph, bi-encoder, prompt and batch size). The gold standard is the set of CUIs
mapped from the MeSH code of the mention (build_mesh2cui.py), and a prediction is correct when it belongs to this set.

  python eval_el_translated.py --dataset bc5cdr|ncbi --stage cand|llm|report [--gpu 0]
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

V3 = Path(f'{PROJECT_ROOT}/experiments')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_el_kg_llm_rerank_videf as B

HERE = Path(PROJECT_ROOT, 'experiments/el')
DATA = {'bc5cdr': V3 / 'bc5cdr/bc5cdr_test_win.jsonl', 'ncbi': V3 / 'ncbi_disease/ncbi_test_vi_wseg.jsonl'}
MESH2CUI = Path(f'{PROJECT_ROOT}/UnifiedKG/kg_quality/mesh2cui.tsv')


def load_mentions(ds, cui_exists):
    m2c = defaultdict(set)
    for l in open(MESH2CUI, encoding='utf-8'):
        a, b = l.rstrip('\n').split('\t'); m2c[a].add(b)
    flat, st = [], defaultdict(int)
    for l in open(DATA[ds], encoding='utf-8'):
        r = json.loads(l)
        sent = r['vi_sentence_str'].replace('_', ' ').strip()
        for e in r['entities']:
            st['de_cap'] += 1
            codes = [c.replace('MESH:', '') for c in (e.get('mesh') or '').replace('+', '|').split('|') if c and c != '-1']
            gold = sorted({cu for c in codes for cu in m2c.get(c, ())})
            if not gold: st['khong_anh_xa_CUI'] += 1; continue
            if not set(gold) & cui_exists: st['CUI_khong_co_trong_KG'] += 1; continue
            flat.append({'sent': sent, 'mention': e['vi_term'].replace('_', ' '), 'gold': gold, 'label': e['label'],
                         'en': e.get('en_term', '')})
    st['danh_gia'] = len(flat)
    return flat, dict(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=list(DATA), required=True)
    ap.add_argument('--stage', choices=['cand', 'llm', 'report'], required=True)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--topk', type=int, default=10)
    a = ap.parse_args()
    cand_path, llm_path = HERE / f'{a.dataset}_cand.jsonl', HERE / f'{a.dataset}_llm.jsonl'
    if a.stage == 'cand':
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer
        device = torch.device(f'cuda:{a.gpu}')
        term2cands, cui_exists = defaultdict(list), set()
        for line in open(B.KG + '/nodes.jsonl', encoding='utf-8'):
            d = json.loads(line); cui = d.get('cui', '')
            if cui: cui_exists.add(cui)
            for t in (d.get('vi_terms') or []):
                k = t.strip().lower()
                if k: term2cands[k].append((d['id'], cui))
        flat, st = load_mentions(a.dataset, cui_exists)
        print('mentions:', st, flush=True)
        all_terms = sorted(term2cands)
        tok = AutoTokenizer.from_pretrained(B.CKPT); model = AutoModel.from_pretrained(B.CKPT).to(device).eval()
        tv = B.encode_mean(all_terms, tok, model, device); n = np.linalg.norm(tv, axis=1, keepdims=True); n[n == 0] = 1e-9
        tv = torch.from_numpy(tv / n).to(device)
        qv = B.encode_mean([x['mention'] for x in flat], tok, model, device); n = np.linalg.norm(qv, axis=1, keepdims=True); n[n == 0] = 1e-9
        qv = torch.from_numpy(qv / n).to(device)
        with open(cand_path, 'w', encoding='utf-8') as fo:
            for bi in range(0, len(flat), 128):
                val, idx = torch.topk(qv[bi:bi + 128] @ tv.T, a.topk, dim=1)
                val, idx = val.cpu().numpy(), idx.cpu().numpy()
                for j in range(idx.shape[0]):
                    x = flat[bi + j]; m = x['mention'].strip().lower()
                    sm = term2cands.get(m, [])
                    score = {}
                    for _, cui in sm: score[cui] = max(score.get(cui, -2), 1.0)
                    for k in range(a.topk):
                        for _, cui in term2cands.get(all_terms[idx[j, k]], []):
                            score[cui] = max(score.get(cui, -2), float(val[j, k]))
                    cands = [c for c, _ in sorted(score.items(), key=lambda kv: -kv[1])[:a.topk]]
                    fo.write(json.dumps({**x, 'str_first': sm[0][1] if sm else None, 'cands': cands}, ensure_ascii=False) + '\n')
        json.dump(st, open(HERE / f'{a.dataset}_mention_stats.json', 'w'), ensure_ascii=False, indent=1)
    elif a.stage == 'llm':
        import requests
        B.MODEL = requests.get(B.API.replace('/chat/completions', '/models'), timeout=10).json()['data'][0]['id']
        cui2node = {}
        for line in open(B.KG + '/nodes.jsonl', encoding='utf-8'):
            d = json.loads(line); cui = d.get('cui', '')
            if cui and cui not in cui2node: cui2node[cui] = d
        rows = [json.loads(l) for l in open(cand_path, encoding='utf-8')]
        done = sum(1 for _ in open(llm_path, encoding='utf-8')) if llm_path.exists() else 0
        print(f'{done}/{len(rows)} mentions reranked', flush=True)
        with open(llm_path, 'a', encoding='utf-8') as fo:
            for bi in range(done, len(rows), B.LLM_BATCH):
                chunk = rows[bi:bi + B.LLM_BATCH]
                items = [(r['sent'], r['mention'], B.format_candidates(r['cands'], cui2node) if r['cands'] else '  (khong co ung vien)')
                         for r in chunk]
                picks = B.call_llm(items)
                for r, p in zip(chunk, picks):
                    pred = r['cands'][p - 1] if p and 1 <= p <= len(r['cands']) else None
                    fo.write(json.dumps({'mention': r['mention'], 'gold': r['gold'], 'llm_pick': p, 'llm_pred': pred},
                                        ensure_ascii=False) + '\n')
                fo.flush()
                if (bi // B.LLM_BATCH) % 50 == 0: print(f'  {bi + len(chunk)}/{len(rows)}', flush=True)
    else:
        rows = [json.loads(l) for l in open(cand_path, encoding='utf-8')]
        st = json.load(open(HERE / f'{a.dataset}_mention_stats.json'))
        llm = [json.loads(l) for l in open(llm_path, encoding='utf-8')] if llm_path.exists() else []
        N = len(rows); ok = lambda p, g: p is not None and p in g
        res = {'mentions evaluated': N, 'statistics': st,
               'string match (first candidate) Acc@1': round(sum(ok(r['str_first'], r['gold']) for r in rows) / N * 100, 2),
               'f_phi Acc@1': round(sum(ok(r['cands'][0] if r['cands'] else None, r['gold']) for r in rows) / N * 100, 2),
               'f_phi Recall@10': round(sum(bool(set(r['cands']) & set(r['gold'])) for r in rows) / N * 100, 2)}
        if len(llm) == N:
            res['f_phi + LLM Acc@1'] = round(sum(ok(x['llm_pred'], x['gold']) for x in llm) / N * 100, 2)
            res['LLM answer not parsable (format error)'] = sum(1 for x in llm if x['llm_pick'] is None)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        json.dump(res, open(HERE / f'{a.dataset}_report.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
