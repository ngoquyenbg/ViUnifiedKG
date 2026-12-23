#!/usr/bin/env python3
"""Control for EL reranking on ViMedNER. Same candidates, sentences, LLM and batch size as
eval_el_kg_llm_rerank_videf.py, but each candidate is described by its preferred name only. Writes
vimedner_llm_namesonly.jsonl.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from pathlib import Path

import eval_el_kg_llm_rerank_videf as E

H = Path(PROJECT_ROOT, 'experiments/el')
FULL = H / 'vimedner_llm.jsonl'
OUT = H / 'vimedner_llm_namesonly.jsonl'
E.SYS_PROMPT = E.SYS_PROMPT.replace(
    "(so thu tu, ten chinh tieng Viet, loai semantic type, dong nghia, dinh nghia ngan)", "(so thu tu, ten)")
assert '(so thu tu, ten)' in E.SYS_PROMPT

cui2node = {}
for line in open(E.KG + '/nodes.jsonl', encoding='utf-8'):
    d = json.loads(line)
    if d.get('cui') and d['cui'] not in cui2node:
        cui2node[d['cui']] = d


def fmt(cands):
    out = []
    for i, cui in enumerate(cands, 1):
        node = cui2node.get(cui, {})
        out.append(f'  {i}. ten="{node.get("umls_pref_name") or (node.get("vi_terms") or [""])[0]}"')
    return '\n'.join(out)


flat = []
for l in open(E.EL_TEST, encoding='utf-8'):
    row = json.loads(l)
    for e in row['entities']:
        flat.append((row['vi_sentence_str'].strip(), e['vi_term'], e['cui']))
full = [json.loads(l) for l in open(FULL, encoding='utf-8')]
assert len(full) == len(flat) and all(f['mention_vi'] == m and f['gold'] == g for f, (_, m, g) in zip(full, flat))
start = sum(1 for _ in open(OUT)) if OUT.exists() else 0
print(f'{len(flat)} mentions, starting from {start}', flush=True)
n = c = 0
with open(OUT, 'a', encoding='utf-8') as fo:
    for bi in range(start, len(flat), E.LLM_BATCH):
        idx = list(range(bi, min(bi + E.LLM_BATCH, len(flat))))
        items = [(flat[i][0], flat[i][1], fmt(full[i]['cand_cuis']) if full[i]['cand_cuis'] else '  (khong co ung vien)')
                 for i in idx]
        picks = E.call_llm(items)
        for j, i in enumerate(idx):
            cands = full[i]['cand_cuis']; p = picks[j]
            pred = cands[p - 1] if p and 1 <= p <= len(cands) else None
            fo.write(json.dumps({'mention_vi': flat[i][1], 'gold': flat[i][2], 'llm_pick_idx': p, 'llm_pred': pred,
                                 'full_llm_pred': full[i]['llm_pred'], 'argmax_pred': full[i]['argmax_pred']},
                                ensure_ascii=False) + '\n')
            n += 1; c += pred == flat[i][2]
        fo.flush()
        if (bi // E.LLM_BATCH) % 100 == 0:
            print(f'  {bi + len(idx)}/{len(flat)}  accuracy of the new part={100 * c / max(1, n):.2f}%', flush=True)
print('xong', flush=True)
