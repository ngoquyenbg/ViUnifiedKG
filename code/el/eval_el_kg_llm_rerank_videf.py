#!/usr/bin/env python3
"""Two-stage entity linking on ViMedNER (EL table). Candidates come from exact string matching and the bi-encoder
f_phi over the Vietnamese terms of the graph, then Qwen3.8-27B (served with vLLM) selects one of the top-k candidates
from the sentence and a description of each candidate taken from the graph (preferred name, semantic type, Vietnamese
synonyms and a definition, the Vietnamese definition when available). Batches of 4 mentions per call, greedy
decoding. Reports f_phi top-1 accuracy, LLM accuracy and Recall@k. eval_el_translated.py and eval_el_namesonly.py reuse
the functions of this file.

  python eval_el_kg_llm_rerank_videf.py --gpu 0 --topk 10
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import pickle
import re
import time
from collections import defaultdict

import numpy as np
import requests
import torch
from transformers import AutoModel, AutoTokenizer

KG = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
EL_TEST = f'{PROJECT_ROOT}/experiments/vimedner/EL_test.jsonl'
CKPT = f'{PROJECT_ROOT}/models/phobert_kgi_warmstart_contrastive'
API = 'http://localhost:8003/v1/chat/completions'
MODEL = 'Qwen/Qwen3.6-27B-FP8'
OUT = f'{PROJECT_ROOT}/experiments/el/vimedner_llm.jsonl'
LLM_BATCH = 4

with open(f'{PROJECT_ROOT}/resources/umls_cui2def.pkl', 'rb') as f:
    UMLS_CUI2DEF = pickle.load(f)
with open(f'{PROJECT_ROOT}/resources/umls_cui2sty.pkl', 'rb') as f:
    UMLS_CUI2STY = pickle.load(f)

SYS_PROMPT = (
    "Ban la bac si chuyen linking thuat ngu y khoa vao mot Knowledge Graph (KG) y "
    "khoa tieng Viet. Voi moi cau hoi, ban duoc cho: cau tieng Viet goc, cum tu can "
    "dinh danh, va mot danh sach ung vien tu KG (so thu tu, ten chinh tieng Viet, loai "
    "semantic type, dong nghia, dinh nghia ngan). Hay chon ung vien PHU HOP NHAT ve mat "
    "y nghia lam sang voi ngu canh cau. Neu 2 ung vien co quan he rong-hep (vd mot cai la "
    "dang tong quat, mot cai la loai con cu the hon), UU TIEN chon ung vien CU THE/HEP "
    "hon neu ngu canh khong noi ro la dang tong quat. Neu khong co ung vien nao phu hop, "
    "tra loi 0.\n"
    "TRA LOI DUNG DINH DANG: moi dong 'cau_so: so_thu_tu_ung_vien', khong giai thich "
    "gi them. Vi du:\n1: 2\n2: 0\n3: 5"
)


def encode_mean(texts, tok, model, device, batch_size=256, max_len=32):
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            b = tok(texts[i:i+batch_size], padding=True, truncation=True, max_length=max_len,
                    return_tensors='pt').to(device)
            out = model(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float()
            v = (out*m).sum(1)/m.sum(1).clamp(min=1e-9)
            vecs.append(v.cpu().numpy())
    return np.concatenate(vecs, 0)


def format_candidates(cand_cuis, cui2node):
    lines = []
    for i, cui in enumerate(cand_cuis, 1):
        node = cui2node.get(cui, {})
        name = node.get('umls_pref_name') or (node.get('vi_terms') or [''])[0]
        vi_terms = list(dict.fromkeys(node.get('vi_terms') or []))[:4]
        vi_defs = node.get('vi_definitions') or []
        if vi_defs:
            definition = vi_defs[0][:200]
        else:
            definition = (UMLS_CUI2DEF.get(cui) or '')[:200]
            if not definition:
                defs = node.get('definitions') or []
                if defs:
                    definition = defs[0][:200]
                elif node.get('description'):
                    definition = node['description'][:200]
        semtype = UMLS_CUI2STY.get(cui, '')
        lines.append(f'  {i}. ten="{name}" loai="{semtype}" dong_nghia={vi_terms} '
                     f'dinh_nghia="{definition}"')
    return '\n'.join(lines)


def build_user_prompt(items):
    blocks = []
    for i, (sent, mention_vi, cand_txt) in enumerate(items, 1):
        blocks.append(
            f'Cau {i}. Cau goc: "{sent}"\n'
            f'  Cum tu can dinh danh: "{mention_vi}"\n'
            f'  Danh sach ung vien:\n0. (khong ung vien nao phu hop)\n{cand_txt}'
        )
    return '\n\n'.join(blocks)


def call_llm(items, max_retries=3):
    user_prompt = build_user_prompt(items)
    for attempt in range(max_retries):
        try:
            resp = requests.post(API, json={
                'model': MODEL,
                'messages': [
                    {'role': 'system', 'content': SYS_PROMPT},
                    {'role': 'user', 'content': user_prompt},
                ],
                'temperature': 0.0,
                'max_tokens': 256,
                'chat_template_kwargs': {'enable_thinking': False},
            }, timeout=120)
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content']
            picks = [None] * len(items)
            for line in text.strip().split('\n'):
                m = re.match(r'\s*(\d+)\s*:\s*(\d+)', line.strip())
                if m:
                    qi, ci = int(m.group(1)) - 1, int(m.group(2))
                    if 0 <= qi < len(items):
                        picks[qi] = ci
            return picks
        except Exception as e:
            print(f'  retry {attempt+1}/{max_retries}: {e}', flush=True)
            time.sleep(3)
    return [None] * len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--topk', type=int, default=10)
    a = ap.parse_args()
    device = torch.device(f'cuda:{a.gpu}')

    print('Doc nodes.jsonl...', flush=True)
    term2cands = defaultdict(list)
    cui2node = {}
    for line in open(KG + '/nodes.jsonl', encoding='utf-8'):
        d = json.loads(line)
        nid, cui = d['id'], d.get('cui', '')
        for t in (d.get('vi_terms') or []):
            k = t.strip().lower()
            if k:
                term2cands[k].append((nid, cui))
        if cui and cui not in cui2node:
            cui2node[cui] = d
    all_terms = sorted(term2cands.keys())

    print(f'Tai checkpoint {CKPT}...', flush=True)
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModel.from_pretrained(CKPT).to(device).eval()
    term_vecs = encode_mean(all_terms, tok, model, device)
    norm = np.linalg.norm(term_vecs, axis=1, keepdims=True); norm[norm == 0] = 1e-9
    term_vecs_n = torch.from_numpy(term_vecs / norm).to(device)

    rows = [json.loads(l) for l in open(EL_TEST, encoding='utf-8')]
    flat = []
    for row in rows:
        sent = row['vi_sentence_str'].strip()
        for e in row['entities']:
            flat.append((sent, e['vi_term'], e['cui']))

    print(f'{len(flat):,} entity', flush=True)
    mentions = [m for _, m, _ in flat]
    q_vecs = encode_mean(mentions, tok, model, device)
    q_norm = np.linalg.norm(q_vecs, axis=1, keepdims=True); q_norm[q_norm == 0] = 1e-9
    q_vecs_n = torch.from_numpy(q_vecs / q_norm).to(device)

    n_total = len(flat)
    all_cand_cuis = [None] * n_total
    BATCH = 128
    for bi in range(0, n_total, BATCH):
        qb = q_vecs_n[bi:bi+BATCH]
        sims = qb @ term_vecs_n.T
        topk_val, topk_idx = torch.topk(sims, a.topk, dim=1)
        topk_idx = topk_idx.cpu().numpy(); topk_val = topk_val.cpu().numpy()
        for j in range(qb.shape[0]):
            idx = bi + j
            mention = flat[idx][1].strip().lower()
            cand_score = {}
            for nid, cui in term2cands.get(mention, []):
                sc = 1.0
                cand_score[cui] = max(cand_score.get(cui, -2), sc)
            for k in range(a.topk):
                t_k = all_terms[topk_idx[j, k]]
                sc = float(topk_val[j, k])
                for nid, cui in term2cands.get(t_k, []):
                    cand_score[cui] = max(cand_score.get(cui, -2), sc)
            ranked = sorted(cand_score.items(), key=lambda kv: -kv[1])[:a.topk]
            all_cand_cuis[idx] = [cui for cui, _ in ranked]
    print('Sinh ung vien xong.', flush=True)

    n_argmax_top1 = n_llm_top1 = n_recall_topk = 0
    fout = open(OUT, 'w', encoding='utf-8')
    for bi in range(0, n_total, LLM_BATCH):
        chunk_idx = list(range(bi, min(bi + LLM_BATCH, n_total)))
        items = []
        for i in chunk_idx:
            sent, mention_vi, gold = flat[i]
            cand_cuis = all_cand_cuis[i]
            cand_txt = format_candidates(cand_cuis, cui2node) if cand_cuis else '  (khong co ung vien)'
            items.append((sent, mention_vi, cand_txt))
        picks = call_llm(items)

        for local_j, i in enumerate(chunk_idx):
            sent, mention_vi, gold = flat[i]
            cand_cuis = all_cand_cuis[i]

            argmax_pred = cand_cuis[0] if cand_cuis else None
            if argmax_pred == gold:
                n_argmax_top1 += 1
            if gold in cand_cuis:
                n_recall_topk += 1

            pick = picks[local_j]
            llm_pred = None
            if pick and 1 <= pick <= len(cand_cuis):
                llm_pred = cand_cuis[pick - 1]
            if llm_pred == gold:
                n_llm_top1 += 1

            fout.write(json.dumps({
                'mention_vi': mention_vi, 'gold': gold, 'argmax_pred': argmax_pred,
                'llm_pick_idx': pick, 'llm_pred': llm_pred, 'cand_cuis': cand_cuis,
            }, ensure_ascii=False) + '\n')
        fout.flush()
        if (bi // LLM_BATCH) % 20 == 0:
            done = min(bi + LLM_BATCH, n_total)
            print(f'  {done}/{n_total}  argmax={100*n_argmax_top1/done:.2f}% '
                 f'llm={100*n_llm_top1/done:.2f}% recall@{a.topk}={100*n_recall_topk/done:.2f}%',
                 flush=True)
    fout.close()

    print(f'\n=== KET QUA tren {n_total} entity (toan bo, dung KG du an) ===')
    print(f'Bi-encoder argmax@1 (khong LLM):   {n_argmax_top1}/{n_total} ({100*n_argmax_top1/n_total:.2f}%)')
    print(f'Bi-encoder + LLM Qwen3.8 rerank@1: {n_llm_top1}/{n_total} ({100*n_llm_top1/n_total:.2f}%)')
    print(f'Recall@{a.topk} (tran ly thuyet):       {n_recall_topk}/{n_total} ({100*n_recall_topk/n_total:.2f}%)')


if __name__ == '__main__':
    main()
