#!/usr/bin/env python3
"""Compute XLM-R vectors (mean pooled, mean vector subtracted) for the term list of a KG embedding file,
aligned row by row with the matrix of that file.

Used for soft matching in KGF. A word that does not exactly match any term receives relu(cosine) times the
embedding of the nearest node.

  python build_soft_kg_termvecs.py --kg_emb <file.npz> --gpu 0 --out <file.npz>
"""
import argparse

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BERT_DEFAULT = 'xlm-roberta-base'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kg_emb', required=True)
    ap.add_argument('--encoder', default=BERT_DEFAULT,
                    help='term encoder (default xlm-roberta-base). The contrastively trained KGI model can be used')
    ap.add_argument('--no_center', action='store_true',
                    help='do not subtract the mean vector')
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    device = torch.device(f'cuda:{a.gpu}')

    d = np.load(a.kg_emb, allow_pickle=True)
    terms = list(d['terms'])
    print(f'{len(terms):,} term (khop 1-1 voi kg_matrix cua {a.kg_emb})', flush=True)
    print(f'Dung encoder: {a.encoder}', flush=True)

    tok = AutoTokenizer.from_pretrained(a.encoder)
    model = AutoModel.from_pretrained(a.encoder).to(device).eval()

    vecs = []
    with torch.no_grad():
        for i in range(0, len(terms), a.batch_size):
            batch = terms[i:i + a.batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=32,
                      return_tensors='pt').to(device)
            out = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            v = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vecs.append(v.cpu().float().numpy())
            if (i // a.batch_size) % 100 == 0:
                print(f'  {i+len(batch):,}/{len(terms):,}', flush=True)
    raw_vecs = np.vstack(vecs).astype(np.float32)

    if a.no_center:
        mean_vec = np.zeros(raw_vecs.shape[1], dtype=np.float32)
        centered = raw_vecs
    else:
        mean_vec = raw_vecs.mean(axis=0)
        centered = raw_vecs - mean_vec
    norm = np.linalg.norm(centered, axis=1, keepdims=True); norm[norm == 0] = 1e-9
    centered_n = (centered / norm).astype(np.float16)

    np.savez(a.out, term_vecs_centered=centered_n, mean_vec=mean_vec.astype(np.float32),
             encoder=np.array([a.encoder], dtype=object))
    print(f'Da luu -> {a.out}  (shape={centered_n.shape})', flush=True)


if __name__ == '__main__':
    main()
