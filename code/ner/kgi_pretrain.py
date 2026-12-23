#!/usr/bin/env python3
"""Continued pre-training of PhoBERT in the style of UMLS-KGI-BERT (KGI). L = L_MLM + alpha * L_TC, where TC is
triple classification (true/false) on KG triples. Optionally adds a contrastive objective on pairs of synonymous
terms.

  python kgi_pretrain.py --data_dir <data dir> --out_dir <model dir> --epochs 3 --gpu 0
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForMaskedLM, AutoTokenizer,
                          DataCollatorForLanguageModeling, get_cosine_schedule_with_warmup)


class TripleDataset(Dataset):
    def __init__(self, path, tok, max_len=64):
        self.rows = [json.loads(l) for l in open(path, encoding='utf-8')]
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        enc = self.tok(r['text'], truncation=True, max_length=self.max_len,
                       padding='max_length', return_tensors='pt')
        return {'input_ids': enc['input_ids'][0], 'attention_mask': enc['attention_mask'][0],
                'label': torch.tensor(r['label'], dtype=torch.long)}


class ContrastiveDataset(Dataset):

    def __init__(self, path, tok, max_len=32):
        self.rows = [json.loads(l) for l in open(path, encoding='utf-8')]
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return r['anchor'], r['positive'], r['hard_negative']


def _tok_batch(tok, texts, max_len, device):
    enc = tok(list(texts), truncation=True, max_length=max_len, padding=True,
             return_tensors='pt').to(device)
    return enc


class MLMDataset(Dataset):
    def __init__(self, path, max_len=128):
        self.sents = [l.strip() for l in open(path, encoding='utf-8') if l.strip()]
        self.max_len = max_len

    def __len__(self):
        return len(self.sents)

    def __getitem__(self, i):
        return self.sents[i]


class KGIModel(nn.Module):

    def __init__(self, base_name):
        super().__init__()
        self.mlm = AutoModelForMaskedLM.from_pretrained(base_name)
        hid = self.mlm.config.hidden_size
        self.tc_head = nn.Linear(hid, 2)

    def encoder(self):
        return self.mlm.roberta

    def forward_mlm(self, input_ids, attention_mask, labels):
        out = self.mlm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return out.loss

    def forward_tc(self, input_ids, attention_mask, labels):
        out = self.encoder()(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        logits = self.tc_head(cls)
        loss = nn.functional.cross_entropy(logits, labels)
        acc = (logits.argmax(-1) == labels).float().mean().item()
        return loss, acc

    def _mean_pool(self, enc):
        out = self.encoder()(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).float()
        return (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def forward_contrastive(self, enc_a, enc_p, enc_n, temperature=0.05):
        va = nn.functional.normalize(self._mean_pool(enc_a), dim=-1)
        vp = nn.functional.normalize(self._mean_pool(enc_p), dim=-1)
        vn = nn.functional.normalize(self._mean_pool(enc_n), dim=-1)
        B = va.shape[0]
        cands = torch.cat([vp, vn], dim=0)
        sims = (va @ cands.T) / temperature
        target = torch.arange(B, device=va.device)
        loss = nn.functional.cross_entropy(sims, target)
        acc = (sims.argmax(-1) == target).float().mean().item()
        return loss, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='vinai/phobert-base')
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--alpha_tc', type=float, default=1.0,
                    help='weight of the triple classification objective relative to MLM')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--contrastive_pairs', default=None,
                    help='contrastive_pairs.jsonl file (build_contrastive_pairs.py). Enables the InfoNCE contrastive objective on synonym pairs')
    ap.add_argument('--alpha_contrast', type=float, default=1.0)
    ap.add_argument('--contrastive_temp', type=float, default=0.05)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    def _seed_worker(wid):
        s = a.seed + wid
        np.random.seed(s); random.seed(s)

    _gen = torch.Generator(); _gen.manual_seed(a.seed)
    dev = torch.device(f'cuda:{a.gpu}')

    tok = AutoTokenizer.from_pretrained(a.base)
    model = KGIModel(a.base).to(dev)

    triple_ds = TripleDataset(f'{a.data_dir}/triples.jsonl', tok)
    mlm_sents = MLMDataset(f'{a.data_dir}/mlm_corpus.txt')
    mlm_collator = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=0.15)

    def mlm_collate(batch):
        enc = tok(batch, truncation=True, max_length=128, padding=True,
                  return_tensors='pt')
        feats = [{'input_ids': enc['input_ids'][i], 'attention_mask': enc['attention_mask'][i]}
                 for i in range(len(batch))]
        return mlm_collator(feats)

    triple_dl = DataLoader(triple_ds, batch_size=a.batch, shuffle=True, drop_last=True,
                           worker_init_fn=_seed_worker, generator=_gen)
    mlm_dl = DataLoader(mlm_sents, batch_size=a.batch, shuffle=True, drop_last=True,
                        collate_fn=mlm_collate,
                        worker_init_fn=_seed_worker, generator=_gen)

    contrast_dl = None
    if a.contrastive_pairs:
        contrast_ds = ContrastiveDataset(a.contrastive_pairs, tok)
        contrast_dl = DataLoader(contrast_ds, batch_size=a.batch, shuffle=True, drop_last=True,
                                 worker_init_fn=_seed_worker, generator=_gen)
        print(f'  {len(contrast_ds):,} bo ba contrastive (dong nghia that vs hard-negative '
             f'cung nhom ngu nghia)', flush=True)

    steps_per_epoch = len(triple_dl)
    total_steps = int(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)

    print(f'  {len(triple_ds):,} triple-cau, {len(mlm_sents):,} MLM-cau, '
          f'{steps_per_epoch:,} buoc/epoch x {a.epochs} epoch = {total_steps:,} buoc',
          flush=True)

    def cycle(dl):
        while True:
            for b in dl:
                yield b

    mlm_iter = cycle(mlm_dl)
    tri_iter = cycle(triple_dl)
    contrast_iter = cycle(contrast_dl) if contrast_dl is not None else None
    step = 0
    model.train()
    for tri_batch in tri_iter:
        if step >= total_steps:
            break
        mlm_batch = next(mlm_iter)

        tri_ids = tri_batch['input_ids'].to(dev)
        tri_mask = tri_batch['attention_mask'].to(dev)
        tri_lab = tri_batch['label'].to(dev)
        loss_tc, acc_tc = model.forward_tc(tri_ids, tri_mask, tri_lab)

        mlm_ids = mlm_batch['input_ids'].to(dev)
        mlm_mask = mlm_batch['attention_mask'].to(dev)
        mlm_lab = mlm_batch['labels'].to(dev)
        loss_mlm = model.forward_mlm(mlm_ids, mlm_mask, mlm_lab)

        loss = loss_mlm + a.alpha_tc * loss_tc
        loss_contrast, acc_contrast = None, None
        if contrast_iter is not None:
            anchors, positives, hard_negs = next(contrast_iter)
            enc_a = _tok_batch(tok, anchors, 32, dev)
            enc_p = _tok_batch(tok, positives, 32, dev)
            enc_n = _tok_batch(tok, hard_negs, 32, dev)
            loss_contrast, acc_contrast = model.forward_contrastive(
                enc_a, enc_p, enc_n, temperature=a.contrastive_temp)
            loss = loss + a.alpha_contrast * loss_contrast

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        step += 1

        if step % 50 == 0 or step == 1:
            msg = (f'  [{step}/{total_steps}] loss_mlm={loss_mlm.item():.4f} '
                  f'loss_tc={loss_tc.item():.4f} acc_tc={acc_tc:.3f}')
            if loss_contrast is not None:
                msg += f' loss_contrast={loss_contrast.item():.4f} acc_contrast={acc_contrast:.3f}'
            msg += f' lr={sched.get_last_lr()[0]:.2e}'
            print(msg, flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    model.mlm.save_pretrained(a.out_dir)
    tok.save_pretrained(a.out_dir)
    print(f'  Da luu checkpoint -> {a.out_dir}', flush=True)


if __name__ == '__main__':
    main()
