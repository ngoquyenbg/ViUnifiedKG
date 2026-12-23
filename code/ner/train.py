"""Transition-based NER model (PhoBERT + CRF). In the release, train_span.py reuses the functions compute_f1 and
extract_spans of this file.
"""
import patch_env
import argparse
import sys
import json
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from transformers import AutoTokenizer
from transformers import get_linear_schedule_with_warmup

import config as C
from data import (
    load_split, load_n2c2_vi,
    load_umls_vi, NERDataset, collate_fn,
)
from model import TransitionNER

sys.stdout.reconfigure(line_buffering=True)


def setup_logging(log_path):
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    return logging.getLogger()


def compute_f1(preds, golds):
    from seqeval.metrics import precision_score, recall_score, f1_score
    from seqeval.scheme import IOB2
    if not preds:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    p = precision_score(golds, preds, mode='strict', scheme=IOB2, zero_division=0)
    r = recall_score(golds, preds, mode='strict', scheme=IOB2, zero_division=0)
    f1 = f1_score(golds, preds, mode='strict', scheme=IOB2, zero_division=0)
    macro_p = precision_score(golds, preds, mode='strict', scheme=IOB2, average='macro', zero_division=0)
    macro_r = recall_score(golds, preds, mode='strict', scheme=IOB2, average='macro', zero_division=0)
    macro_f1 = f1_score(golds, preds, mode='strict', scheme=IOB2, average='macro', zero_division=0)
    return p, r, f1, macro_p, macro_r, macro_f1


def extract_spans(bio_seq):
    spans = set()
    start = None
    cur_type = None
    for i, label in enumerate(bio_seq):
        if label.startswith('B-'):
            if start is not None:
                spans.add((start, i - 1, cur_type))
            start = i
            cur_type = label[2:]
        elif label.startswith('I-'):
            etype = label[2:]
            if start is None or etype != cur_type:
                if start is not None:
                    spans.add((start, i - 1, cur_type))
                start = i
                cur_type = etype
        else:
            if start is not None:
                spans.add((start, i - 1, cur_type))
                start = None
                cur_type = None
    if start is not None:
        spans.add((start, len(bio_seq) - 1, cur_type))
    return spans


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_golds = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds, golds = model.predict(batch)
            all_preds.extend(preds)
            all_golds.extend(golds)
    return compute_f1(all_preds, all_golds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bert',     default=C.BERT_MODEL)
    parser.add_argument('--datasets', nargs='+',
                        default=['vimedner', 'vimq', 'vietmedner'])
    parser.add_argument('--use_n2c2', action='store_true')
    parser.add_argument('--no_trans', action='store_true',
                        help='disable the auxiliary transition prediction task')
    parser.add_argument('--no_umls',  action='store_true',
                        help='disable UMLS features')
    parser.add_argument('--use_all_splits', action='store_true',
                        help='use train+dev+test of the non-target datasets as training data')
    parser.add_argument('--test_on',  default=None,
                        help='dataset held out for evaluation (with --use_all_splits)')
    parser.add_argument('--augment',  default=None,
                        help='JSONL file of synthetic data {words, bio, transitions}, appended to the training set of the target dataset')
    parser.add_argument('--tag',      default=None)
    parser.add_argument('--epochs',   type=int,   default=C.EPOCHS)
    parser.add_argument('--lr',       type=float, default=C.LR_BERT)
    parser.add_argument('--batch',    type=int,   default=C.BATCH_SIZE)
    parser.add_argument('--gpu',      type=int,   default=C.GPU_ID)
    parser.add_argument('--seed',     type=int,   default=C.SEED)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    bert_short = args.bert.split('/')[-1]
    tag_parts  = [bert_short] + args.datasets
    if args.no_trans: tag_parts.append('notrans')
    if args.no_umls:  tag_parts.append('noumls')
    if args.tag:      tag_parts.append(args.tag)
    tag = '_'.join(tag_parts)

    C.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = setup_logging(C.LOG_DIR / f'{tag}.log')
    log.info(f'[config] bert={args.bert}  datasets={args.datasets}')
    log.info(f'[config] trans_aux={not args.no_trans}  umls={not args.no_umls}  tag={tag}')

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    log.info(f'[config] device={device}')

    log.info('Loading UMLS Vietnamese synonyms...')
    term2semtype, max_term_len, term2cui, num_cuis, _cui2idx = load_umls_vi()
    if args.no_umls:
        term2semtype, max_term_len, term2cui, num_cuis = {}, 1, {}, 0
    log.info(f'  {len(term2semtype):,} UMLS Vietnamese terms  {num_cuis} unique CUIs')

    log.info('Loading datasets...')
    train_recs, dev_recs, test_recs = [], [], []
    for ds in args.datasets:
        splits = C.DATASETS[ds]
        tr = load_split(splits['train'], label_map=C.LABEL_MAP)
        dv = load_split(splits['dev'],   label_map=C.LABEL_MAP)
        te = load_split(splits['test'],  label_map=C.LABEL_MAP)
        if args.use_all_splits and ds != args.test_on:
            train_recs.extend(tr + dv + te)
            log.info(f'  {ds}: {len(tr+dv+te)} ALL splits → train only')
        else:
            train_recs.extend(tr); dev_recs.extend(dv); test_recs.extend(te)
            log.info(f'  {ds}: {len(tr)} train / {len(dv)} dev / {len(te)} test')

    if args.use_n2c2:
        n2c2_tr = load_n2c2_vi(C.N2C2_TRAIN)
        n2c2_te = load_n2c2_vi(C.N2C2_TEST)
        if args.use_all_splits:
            train_recs.extend(n2c2_tr + n2c2_te)
            log.info(f'  n2c2_vi: {len(n2c2_tr)+len(n2c2_te)} ALL splits → train only')
        else:
            train_recs.extend(n2c2_tr)
            test_recs.extend(n2c2_te)
            log.info(f'  n2c2_vi: {len(n2c2_tr)} train / {len(n2c2_te)} test')

    if args.augment:
        aug_recs = [json.loads(line) for line in open(args.augment, encoding='utf-8')]
        train_recs.extend(aug_recs)
        log.info(f'  augment: +{len(aug_recs)} synthetic examples from {args.augment}')

    log.info(f'  total: {len(train_recs)} train / {len(dev_recs)} dev / {len(test_recs)} test')

    log.info(f'Loading tokenizer: {args.bert}')
    tokenizer = AutoTokenizer.from_pretrained(args.bert)

    make_ds   = lambda recs: NERDataset(recs, tokenizer, term2semtype, max_term_len, term2cui)
    tr_loader = DataLoader(make_ds(train_recs), args.batch, shuffle=True,
                           collate_fn=collate_fn, num_workers=2, pin_memory=True)
    dv_loader = DataLoader(make_ds(dev_recs),   args.batch, shuffle=False,
                           collate_fn=collate_fn, num_workers=2, pin_memory=True)
    te_loader = DataLoader(make_ds(test_recs),  args.batch, shuffle=False,
                           collate_fn=collate_fn, num_workers=2, pin_memory=True)

    model = TransitionNER(bert_model=args.bert, num_cuis=num_cuis).to(device)
    log.info(f'  params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

    if args.no_trans:
        C.TRANS_LOSS_W = 0.0

    bert_params = list(model.bert.parameters())
    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith('bert.')]
    optimizer = torch.optim.AdamW([
        {'params': bert_params, 'lr': args.lr},
        {'params': head_params, 'lr': C.LR_HEAD},
    ], weight_decay=C.WEIGHT_DECAY)

    total_steps  = len(tr_loader) * args.epochs
    warmup_steps = total_steps // 10
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps)

    best_f1   = 0.0
    patience  = 0
    ckpt_path = C.CKPT_DIR / f'{tag}_best.pt'

    log.info(f'\n{"Epoch":>5}  {"Loss":>8}  {"CRF":>8}  {"Trans":>8}  '
             f'{"Dev-P":>7}  {"Dev-R":>7}  {"Dev-F1":>8}  {"Best":>8}')
    log.info('-' * 72)

    for epoch in range(1, args.epochs + 1):
        sampling_rate = min(0.5 * (epoch - 1) / max(args.epochs - 1, 1), 0.5)

        model.train()
        total_loss = crf_sum = trans_sum = 0.0
        for batch in tr_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss, crf_l, trans_l = model(batch, sampling_rate=sampling_rate)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            crf_sum    += crf_l.item()
            trans_sum  += trans_l.item()

        n = len(tr_loader)
        p, r, f1, *_ = evaluate(model, dv_loader, device)

        marker = ''
        if f1 > best_f1:
            best_f1 = f1
            patience = 0
            torch.save(model.state_dict(), ckpt_path)
            marker = ' ***'
        else:
            patience += 1

        log.info(f'{epoch:>5}  {total_loss/n:>8.4f}  {crf_sum/n:>8.4f}  '
                 f'{trans_sum/n:>8.4f}  {p:>7.4f}  {r:>7.4f}  '
                 f'{f1:>8.4f}  {best_f1:>8.4f}{marker}')

        if patience >= C.PATIENCE:
            log.info(f'Early stopping at epoch {epoch}.')
            break

    log.info('\nLoading best checkpoint for test evaluation...')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    p, r, f1, macro_p, macro_r, macro_f1 = evaluate(model, te_loader, device)
    log.info(f'[{tag}] Test  P={p:.4f}  R={r:.4f}  F1={f1:.4f}  '
             f'(Macro P={macro_p:.4f}  R={macro_r:.4f}  F1={macro_f1:.4f})')

    result = {'tag': tag, 'test_p': p, 'test_r': r, 'test_f1': f1,
              'test_macro_p': macro_p, 'test_macro_r': macro_r, 'test_macro_f1': macro_f1,
              'best_dev_f1': best_f1}
    with open(C.CKPT_DIR / f'{tag}_results.json', 'w') as f:
        json.dump(result, f, indent=2)
    log.info(f'Results saved → {C.CKPT_DIR}/{tag}_results.json')


if __name__ == '__main__':
    main()
