"""R-BERT baseline (Wu and He, 2019) for RE. Typed markers around the two entities are inserted into the
word-segmented sentence, and the pair representation is [CLS; mean of entity 1; mean of entity 2]. Pairs with
overlapping entities are skipped.

  python train_vi_bert_wseg.py --tag <name> --seed 42 --train_vi <train.jsonl> --test_vi <test.jsonl>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import os
import random
import sys
from collections import Counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
from itertools import permutations
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, precision_score, recall_score

sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = Path(PROJECT_ROOT, 'experiments/n2c2')
CKPT_DIR = Path(PROJECT_ROOT, 'experiments/n2c2/re') / "checkpoints_vi"

REL_TYPES = ['no_relation', 'TeRP', 'TrAP', 'PIP', 'TrCP', 'TeCP', 'TrIP', 'TrNAP', 'TrWP']
REL2IDX   = {r: i for i, r in enumerate(REL_TYPES)}
IDX2REL   = {i: r for i, r in enumerate(REL_TYPES)}
NUM_RELS  = len(REL_TYPES)

VALID_ENT_PAIRS = {
    ('Treatment', 'Problem'),
    ('Test',      'Problem'),
    ('Problem',   'Problem'),
}

ENT_TYPES = ['Problem', 'Test', 'Treatment']


def _overlaps(s1, e1, s2, e2):
    return s1 <= e2 and s2 <= e1


def generate_pairs_vi(record, stats=None):
    tokens   = record.get('vi_sentence_str', record.get('en_sentence_str', '')).split()
    entities = record.get('entities', [])
    rels     = record.get('relations', [])
    rel_map  = {(r['subject_id'], r['object_id']): r['label'] for r in rels}

    examples = []
    for e1, e2 in permutations(entities, 2):
        if (e1['label'], e2['label']) not in VALID_ENT_PAIRS:
            continue
        e1_start = e1.get('vi_start_token_idx', e1.get('en_start_token_idx', 0))
        e1_end   = e1.get('vi_end_token_idx',   e1.get('en_end_token_idx',   0))
        e2_start = e2.get('vi_start_token_idx', e2.get('en_start_token_idx', 0))
        e2_end   = e2.get('vi_end_token_idx',   e2.get('en_end_token_idx',   0))
        if _overlaps(e1_start, e1_end, e2_start, e2_end):
            if stats is not None:
                stats['skipped_overlap'] += 1
            continue
        label = REL2IDX.get(rel_map.get((e1['id'], e2['id']), 'no_relation'), 0)
        examples.append({
            'tokens':  tokens,
            'e1_span': (e1_start, e1_end),
            'e1_type': e1['label'],
            'e2_span': (e2_start, e2_end),
            'e2_type': e2['label'],
            'label':   label,
        })
    return examples


def load_examples_vi(jsonl_path, stats=None):
    examples = []
    for line in open(jsonl_path):
        rec = json.loads(line)
        examples.extend(generate_pairs_vi(rec, stats))
    return examples


def load_examples_vi_sentence_split(jsonl_path, dev_frac, dev_seed, stats=None):
    lines = list(open(jsonl_path))
    idx = list(range(len(lines)))
    random.Random(dev_seed).shuffle(idx)
    dev_idx = set(idx[:max(1, int(len(idx) * dev_frac))])
    tr, dv = [], []
    for i, line in enumerate(lines):
        (dv if i in dev_idx else tr).extend(generate_pairs_vi(json.loads(line), stats))
    return tr, dv


class REDataset(Dataset):
    def __init__(self, examples, tokenizer, max_len=256):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        tokens = ex['tokens']
        e1s, e1e = ex['e1_span']
        e2s, e2e = ex['e2_span']
        e1t, e2t = ex['e1_type'], ex['e2_type']

        marked = []
        for i, tok in enumerate(tokens):
            if i == e1s: marked.append(f'[E1-{e1t}]')
            if i == e2s: marked.append(f'[E2-{e2t}]')
            marked.append(tok)
            if i == e1e: marked.append(f'[/E1-{e1t}]')
            if i == e2e: marked.append(f'[/E2-{e2t}]')

        enc = self.tokenizer(
            marked, is_split_into_words=True,
            max_length=self.max_len, truncation=True, padding='max_length',
            return_tensors='pt',
        )
        input_ids = enc['input_ids'].squeeze(0).tolist()

        def find_span(open_tok, close_tok):
            oid = self.tokenizer.convert_tokens_to_ids(open_tok)
            cid = self.tokenizer.convert_tokens_to_ids(close_tok)
            try:
                s = input_ids.index(oid) + 1
                e = input_ids.index(cid) - 1
                return (max(1, s), max(1, e if e >= s else s))
            except ValueError:
                return (1, 1)

        e1_tok = find_span(f'[E1-{e1t}]', f'[/E1-{e1t}]')
        e2_tok = find_span(f'[E2-{e2t}]', f'[/E2-{e2t}]')

        return {
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'e1_span':        torch.tensor(e1_tok),
            'e2_span':        torch.tensor(e2_tok),
            'label':          torch.tensor(ex['label'], dtype=torch.long),
        }


class BertREVI(nn.Module):
    def __init__(self, bert_model: str, num_rels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(bert_model)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_rels),
        )

    def forward(self, input_ids, attention_mask, e1_span, e2_span):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        cls = h[:, 0]

        def avg_span(spans):
            return torch.stack([h[i, s:e+1].mean(0) for i, (s, e) in enumerate(spans)])

        e1_vec = avg_span(e1_span)
        e2_vec = avg_span(e2_span)

        feat = self.dropout(torch.cat([cls, e1_vec, e2_vec], dim=-1))
        return self.classifier(feat)


def collate(batch):
    return {
        'input_ids':      torch.stack([b['input_ids'] for b in batch]),
        'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
        'e1_span':        torch.stack([b['e1_span'] for b in batch]),
        'e2_span':        torch.stack([b['e2_span'] for b in batch]),
        'label':          torch.stack([b['label'] for b in batch]),
    }


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
                batch['e1_span'].tolist(),
                batch['e2_span'].tolist(),
            )
            all_preds.extend(logits.argmax(-1).cpu().tolist())
            all_labels.extend(batch['label'].tolist())

    labels = list(range(1, NUM_RELS))
    p = precision_score(all_labels, all_preds, labels=labels, average='micro', zero_division=0)
    r = recall_score(all_labels, all_preds, labels=labels, average='micro', zero_division=0)
    f = f1_score(all_labels, all_preds, labels=labels, average='micro', zero_division=0)
    return p, r, f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bert_model', default='vinai/phobert-base')
    parser.add_argument('--ds_jsonl',   default=None)
    parser.add_argument('--epochs',     type=int,   default=20)
    parser.add_argument('--batch_size', type=int,   default=32)
    parser.add_argument('--lr',         type=float, default=2e-5)
    parser.add_argument('--max_len',    type=int,   default=256)
    parser.add_argument('--patience',   type=int,   default=5)
    parser.add_argument('--gpu',        type=int,   default=0)
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--tag',        default=None)
    parser.add_argument('--train_vi', default=None, help='training file (default n2c2_2010_train_vi_abbrev.jsonl)')
    parser.add_argument('--test_vi', default=None, help='test file (default n2c2_2010_test_vi_abbrev.jsonl)')
    parser.add_argument('--sentence_dev_split', action='store_true',
                        help='split the development set by sentence with --dev_frac/--dev_seed instead of by pair')
    parser.add_argument('--dev_frac', type=float, default=0.1)
    parser.add_argument('--dev_seed', type=int, default=1234)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    model_short = args.bert_model.split('/')[-1]
    tag = args.tag or (f'{model_short}_wseg_ds' if args.ds_jsonl else f'{model_short}_wseg')
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = CKPT_DIR.parent / 'logs_vi' / f'{tag}.log'
    log_path.parent.mkdir(exist_ok=True)

    import logging
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    def log(msg):
        print(msg, flush=True)
        logging.info(msg)

    train_file = Path(args.train_vi) if args.train_vi else BASE_DIR / 'n2c2_2010_train_vi_abbrev.jsonl'
    test_file  = Path(args.test_vi) if args.test_vi else BASE_DIR / 'n2c2_2010_test_vi_abbrev.jsonl'

    def file_stamp(p):
        st = Path(p).stat()
        return f'{p} (size={st.st_size} mtime={st.st_mtime:.0f})'

    cmd = ' '.join([sys.executable] + sys.argv)
    log(f'[cmd] {cmd}')
    log(f'[determinism] seed={args.seed} cudnn.deterministic=True cudnn.benchmark=False '
        f'use_deterministic_algorithms=True CUBLAS_WORKSPACE_CONFIG={os.environ.get("CUBLAS_WORKSPACE_CONFIG")} '
        f'PYTHONHASHSEED={os.environ.get("PYTHONHASHSEED")}')
    log(f'[config] model={args.bert_model} tag={tag} device={device}')
    log(f'  train={file_stamp(train_file)}\n  test={file_stamp(test_file)}')

    stats = Counter()
    log('Loading n2c2 VI train...')
    if args.sentence_dev_split:
        train_exs, dev_exs = load_examples_vi_sentence_split(train_file, args.dev_frac, args.dev_seed, stats)
        log(f'  train/dev (split by sentence, dev_frac={args.dev_frac} dev_seed={args.dev_seed}): {len(train_exs)}/{len(dev_exs)}  (skipped overlap: {stats['skipped_overlap']})')
    else:
        train_exs = load_examples_vi(train_file, stats)
        log(f'  n2c2 train examples: {len(train_exs)}  (skipped overlap: {stats["skipped_overlap"]})')

    if args.ds_jsonl:
        log(f'Loading distant supervision: {args.ds_jsonl}')
        ds_exs = load_examples_vi(args.ds_jsonl)
        log(f'  DS examples: {len(ds_exs)}')
        train_exs = train_exs + ds_exs

    test_stats = Counter()
    log('Loading n2c2 VI test...')
    test_exs = load_examples_vi(test_file, test_stats)
    log(f'  test examples: {len(test_exs)}  (skipped overlap: {test_stats["skipped_overlap"]})')

    dist = Counter(e['label'] for e in train_exs)
    log(f'  label dist: { {IDX2REL[k]: v for k, v in sorted(dist.items())} }')

    if not args.sentence_dev_split:
        random.shuffle(train_exs)
        dev_n = max(1, int(len(train_exs) * 0.1))
        dev_exs   = train_exs[:dev_n]
        train_exs = train_exs[dev_n:]
    log(f'  train/dev/test: {len(train_exs)}/{len(dev_exs)}/{len(test_exs)}')

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model)
    special_tokens = [f'{pfx}-{et}]' for et in ENT_TYPES for pfx in ['[E1', '[/E1', '[E2', '[/E2']]
    tokenizer.add_tokens(special_tokens)

    train_ds = REDataset(train_exs, tokenizer, args.max_len)
    dev_ds   = REDataset(dev_exs,   tokenizer, args.max_len)
    test_ds  = REDataset(test_exs,  tokenizer, args.max_len)

    def seed_worker(worker_id):
        ws = torch.initial_seed() % 2**32
        np.random.seed(ws)
        random.seed(ws)
    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)
    loader_kw = dict(collate_fn=collate, num_workers=2, worker_init_fn=seed_worker)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  generator=loader_gen, **loader_kw)
    dev_loader   = DataLoader(dev_ds,   batch_size=args.batch_size, shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, **loader_kw)

    model = BertREVI(args.bert_model, NUM_RELS).to(device)
    model.encoder.resize_token_embeddings(len(tokenizer))

    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': args.lr},
        {'params': model.classifier.parameters(), 'lr': args.lr * 10},
    ], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_dev_f1 = 0.0
    patience_left = args.patience
    best_ckpt = CKPT_DIR / f'{tag}_best.pt'

    log(f'\n{"Epoch":>6} {"Loss":>9} {"Dev-P":>8} {"Dev-R":>8} {"Dev-F1":>8}  Best')
    log('-' * 55)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
                batch['e1_span'].tolist(),
                batch['e2_span'].tolist(),
            )
            loss = criterion(logits, batch['label'].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        dp, dr, df = evaluate(model, dev_loader, device)

        marker = ''
        if df > best_dev_f1:
            best_dev_f1 = df
            torch.save(model.state_dict(), best_ckpt)
            marker = '***'
            patience_left = args.patience
        else:
            patience_left -= 1

        log(f'{epoch:>6}  {avg_loss:>9.4f}  {dp:>8.4f}  {dr:>8.4f}  {df:>8.4f}  {marker}')
        if args.patience > 0 and patience_left == 0:
            log(f'Early stopping at epoch {epoch}.')
            break

    log('\nLoading best checkpoint for test evaluation...')
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    tp, tr, tf = evaluate(model, test_loader, device)
    log(f'[{tag}] Test  P={tp:.4f}  R={tr:.4f}  F1={tf:.4f}')

    result = {'tag': tag, 'test_p': tp, 'test_r': tr, 'test_f1': tf,
              'best_dev_f1': best_dev_f1, 'bert_model': args.bert_model,
              'with_ds': bool(args.ds_jsonl), 'data': str(train_file.name),
              'seed': args.seed, 'epochs': args.epochs, 'patience': args.patience,
              'sentence_dev_split': args.sentence_dev_split, 'dev_frac': args.dev_frac, 'dev_seed': args.dev_seed,
              'deterministic': True, 'cmd': cmd,
              'files': {'train': file_stamp(train_file), 'test': file_stamp(test_file)}}
    with open(CKPT_DIR / f'{tag}_results.json', 'w') as f:
        json.dump(result, f, indent=2)
    log(f'Results saved → checkpoints_vi/{tag}_results.json')


if __name__ == '__main__':
    main()
