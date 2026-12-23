#!/usr/bin/env python3
"""Concatenate the R-GCN and ComplEx embeddings of the same seed into one .npz file.

Each block is centred per dimension and divided by the overall standard deviation of the block before
concatenation, so that both blocks have the same scale. The two input files must have the same node_ids and terms.
The configurations to combine are read from selection.json (model and dimension selected by valid MRR). The script
waits until the files of all seeds exist and then combines them.

  python combine_emb.py --watch
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(PROJECT_ROOT, 'kg_embedding/configs')
EMB = Path(f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG/emb')
SEEDS = (42, 7, 123)


def std_block(x):
    x = x.astype(np.float32)
    mu = x.mean(0, keepdims=True)
    sd = float((x - mu).std())
    return (x - mu) / sd, mu.ravel(), sd


def combine(sel, s):
    r, c = sel['rgcn'], sel['complex']
    pr, pc = EMB / f'{r["name"]}_d{r["dim"]}_s{s}.npz', EMB / f'complex_d{c["dim"]}_s{s}.npz'
    out = EMB / f'combo_{r["name"]}_d{r["dim"]}+complex_d{c["dim"]}_s{s}.npz'
    a, b = np.load(pr, allow_pickle=True), np.load(pc, allow_pickle=True)
    assert np.array_equal(a['node_ids'], b['node_ids']), 'node_ids differ'
    assert np.array_equal(a['terms'], b['terms']), 'terms differ'
    na, mua, sda = std_block(a['node_emb'])
    nb, mub, sdb = std_block(b['node_emb'])
    ma = (a['matrix'].astype(np.float32) - mua) / sda
    mb = (b['matrix'].astype(np.float32) - mub) / sdb
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, terms=a['terms'], node_ids=a['node_ids'],
                        node_emb=np.concatenate([na, nb], 1), matrix=np.concatenate([ma, mb], 1))
    tmp.rename(out)
    meta = {'parts': [str(pr), str(pc)], 'dims': [int(na.shape[1]), int(nb.shape[1])], 'block_std': [sda, sdb],
            'note': 'each block: subtract the per-dimension mean, divide by the overall std of the block, then concatenate'}
    out.with_suffix('.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f'{time.strftime('%F %T')} combined {out.name}: {na.shape[1]}+{nb.shape[1]} dimensions, block std {sda:.4g} / {sdb:.4g}',
          flush=True)


def main():
    sel_p = HERE / 'selection.json'
    todo = set(SEEDS)
    while todo:
        if sel_p.exists():
            sel = json.loads(sel_p.read_text())
            r, c = sel['rgcn'], sel['complex']
            for s in sorted(todo):
                if (EMB / f'{r["name"]}_d{r["dim"]}_s{s}.json').exists() and (EMB / f'complex_d{c["dim"]}_s{s}.json').exists():
                    combine(sel, s)
                    todo.discard(s)
        if todo:
            time.sleep(120)


if __name__ == '__main__':
    assert sys.argv[1:] == ['--watch']
    main()
