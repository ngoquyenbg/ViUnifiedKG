#!/usr/bin/env python3
"""Whiten KG embeddings with PCA. Subtract the mean, project on k principal components and divide by the square root
of the eigenvalues. Optionally drop the first d components (all-but-the-top). The transform is fitted on node_emb
and applied in the same way to matrix.

  python whiten_emb.py <in.npz> <out.npz> --k 80 [--drop_top 1]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--k', type=int, required=True)
ap.add_argument('--drop_top', type=int, default=0)
a = ap.parse_args()
z = np.load(a.inp, allow_pickle=True)
X = z['node_emb'].astype(np.float64)
mu = X.mean(0)
C = np.cov((X - mu).T)
ev, V = np.linalg.eigh(C)
o = np.argsort(-ev); ev, V = ev[o], V[:, o]
sel = slice(a.drop_top, a.drop_top + a.k)
W = V[:, sel] / np.sqrt(ev[sel])
f = lambda M: ((M.astype(np.float64) - mu) @ W).astype(np.float32)
NE, MX = f(z['node_emb']), f(z['matrix'])
tmp = Path(a.out).with_suffix('.tmp.npz')
np.savez_compressed(tmp, terms=z['terms'], matrix=MX, node_emb=NE, node_ids=z['node_ids'])
tmp.rename(a.out)
kept = float(ev[sel].sum() / ev.sum())
meta = {'source': a.inp, 'k': a.k, 'drop_top': a.drop_top, 'variance_kept': kept,
        'dropped_top_variance': float(ev[:a.drop_top].sum() / ev.sum()),
        'node_emb_std_per_dim': [float(NE.std(0).min()), float(NE.std(0).max())]}
Path(a.out).with_suffix('.json').write_text(json.dumps(meta, indent=1))
print(f'{Path(a.out).name}: {X.shape[1]} -> {a.k} dimensions (dropped {a.drop_top} leading PCs = {meta['dropped_top_variance'] * 100:.1f}%), kept {kept * 100:.1f}% of variance; std per dimension {meta['node_emb_std_per_dim'][0]:.3f}..{meta['node_emb_std_per_dim'][1]:.3f}')
