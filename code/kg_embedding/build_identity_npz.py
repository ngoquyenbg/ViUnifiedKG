"""Node embedding variants that carry identity knowledge only, aligned with the terms of the R-GCN embedding file
(for the soft-matching term vectors).
  rand_node : one fixed random vector N(0, s) per node (seed 0), concept identity without structure.
  semtype   : one random vector per UMLS semantic type (first type of the node), semantic type only.
s is the standard deviation of the R-GCN embedding, so the input scale is the same.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, numpy as np
H = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
R = np.load(f'{H}/emb_uofam/rgcn2_d256_s42.npz', allow_pickle=True)
terms, M, NE, nid = R['terms'], R['matrix'], R['node_emb'], R['node_ids']
h = {NE[i].tobytes(): i for i in range(len(NE))}
idx = np.array([h[M[j].tobytes()] for j in range(len(M))])
s = float(NE.std()); d = NE.shape[1]
rng = np.random.default_rng(0)
rand = rng.normal(0, s, size=NE.shape).astype(np.float32)
np.savez_compressed(f'{H}/emb_identity_ablation/rand_node_d256_seed0_c.npz', terms=terms, matrix=rand[idx])
sty = {}
for l in open(f'{H}/nodes.jsonl'):
    x = json.loads(l); st = x.get('semantic_types') or []
    sty[x['id']] = st[0] if st else '__none__'
types = sorted(set(sty.get(n, '__none__') for n in nid))
tv = np.random.default_rng(1).normal(0, s, size=(len(types), d)).astype(np.float32)
t2i = {t: i for i, t in enumerate(types)}
node_t = np.array([t2i[sty.get(n, '__none__')] for n in nid])
semn = tv[node_t]
np.savez_compressed(f'{H}/emb_identity_ablation/semtype_d256_seed1_c.npz', terms=terms, matrix=semn[idx])
json.dump({'std': s, 'n_terms': len(terms), 'n_nodes': len(nid), 'n_semtypes': len(types),
           'nodes_without_semtype': int(sum(sty.get(n, '__none__') == '__none__' for n in nid))},
          open(f'{H}/emb_identity_ablation/build_identity_npz.json', 'w'), indent=1)
print(open(f'{H}/emb_identity_ablation/build_identity_npz.json').read())
