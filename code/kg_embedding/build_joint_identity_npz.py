"""Node vector variants for the identity channel of the joint model (identity channel ablation table).
Each file has the node order and keys (node_ids, node_emb) of emb_uofam/combo_rgcn2_d256+complex_d512_s42.npz and is
used with joint_ner_re.py --kg --kg_parts emb --kg_emb <file> (arms id* of joint/run_joint_arms.py). Each block is
centred per dimension and divided by its overall standard deviation, as in the combined file, so the input scale is
the same.
  flag     : zero vector (N x 1), only the match flag remains (gazetteer)
  semtype  : one random 768-dimensional vector per UMLS semantic type (first type of the node, seed 1)
  randnode : one fixed random 768-dimensional vector per node (seed 0), concept identity without description
  text     : XLM-R text features of the node (input of the R-GCN, before message passing), name, terms and type
  complex  : ComplEx d512 only (learned from graph edges, no name)
Writes UnifiedKG/ViUnifiedKG/emb_joint_identity_ablation/{flag,semtype,randnode,text,complex}.npz and build.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, numpy as np
H = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
O = f'{H}/emb_joint_identity_ablation'
os.makedirs(O, exist_ok=True)
C = np.load(f'{H}/emb_uofam/combo_rgcn2_d256+complex_d512_s42.npz', allow_pickle=True)
ids = C['node_ids']; N = len(ids)


def std(X):
    Xc = X - X.mean(0)
    return (Xc / Xc.std()).astype(np.float32)


save = lambda name, E: np.savez(f'{O}/{name}.npz', node_ids=ids, node_emb=E)  # noqa: E731
info = {'n_nodes': N}
save('flag', np.zeros((N, 1), np.float32))
sty = {}
for l in open(f'{H}/nodes.jsonl'):
    x = json.loads(l); st = x.get('semantic_types') or []
    sty[x['id']] = st[0] if st else '__none__'
types = sorted(set(sty.get(n, '__none__') for n in ids)); t2i = {t: i for i, t in enumerate(types)}
tv = np.random.default_rng(1).normal(0, 1, size=(len(types), 768)).astype(np.float32)
save('semtype', tv[np.array([t2i[sty.get(n, '__none__')] for n in ids])])
info['n_semtypes'] = len(types); info['nodes_without_semtype'] = int(sum(sty.get(n, '__none__') == '__none__' for n in ids))
save('randnode', np.random.default_rng(0).normal(0, 1, size=(N, 768)).astype(np.float32))
X = np.load(f'{H}/kg_cui_index_xlmrbase_terms.npz', allow_pickle=True)
pos = {k: i for i, k in enumerate(X['node_ids'].tolist())}
info['text_missing'] = sum(n not in pos for n in ids)
V = X['node_vecs'].astype(np.float32)
T = np.zeros((N, V.shape[1]), np.float32)
for i, n in enumerate(ids):
    if n in pos: T[i] = V[pos[n]]
save('text', std(T))
Z = np.load(f'{H}/emb_uofam/complex_d512_s42.npz', allow_pickle=True)
assert (Z['node_ids'] == ids).all()
save('complex', std(Z['node_emb'].astype(np.float32)))
json.dump(info, open(f'{O}/build.json', 'w'), indent=1); print(info)
