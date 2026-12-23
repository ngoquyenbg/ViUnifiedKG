#!/usr/bin/env python3
"""Train node embeddings of ViUnifiedKG.

Models:
  complex : ComplEx (N3 regularisation) on all edges.
  rgcn    : two-layer R-GCN (basis decomposition) on XLM-R text features of the nodes, ComplEx decoder.
  rgcn2   : as rgcn, plus a learned vector for each node; inference on the whole graph.

Each relation has its own inverse relation. 0.5% + 0.5% of the edges are held out as valid/test sets (fixed for all
models). Evaluation uses filtered MRR and Hits@k in both directions, and the checkpoint is selected by valid MRR.
Only the most frequent relation types are kept (--rel_top). The remaining types are merged into one label.

  python build_kg_emb.py --snap <graph dir> --model rgcn2 --dim 256 --seed 42 --out <file.npz>
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import re
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SNAP_DEFAULT = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
INDEX_DEFAULT = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG/kg_cui_index_xlmrbase_terms.npz'
SPLIT_SEED = 2026


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


_UO_BAD = re.compile(r'(^\[REL=(AQ|QB)\]$|^is_not_|excludes|_excluded|^was_a$|^inverse_was_a$|equivalent_to|replace|^refers_to$|'
                     r'^referred_to_by$|alternative)')
_UO_FAMS = [
    ('uo_qua_trinh_benh_ly', r'pathological_process'),
    ('uo_nguon_goc_te_bao_mo', r'(abnormal_cell|normal_cell_origin|normal_tissue_origin|cell_type_or_tissue|abnormal_cell_of)'),
    ('uo_gen_phan_tu', r'(gene|molecular_abnormality|cytogenetic|chromosome|allele|biomarker|pathway|organism|encodes|'
                       r'biological_process|chemical_classification|biochemical_function|structural_domain|gdc|ctdc|pcdc|seronet|'
                       r'acc-aha|dipg|ooro|pro-ctcae_attribute|authorized_value|data_type)'),
    ('uo_dang_bao_che', r'(dose_form|doseform|form_of$|has_form|tradename|salt_or_ester|modification|quantified_form|strength|'
                        r'unit_of|print_name|state_of_matter|intended_site|administration_method|product|includes|included_in|'
                        r'therapeutic_class|structural_class|disposition|mechanism_of_action|physiologic_effect|pharmacokinetics|'
                        r'metabolites|contraindicated_class|contraindicated_physiologic|free_acid|lab_number|monograph|endogenous|'
                        r'regimen|chemotherapy|target|inhibit)'),
    ('uo_thu_thuat_dung_cu', r'(device|access|approach|instrument|substance|energy|focus|intent|morphology|pathology|specialty|'
                             r'recipient|route|revision|excised|possibly_included|procedure|panel|add_on|locale|patient_type|'
                             r'extent|coating|filling|compositional|sterile)'),
    ('uo_dien_giai_do_luong', r'(interpret|component|measure|property|scale|technique|method|specimen|system|class_of|has_class|'
                              r'analyz|suffix|divisor|answer|imaged|imaging|modality|view_type|challenge|time_aspect|time_modifier|'
                              r'evaluation|loinc|given_pharmaceutical|pharmaceutical_route|inherent|direct_site|associated_function|'
                              r'associated_observation|characteriz|process_acts|acted_on|process_output|precondition)'),
    ('uo_thoi_diem_dien_bien', r'(occurrence|course|onset|severity|laterality|episodicity|temporal|during|occurs_|before|after|'
                               r'inheritance|context|priority|outcome|risk|at_risk|life_circumstance|physiologic_state|finding_informer|'
                               r'subject_of_information|relative_to)'),
    ('uo_rong_hep', r'^\[REL=(RB|RN)\]$'),
    ('uo_phan_loai_tham_chieu', r'(classifies|classified|member|subset|^use$|^see|alias|entry|consider|homonym|translat|permuted|'
                                r'expanded_form|consumer_friendly|clinician_form|multi_level|single_level|icd_|mapping_qualifier|'
                                r'owning_subsection|supported_concept|may_qualify|class_code|concept_in_subset|do_not_code)'),
    ('uo_lien_quan_chung', r'(^\[REL=(RO|RQ|SIB|RL|RU|XR)\]$|clinically_similar|ddx|ssc|related|associated|co-occurs)'),
]
_UO_FAMS = [(n, re.compile(p)) for n, p in _UO_FAMS]


def umls_other_family(e):
    keys = [u['rela'] or f"[REL={u['rel']}]" for u in (e.get('umls') or [])]
    keys = [k for k in keys if not _UO_BAD.search(k)]
    if not keys:
        return None
    for name, pat in _UO_FAMS:
        if any(pat.search(k) for k in keys):
            return name
    return 'uo_khac'

def load_kg(snap, rel_top, min_pair=0.9, exclude_rel=(), umls_other_mode='keep'):
    nodes, vi_terms = [], []
    for line in open(snap / 'nodes.jsonl', encoding='utf-8'):
        n = json.loads(line)
        nodes.append(n['id'])
        vi_terms.append(n.get('vi_terms') or [])
    nid2i = {n: i for i, n in enumerate(nodes)}
    assert len(nid2i) == len(nodes), 'nodes.jsonl has duplicate ids'
    N = len(nodes)
    S, R, O = [], [], []
    lab2i = {}
    n_self = n_flag = n_excl = 0
    for line in open(snap / 'edges.jsonl', encoding='utf-8'):
        e = json.loads(line)
        if e.get('flag'):
            n_flag += 1
            continue
        if e['relation'] in exclude_rel:
            n_excl += 1
            continue
        if e['relation'] == 'umls_other' and umls_other_mode == 'family':
            f = umls_other_family(e)
            if f is None:
                n_excl += 1
                continue
            e['relation'] = f
        s, o = nid2i.get(e['subject_id']), nid2i.get(e['object_id'])
        if s is None or o is None:
            continue
        if s == o:
            n_self += 1
            continue
        r = lab2i.setdefault(e['relation'], len(lab2i))
        S.append(s); R.append(r); O.append(o)
    S, R, O = np.array(S, np.int64), np.array(R, np.int64), np.array(O, np.int64)
    labels = [None] * len(lab2i)
    for k, v in lab2i.items():
        labels[v] = k
    log(f'nodes {N:,} | edges {len(S):,} (dropped {n_self:,} self-loops, {n_flag:,} flagged edges, {n_excl:,} edges of {sorted(exclude_rel)}) | labels {len(labels)}')

    cnt = np.bincount(R, minlength=len(labels))
    big = [r for r in np.argsort(-cnt) if cnt[r] >= 1000]
    fwd = {r: np.unique(S[R == r] * N + O[R == r]) for r in big}
    rev = {r: np.unique(O[R == r] * N + S[R == r]) for r in big}
    canon = {r: (r, False) for r in range(len(labels))}
    merges = []
    for i, a in enumerate(big):
        for b in big[i + 1:]:
            if canon[b][0] != b or canon[a][0] != a:
                continue
            m = min(len(fwd[a]), len(fwd[b]))
            if m / max(len(fwd[a]), len(fwd[b])) < 0.5:
                continue
            inv = np.intersect1d(fwd[a], rev[b], assume_unique=True).size / m
            syn = np.intersect1d(fwd[a], fwd[b], assume_unique=True).size / m
            if inv >= min_pair:
                canon[b] = (a, True)
                merges.append(f'{labels[b]} = INVERSE of {labels[a]} (coverage {inv:.2f})')
            elif syn >= min_pair:
                canon[b] = (a, False)
                merges.append(f'{labels[b]} = SYNONYM {labels[a]} (coverage {syn:.2f})')
    for m in merges:
        log('  merged labels:', m)
    cr = np.array([canon[r][0] for r in range(len(labels))])
    flip = np.array([canon[r][1] for r in range(len(labels))])
    R2 = cr[R]
    f = flip[R]
    S2 = np.where(f, O, S)
    O2 = np.where(f, S, O)
    key = np.stack([S2, R2, O2], 1)
    key = np.unique(key, axis=0)
    log(f'after merging labels and removing duplicates: {len(key):,} triples (reduced by {len(S) - len(key):,})')
    c2 = Counter(key[:, 1].tolist())
    top = [r for r, _ in c2.most_common(rel_top)]
    remap = {r: i for i, r in enumerate(top)}
    other = len(top)
    rel_names = [labels[r] for r in top] + ['__other__']
    key[:, 1] = np.array([remap.get(r, other) for r in key[:, 1]])
    key = np.unique(key, axis=0)
    log(f'relations: top {rel_top} + __other__ -> {len(rel_names)} | triples {len(key):,}')
    return nodes, vi_terms, key, rel_names, merges


def split(trip, N):
    rng = np.random.default_rng(SPLIT_SEED)
    deg = np.bincount(trip[:, 0], minlength=N) + np.bincount(trip[:, 2], minlength=N)
    ok = np.where((deg[trip[:, 0]] >= 3) & (deg[trip[:, 2]] >= 3))[0]
    pick = rng.permutation(ok)
    n = int(0.005 * len(trip))
    va, te = pick[:n], pick[n:2 * n]
    mask = np.ones(len(trip), bool)
    mask[va] = False
    mask[te] = False
    return trip[mask], trip[va], trip[te]


def load_features(index_path, nodes):
    z = np.load(index_path, allow_pickle=True)
    ids, vecs = z['node_ids'], z['node_vecs'].astype(np.float32)
    last = {nid: i for i, nid in enumerate(ids)}
    rows = np.array([last[n] for n in nodes])
    X = vecs[rows]
    return X - X.mean(0, keepdims=True)


def complex_score(h, r, t):
    d = h.size(-1) // 2
    hr, hi = h[..., :d], h[..., d:]
    rr, ri = r[..., :d], r[..., d:]
    tr, ti = t[..., :d], t[..., d:]
    return (hr * rr * tr + hi * rr * ti + hr * ri * ti - hi * ri * tr).sum(-1)


def complex_query(h, r):
    d = h.size(-1) // 2
    hr, hi = h[..., :d], h[..., d:]
    rr, ri = r[..., :d], r[..., d:]
    return torch.cat([hr * rr - hi * ri, hi * rr + hr * ri], -1)


class RGCNEnc(nn.Module):
    def __init__(self, in_dim, dim, num_rels, num_bases=8, n_free=0):
        super().__init__()
        from torch_geometric.nn import RGCNConv
        self.inp = nn.Linear(in_dim, dim)
        self.c1 = RGCNConv(dim, dim, num_relations=num_rels, num_bases=num_bases)
        self.c2 = RGCNConv(dim, dim, num_relations=num_rels, num_bases=num_bases)
        self.skip = nn.Linear(dim, dim)
        self.free = nn.Embedding(n_free, dim) if n_free else None
        if self.free is not None:
            nn.init.normal_(self.free.weight, std=0.01)

    def forward(self, x, ei, et, nid=None):
        x = self.inp(x)
        if self.free is not None:
            x = x + self.free(nid)
        h = F.elu(self.c1(x, ei, et))
        return self.c2(h, ei, et) + self.skip(x)


class CSRSampler:

    def __init__(self, src, dst, rel, N, dev, gen):
        o = np.argsort(src, kind='stable')
        self.dst = torch.as_tensor(dst[o], device=dev)
        self.rel = torch.as_tensor(rel[o], device=dev)
        self.indptr = torch.as_tensor(np.searchsorted(src[o], np.arange(N + 1)), device=dev)
        self.deg = self.indptr[1:] - self.indptr[:-1]
        self.N, self.dev, self.g = N, dev, gen

    def expand(self, u, k):
        u = u[self.deg[u] > 0]
        if u.numel() == 0:
            return u, u, u
        off = (torch.rand(u.numel(), k, device=self.dev, generator=self.g) * self.deg[u].unsqueeze(1)).long()
        eid = (self.indptr[u].unsqueeze(1) + off).reshape(-1)
        return u.repeat_interleave(k), self.dst[eid], self.rel[eid]

    def subgraph(self, seed, k1, k2):
        s1, d1, r1 = self.expand(seed, k1)
        s2, d2, r2 = self.expand(torch.unique(d1), k2)
        s, d, r = torch.cat([s1, s2]), torch.cat([d1, d2]), torch.cat([r1, r2])
        nodes = torch.unique(torch.cat([seed, s, d]))
        remap = torch.full((self.N,), -1, dtype=torch.long, device=self.dev)
        remap[nodes] = torch.arange(nodes.numel(), device=self.dev)
        return nodes, torch.stack([remap[d], remap[s]]), r, remap


def build_filter(all_trip, num_rel):
    fil = defaultdict(list)
    for s, r, o in all_trip.tolist():
        fil[(s, r)].append(o)
        fil[(o, r + num_rel)].append(s)
    return {k: torch.tensor(v) for k, v in fil.items()}


@torch.no_grad()
def evaluate(E, Rel, trip, fil, num_rel, dev, bs=256):
    qs = np.concatenate([np.stack([trip[:, 0], trip[:, 1], trip[:, 2]], 1),
                         np.stack([trip[:, 2], trip[:, 1] + num_rel, trip[:, 0]], 1)])
    ranks = []
    Et = E.t()
    for i in range(0, len(qs), bs):
        qb = qs[i:i + bs]
        b = torch.as_tensor(qb, device=dev)
        sc = complex_query(E[b[:, 0]], Rel[b[:, 1]]) @ Et
        tgt = sc[torch.arange(len(b)), b[:, 2]].clone()
        fl = [fil[(s, r)] for s, r, _ in qb.tolist()]
        rows = torch.repeat_interleave(torch.arange(len(fl)), torch.tensor([len(x) for x in fl]))
        sc[rows.to(dev), torch.cat(fl).to(dev)] = -1e30
        sc[torch.arange(len(b)), b[:, 2]] = tgt
        ranks.append((sc > tgt.unsqueeze(1)).sum(1) + 1)
    rk = torch.cat(ranks).float()
    return {'mrr': (1 / rk).mean().item(), 'h1': (rk <= 1).float().mean().item(),
            'h3': (rk <= 3).float().mean().item(), 'h10': (rk <= 10).float().mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snap', default=SNAP_DEFAULT)
    ap.add_argument('--index', default=INDEX_DEFAULT)
    ap.add_argument('--model', choices=['rgcn', 'rgcn2', 'complex'], required=True)
    ap.add_argument('--dim', type=int, default=256, help='real dimension (twice the complex dimension)')
    ap.add_argument('--rel_top', type=int, default=60)
    ap.add_argument('--umls_other_mode', choices=['keep', 'family'], default='keep',
                    help='family: drop meaningless or inverted umls_other statements and group the rest by meaning family (do not combine with --exclude_rel umls_other)')
    ap.add_argument('--exclude_rel', default='', help='comma-separated relation labels not used for training (e.g. umls_other)')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--eval_every', type=int, default=None)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--batch', type=int, default=None)
    ap.add_argument('--n3', type=float, default=5e-3, help='N3 regularisation coefficient (complex)')
    ap.add_argument('--neg_k', type=int, default=64)
    ap.add_argument('--steps', type=int, default=100, help='steps per epoch (rgcn, rgcn2)')
    ap.add_argument('--sample_nodes', type=int, default=4096)
    ap.add_argument('--fanout1', type=int, default=12)
    ap.add_argument('--fanout2', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ep_def = {'rgcn': (150, 25, 1e-3, 32768), 'rgcn2': (150, 25, 1e-3, 32768), 'complex': (20, 4, 1e-1, 1024)}[a.model]
    a.epochs = a.epochs or ep_def[0]
    a.eval_every = a.eval_every or ep_def[1]
    a.lr = a.lr or ep_def[2]
    a.batch = a.batch or ep_def[3]

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device(f'cuda:{a.gpu}')
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    log('configuration:', vars(a))

    snap = Path(a.snap)
    nodes, vi_terms, trip, rel_names, merges = load_kg(snap, a.rel_top, exclude_rel=tuple(x for x in a.exclude_rel.split(',') if x), umls_other_mode=a.umls_other_mode)
    N, NR = len(nodes), len(rel_names)
    tr, va, te = split(trip, N)
    log(f'split: train {len(tr):,} | valid {len(va):,} | test {len(te):,} (split seed {SPLIT_SEED})')
    fil = build_filter(trip, NR)

    if a.model == 'complex':
        E = nn.Parameter(torch.randn(N, a.dim, device=dev, generator=gen) * 1e-3)
        Rel = nn.Parameter(torch.randn(2 * NR, a.dim, device=dev, generator=gen) * 1e-3)
        opt = torch.optim.Adagrad([E, Rel], lr=a.lr)
        T = torch.as_tensor(np.concatenate([tr, np.stack([tr[:, 2], tr[:, 1] + NR, tr[:, 0]], 1)]), device=dev)

        def embed():
            return E.detach(), Rel.detach()

        def train_epoch():
            perm = torch.randperm(len(T), device=dev, generator=gen)
            tot = 0.0
            for i in range(0, len(T), a.batch):
                b = T[perm[i:i + a.batch]]
                h, r, t = E[b[:, 0]], Rel[b[:, 1]], E[b[:, 2]]
                sc = complex_query(h, r) @ E.t()
                loss = F.cross_entropy(sc, b[:, 2])
                d = a.dim // 2
                n3 = sum(((x[:, :d] ** 2 + x[:, d:] ** 2) ** 1.5).sum() for x in (h, r, t)) / len(b)
                loss = loss + a.n3 * n3
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            return tot / max(1, (len(T) + a.batch - 1) // a.batch)
    else:
        X = torch.as_tensor(load_features(a.index, nodes), device=dev)
        v2 = a.model == 'rgcn2'
        enc = RGCNEnc(X.size(1), a.dim, 2 * NR, n_free=N if v2 else 0).to(dev)
        Rel = nn.Parameter(torch.randn(2 * NR, a.dim, device=dev, generator=gen) * 0.1)
        opt = torch.optim.Adam(list(enc.parameters()) + [Rel], lr=a.lr)
        msrc = np.concatenate([tr[:, 0], tr[:, 2]])
        mdst = np.concatenate([tr[:, 2], tr[:, 0]])
        mrel = np.concatenate([tr[:, 1], tr[:, 1] + NR])
        sam = CSRSampler(msrc, mdst, mrel, N, dev, gen)
        roots = torch.nonzero(sam.deg > 0, as_tuple=True)[0]

        if v2:
            ei_full = torch.stack([torch.as_tensor(mdst, device=dev), torch.as_tensor(msrc, device=dev)])
            et_full = torch.as_tensor(mrel, device=dev)
            o_ = torch.argsort(ei_full[1], stable=True)
            ei_full, et_full = ei_full[:, o_], et_full[o_]
            all_ids = torch.arange(N, device=dev)

            def full_layer(conv, x, ch=32768):
                out = torch.empty(N, a.dim, device=dev)
                bnd = torch.searchsorted(ei_full[1], torch.arange(0, N + ch, ch, device=dev).clamp(max=N)).tolist()
                for k, i in enumerate(range(0, N, ch)):
                    lo, hi = bnd[k], bnd[k + 1]
                    out[i:i + ch] = conv(x, ei_full[:, lo:hi], et_full[lo:hi])[i:i + ch]
                return out

        def embed(chunk=4096):
            enc.eval()
            if v2:
                with torch.no_grad():
                    x0 = enc.inp(X) + enc.free(all_ids)
                    h1 = F.elu(full_layer(enc.c1, x0))
                    out = full_layer(enc.c2, h1) + enc.skip(x0)
                enc.train()
                return out, Rel.detach()
            out = torch.zeros(N, a.dim, device=dev)
            with torch.no_grad():
                for i in range(0, N, chunk):
                    seed = torch.arange(i, min(i + chunk, N), device=dev)
                    nodes_, ei, r, remap = sam.subgraph(seed, a.fanout1, a.fanout2)
                    h = enc(X[nodes_], ei, r)
                    out[seed] = h[remap[seed]]
            enc.train()
            return out, Rel.detach()

        def train_epoch():
            steps = a.steps
            tot = 0.0
            for _ in range(steps):
                seed = roots[torch.randint(0, roots.numel(), (a.sample_nodes,), device=dev, generator=gen)]
                nodes_, ei, r, _ = sam.subgraph(seed, a.fanout1, a.fanout2)
                Es = ei.size(1)
                B = min(a.batch, Es // 2)
                perm = torch.randperm(Es, device=dev, generator=gen)
                sup, msg = perm[:B], perm[B:]
                n_ = nodes_.numel()
                lo, hi = torch.minimum(ei[0], ei[1]), torch.maximum(ei[0], ei[1])
                k = (lo * n_ + hi) * NR + (r % NR)
                msg = msg[~torch.isin(k[msg], k[sup])]
                h = enc(X[nodes_], ei[:, msg], r[msg], nodes_)
                o_, s_, rr = ei[0, sup], ei[1, sup], r[sup]
                pos = complex_score(h[s_], Rel[rr], h[o_])
                neg_o = torch.randint(0, nodes_.numel(), (B * a.neg_k,), device=dev, generator=gen)
                neg = complex_score(h[s_].repeat(a.neg_k, 1), Rel[rr].repeat(a.neg_k, 1), h[neg_o])
                loss = F.softplus(-pos).mean() + F.softplus(neg).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            return tot / steps

    best, best_state, hist = -1.0, None, []
    for ep in range(1, a.epochs + 1):
        loss = train_epoch()
        if ep % a.eval_every == 0 or ep == a.epochs:
            Em, Rm = embed()
            m = evaluate(Em, Rm, va, fil, NR, dev)
            hist.append({'epoch': ep, 'loss': loss, **{f'valid_{k}': v for k, v in m.items()}})
            log(f'epoch {ep}/{a.epochs} loss {loss:.4f} | valid MRR {m["mrr"]:.4f} H@1 {m["h1"]:.4f} H@10 {m["h10"]:.4f}')
            if m['mrr'] > best:
                best = m['mrr']
                best_state = (Em.cpu().clone(), Rm.cpu().clone(), ep)
        elif ep <= 3 or ep % 5 == 0:
            log(f'epoch {ep}/{a.epochs} loss {loss:.4f}')
    Em, Rm, best_ep = best_state
    mt = evaluate(Em.to(dev), Rm.to(dev), te, fil, NR, dev)
    log(f'BEST epoch {best_ep}: valid MRR {best:.4f} | TEST MRR {mt['mrr']:.4f} H@1 {mt['h1']:.4f} H@3 {mt['h3']:.4f} H@10 {mt['h10']:.4f}')

    deg = np.bincount(trip[:, 0], minlength=N) + np.bincount(trip[:, 2], minlength=N)
    t2n = {}
    for i, ts in enumerate(vi_terms):
        if deg[i] == 0:
            continue
        for t in ts:
            k = ' '.join(t.lower().replace('_', ' ').split())
            if k and (k not in t2n or deg[i] > deg[t2n[k]]):
                t2n[k] = i
    terms = sorted(t2n)
    E_np = Em.numpy().astype(np.float32)
    np.savez_compressed(a.out, terms=np.array(terms), matrix=E_np[[t2n[t] for t in terms]],
                        node_emb=E_np, node_ids=np.array(nodes), rel_names=np.array(rel_names + [n + '_inv' for n in rel_names]),
                        rel_emb=Rm.numpy().astype(np.float32))
    meta = {'config': vars(a), 'best_epoch': best_ep, 'valid_mrr': best, 'test': mt, 'history': hist,
            'label_merges': merges, 'n_triples': int(len(trip)), 'split': [int(len(tr)), int(len(va)), int(len(te))],
            'n_terms': len(terms)}
    Path(a.out).with_suffix('.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    log(f'written {a.out} ({len(terms):,} terms, node_emb {E_np.shape}) + .json')


if __name__ == '__main__':
    main()
