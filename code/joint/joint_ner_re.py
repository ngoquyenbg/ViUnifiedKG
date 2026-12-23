#!/usr/bin/env python3
"""Span-based joint NER--RE model (in the style of SpERT/PURE) with a shared PhoBERT encoder.

  NER : every span of at most --max_span words -> [first word; last word; mean; length] (+ KG) -> entity type,
        greedy non-overlapping decoding by score.
  RE  : every type-compatible entity pair -> [span a; span b; middle context; type pair] (+ KG) -> relation label,
        with label masking by type pair. Trained on gold entities, inference on predicted entities.
  KG  : a span that exactly matches a Vietnamese term of the base graph receives the node embedding (identity
        channel). The RE head also receives a multi-hot vector of the direct relation families between the two
        nodes in both directions (relational channel). --kg_parts selects one or both channels.

Data schemas (--schema): n2c2 (2010), n2c2_2018_full, bc5cdr, ade (cross-validation with --fold/--nfold), ncbi
(NER only), ddi (undirected relations). Evaluation reports strict NER F1, strict end-to-end RE F1 and RE F1 with
gold entities. The checkpoint is selected by end-to-end RE F1 on the development set (NER F1 for NER-only
datasets), and the test set is also scored at the last epoch. With --dump_dev, the development predictions of the last
epoch are also written with pair probabilities, for the hybrid model. Fully deterministic for a given seed.

  python joint_ner_re.py --schema n2c2_2018_full --seed 42 --gpu 0 --tag <name> [--kg] [--kg_parts emb|fam]
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

N2 = Path(f'{PROJECT_ROOT}/experiments/n2c2')
DATA = {'train': N2 / 'n2c2_2010_train_vi_fixed_nogloss_wseg_split.jsonl',
        'dev': N2 / 'n2c2_2010_dev_vi_fixed_nogloss_wseg.jsonl',
        'test': N2 / 'n2c2_2010_test_vi_fixed_nogloss_wseg.jsonl'}
SNAP = Path(f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG')
# Terms of the graph before terms from the NER data were added. KG linking uses only these terms, so that gold
# entity strings of the training set do not leak into the features.
PRE_NER_NODES = Path(f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG_before_ner_terms/nodes.jsonl')
KG_EMB = SNAP / 'emb' / 'combo_rgcn2_d256+complex_d512_s42.npz'
OUT = Path(PROJECT_ROOT, 'experiments/n2c2/joint') / 'runs'
ENT = ['none', 'Problem', 'Treatment', 'Test']
REL = ['no_relation', 'TrIP', 'TrWP', 'TrCP', 'TrAP', 'TrNAP', 'TeRP', 'TeCP', 'PIP']
TP_ALLOWED = {('Treatment', 'Problem'): ['TrIP', 'TrWP', 'TrCP', 'TrAP', 'TrNAP'],
              ('Test', 'Problem'): ['TeRP', 'TeCP'], ('Problem', 'Problem'): ['PIP']}
TP_LIST = list(TP_ALLOWED)
V3 = N2.parent
SCHEMAS = {
    'n2c2': None,
    'ade': dict(ENT=['none', 'Drug', 'AE'], REL=['no_relation', 'ADE'], TP={('Drug', 'AE'): ['ADE']},
                file=V3 / 'ade/ade_vi_wseg.jsonl'),
    'n2c2_2018': dict(ENT=['none', 'Drug', 'Reason', 'ADE'], REL=['no_relation', 'Reason-Drug', 'ADE-Drug'],
                      TP={('Reason', 'Drug'): ['Reason-Drug'], ('ADE', 'Drug'): ['ADE-Drug']},
                      train=V3 / 'n2c2_2018/n2c2_2018_train_vi_wseg.jsonl', test=V3 / 'n2c2_2018/n2c2_2018_test_vi_wseg.jsonl'),
    'n2c2_2018_full': dict(ENT=['none', 'Drug', 'Reason', 'ADE'], REL=['no_relation', 'Reason-Drug', 'ADE-Drug'],
                           TP={('Reason', 'Drug'): ['Reason-Drug'], ('ADE', 'Drug'): ['ADE-Drug']},
                           train=V3 / 'n2c2_2018/n2c2_2018_full_train_vi_wseg.jsonl',
                           test=V3 / 'n2c2_2018/n2c2_2018_full_test_vi_wseg.jsonl'),
    'bc5cdr': dict(ENT=['none', 'Chemical', 'Disease'], REL=['no_relation', 'CID'], TP={('Chemical', 'Disease'): ['CID']},
                   train=V3 / 'bc5cdr/bc5cdr_train_win.jsonl', dev=V3 / 'bc5cdr/bc5cdr_dev_win.jsonl',
                   test=V3 / 'bc5cdr/bc5cdr_test_win.jsonl'),
    'ddi': dict(ENT=['none', 'drug', 'brand', 'group', 'drug_n'], REL=['no_relation', 'advise', 'effect', 'mechanism', 'int'],
                TP={(x, y): ['advise', 'effect', 'mechanism', 'int'] for x in ('drug', 'brand', 'group', 'drug_n')
                    for y in ('drug', 'brand', 'group', 'drug_n')},
                train=V3 / 'ddi/ddi_train_vi_wseg.jsonl', test=V3 / 'ddi/ddi_test_vi_wseg.jsonl', undirected=True),
    'ncbi': dict(ENT=['none', 'Disease'], REL=['no_relation'], TP={('Disease', '_không_có_'): []},
                 train=V3 / 'ncbi_disease/ncbi_train_vi_wseg.jsonl', dev=V3 / 'ncbi_disease/ncbi_dev_vi_wseg.jsonl',
                 test=V3 / 'ncbi_disease/ncbi_test_vi_wseg.jsonl', merge_dev=False),
}


def set_schema(name, fold, nfold, seed=1234):
    global ENT, REL, TP_ALLOWED, TP_LIST, UNDIRECTED
    if name == 'n2c2':
        return {k: [json.loads(l) for l in open(p, encoding='utf-8')] for k, p in DATA.items()}
    sc = SCHEMAS[name]
    ENT, REL, TP_ALLOWED = sc['ENT'], sc['REL'], sc['TP']; TP_LIST = list(TP_ALLOWED)
    UNDIRECTED = sc.get('undirected', False)
    rng = random.Random(seed)
    if name == 'ade':
        R = [json.loads(l) for l in open(sc['file'], encoding='utf-8')]
        idx = list(range(len(R))); rng.shuffle(idx)
        part = {i: k % nfold for k, i in enumerate(idx)}
        dv = (fold + 1) % nfold
        return {'train': [R[i] for i in range(len(R)) if part[i] not in (fold, dv)],
                'dev': [R[i] for i in range(len(R)) if part[i] == dv], 'test': [R[i] for i in range(len(R)) if part[i] == fold]}
    tr = [json.loads(l) for l in open(sc['train'], encoding='utf-8')]
    if 'dev' in sc and not sc.get('merge_dev', True):
        return {k: [json.loads(l) for l in open(sc[k], encoding='utf-8')] for k in ('train', 'dev', 'test')}
    if 'dev' in sc:
        dv = [json.loads(l) for l in open(sc['dev'], encoding='utf-8')]
        docs = sorted({r['doc'] for r in dv}); rng.shuffle(docs); dev_docs = set(docs[:len(docs) // 5])
        return {'train': tr + [r for r in dv if r['doc'] not in dev_docs], 'dev': [r for r in dv if r['doc'] in dev_docs],
                'test': [json.loads(l) for l in open(sc['test'], encoding='utf-8')]}
    docs = sorted({r['doc'] for r in tr}); rng.shuffle(docs); dev_docs = set(docs[:max(1, len(docs) // 10)])
    return {'train': [r for r in tr if r['doc'] not in dev_docs], 'dev': [r for r in tr if r['doc'] in dev_docs],
            'test': [json.loads(l) for l in open(sc['test'], encoding='utf-8')]}
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 're'))
from train_vi_bert_path_gnn_attnpool import REL_FAMILY

FAMS = sorted(set(REL_FAMILY.values())) + ['phân cấp', 'khác', 'tác dụng phụ']
# PIP is directed in the original data. 'annotated' considers both directions of each Problem-Problem pair (the
# reversed direction is labelled no_relation), as in the single-task RE model.
PIP_ORDER = 'annotated'
# Schemas with undirected relations (ddi): each pair is considered once, with the earlier entity as subject.
UNDIRECTED = False
TAXO = {'is_a', 'PAR', 'part_of', 'related_to'}


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def norm(s):
    return ' '.join(s.lower().replace('_', ' ').split())


def load(path_or_rows):
    recs = []
    rows = path_or_rows if isinstance(path_or_rows, list) else [json.loads(l) for l in open(path_or_rows, encoding='utf-8')]
    for r in rows:
        words = r['vi_sentence_str'].split()
        ents = {e['id']: (e['vi_start_token_idx'], e['vi_end_token_idx'], e['label']) for e in r['entities']}
        rels = {}
        for x in r.get('relations', []):
            a, b = ents.get(x['subject_id']), ents.get(x['object_id'])
            if a is None or b is None or (a[2], b[2]) not in TP_ALLOWED:
                continue
            if PIP_ORDER == 'position' and a[2] == b[2] == 'Problem' and (b[0], b[1]) < (a[0], a[1]):
                a, b = b, a
            if UNDIRECTED and (b[0], b[1]) < (a[0], a[1]):
                a, b = b, a
            rels[(a, b)] = x['label']
        en = {v: norm(e.get('en_term') or '') for e in r['entities'] for v in [ents[e['id']]] if e.get('en_term')}
        recs.append({'words': words, 'ents': sorted(set(ents.values())), 'rels': rels, 'en': en})
    return recs


class KG:

    def __init__(self, recs_all, max_span, link_en=False):
        pre = set()
        for l in open(PRE_NER_NODES, encoding='utf-8'):
            for t in json.loads(l).get('vi_terms') or []:
                pre.add(norm(t))
        z = np.load(KG_EMB, allow_pickle=True)
        ids = z['node_ids'].tolist()
        self.emb = torch.tensor(np.concatenate([np.zeros((1, z['node_emb'].shape[1]), np.float32), z['node_emb']]))
        id2row = {n: i + 1 for i, n in enumerate(ids)}
        deg = Counter()
        node_terms = {}
        for l in open(SNAP / 'nodes.jsonl', encoding='utf-8'):
            n = json.loads(l)
            node_terms[n['id']] = [norm(t) for t in n.get('vi_terms') or []]
        for l in open(SNAP / 'edges.jsonl', encoding='utf-8'):
            e = json.loads(l)
            if not e.get('flag'):
                deg[e['subject_id']] += 1; deg[e['object_id']] += 1
        self.t2n = {}
        for nid, ts in node_terms.items():
            for t in ts:
                if t in pre and (t not in self.t2n or deg[nid] > deg[self.t2n[t]]):
                    self.t2n[t] = nid
        self.row = {nid: id2row[nid] for nid in set(self.t2n.values()) if nid in id2row}
        used = set()
        for r in recs_all:
            r['kg'] = self.link(r['words'], max_span)
            used |= set(r['kg'].values())
        if link_en:
            en2n = {}
            for l in open(SNAP / 'nodes.jsonl', encoding='utf-8'):
                n = json.loads(l)
                for t in (n.get('en_terms') or []) + [n.get('umls_pref_name') or '']:
                    k = norm(t)
                    if k and (k not in en2n or deg[n['id']] > deg[en2n[k]]):
                        en2n[k] = n['id']
            n_en = n_vi = n_all = 0
            for r in recs_all:
                kr = {}
                for (s_, e_, lab) in r['ents']:
                    nid = en2n.get(r['en'].get((s_, e_, lab), ''))
                    if nid is None:
                        nid = r['kg'].get((s_, e_))
                    else:
                        n_en += 1
                    if nid is not None:
                        kr[(s_, e_)] = nid
                    n_vi += (s_, e_) in r['kg']; n_all += 1
                r['kg_rel'] = kr
                used |= set(kr.values())
            log(f'  kg_link_en: gold entities linked through English {n_en / max(1, n_all) * 100:.1f}% (through Vietnamese {n_vi / max(1, n_all) * 100:.1f}%)')
        self.fam = defaultdict(int)
        fi = {f: i for i, f in enumerate(FAMS)}
        for l in open(SNAP / 'edges.jsonl', encoding='utf-8'):
            e = json.loads(l)
            a, b = e['subject_id'], e['object_id']
            if e.get('flag') or a not in used or b not in used:
                continue
            r = e['relation']
            f = 'tác dụng phụ' if r == 'has_adverse_effect' else (REL_FAMILY.get(r) or ('phân cấp' if r in TAXO else 'khác'))
            self.fam[(a, b)] |= 1 << fi[f]
        log(f'  KG: {len(self.t2n):,} names (base graph before NER terms), {len(used):,} nodes seen in the data, {len(self.fam):,} pairs with an edge')

    def link(self, words, max_span):
        out = {}
        for s in range(len(words)):
            for e in range(s, min(len(words), s + max_span)):
                nid = self.t2n.get(norm(' '.join(words[s:e + 1])))
                if nid is not None and nid in self.row:
                    out[(s, e)] = nid
        return out

    def fam_vec(self, na, nb):
        v = np.zeros(2 * len(FAMS), np.float32)
        if na and nb:
            m1, m2 = self.fam.get((na, nb), 0), self.fam.get((nb, na), 0)
            for i in range(len(FAMS)):
                v[i] = (m1 >> i) & 1
                v[len(FAMS) + i] = (m2 >> i) & 1
        return v


def encode(recs, tok, max_len):
    for r in recs:
        ids, ws = [tok.cls_token_id], []
        for w in r['words']:
            p = tok.convert_tokens_to_ids(tok.tokenize(w)) or [tok.unk_token_id]
            if len(ids) + len(p) >= max_len - 1:
                break
            ws.append(len(ids)); ids += p
        r['ids'] = ids + [tok.sep_token_id]
        r['wstart'] = ws
        r['nw'] = len(ws)


def candidate_pairs(ents):
    out = []
    for a in ents:
        for b in ents:
            if a == b:
                continue
            tp = (a[2], b[2])
            if tp not in TP_ALLOWED:
                continue
            if PIP_ORDER == 'position' and tp == ('Problem', 'Problem') and (b[0], b[1]) < (a[0], a[1]):
                continue
            if UNDIRECTED and (b[0], b[1]) < (a[0], a[1]):
                continue
            out.append((a, b))
    return out


class Joint(nn.Module):
    def __init__(self, bert, max_span, kg_dim=0, n_fam=0, dropout=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(bert)
        H = self.enc.config.hidden_size
        self.width = nn.Embedding(max_span, 32)
        self.kg_dim = kg_dim
        k = 64 if kg_dim else 0
        self.kg_proj = nn.Sequential(nn.Linear(kg_dim + 1, k), nn.LayerNorm(k)) if kg_dim else None
        sd = 3 * H + 32 + k
        self.ner = nn.Sequential(nn.Dropout(dropout), nn.Linear(sd, H), nn.GELU(), nn.Dropout(dropout), nn.Linear(H, len(ENT)))
        self.tp_emb = nn.Embedding(len(TP_LIST), 32)
        self.fam_proj = nn.Linear(n_fam, 32) if n_fam else None
        rd = 2 * sd + H + 32 + (32 if n_fam else 0)
        self.re = nn.Sequential(nn.Dropout(dropout), nn.Linear(rd, H), nn.GELU(), nn.Dropout(dropout), nn.Linear(H, len(REL)))
        mask = torch.full((len(TP_LIST), len(REL)), float('-inf'))
        for i, tp in enumerate(TP_LIST):
            mask[i, 0] = 0
            for lab in TP_ALLOWED[tp]:
                mask[i, REL.index(lab)] = 0
        self.register_buffer('rel_mask', mask)

    def words(self, ids, att, wstart):
        h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        return torch.gather(h, 1, wstart[..., None].expand(-1, -1, h.size(-1)))

    def span_repr(self, wv, sp, kgv):
        B, W, H = wv.shape
        cs = torch.cat([torch.zeros(B, 1, H, device=wv.device, dtype=wv.dtype), wv.cumsum(1)], 1)
        s, e = sp[..., 0], sp[..., 1]
        g = lambda idx: torch.gather(wv, 1, idx[..., None].expand(-1, -1, H))
        mean = (torch.gather(cs, 1, (e + 1)[..., None].expand(-1, -1, H)) -
                torch.gather(cs, 1, s[..., None].expand(-1, -1, H))) / (e - s + 1)[..., None].to(wv.dtype)
        parts = [g(s), g(e), mean, self.width((e - s).clamp(max=self.width.num_embeddings - 1))]
        if self.kg_proj is not None:
            parts.append(self.kg_proj(kgv))
        return torch.cat(parts, -1), cs

    def pair_repr(self, sr, cs, sp, pa, pb, tp, fam):
        B, P = pa.shape
        g = lambda t, i: torch.gather(t, 1, i[..., None].expand(-1, -1, t.size(-1)))
        A, Bv = g(sr, pa), g(sr, pb)
        spa, spb = g(sp, pa), g(sp, pb)
        lo = torch.minimum(spa[..., 1], spb[..., 1]) + 1
        hi = torch.maximum(spa[..., 0], spb[..., 0])
        H = cs.size(-1)
        n = (hi - lo).clamp(min=0)
        ctx = (torch.gather(cs, 1, hi.clamp(min=0)[..., None].expand(-1, -1, H)) -
               torch.gather(cs, 1, lo.clamp(max=cs.size(1) - 1)[..., None].expand(-1, -1, H)))
        ctx = torch.where((n > 0)[..., None], ctx / n.clamp(min=1)[..., None].to(ctx.dtype), torch.zeros_like(ctx))
        parts = [A, Bv, ctx, self.tp_emb(tp)]
        if self.fam_proj is not None:
            parts.append(torch.relu(self.fam_proj(fam)))
        return self.re(torch.cat(parts, -1)) + self.rel_mask[tp]


def all_spans(nw, max_span):
    return [(s, e) for s in range(nw) for e in range(s, min(nw, s + max_span))]


def make_batch(recs, args, kg, ents_of, dev):
    B = len(recs)
    L = max(len(r['ids']) for r in recs)
    W = max(max(r['nw'], 1) for r in recs)
    ids = torch.full((B, L), args.pad_id, dtype=torch.long); att = torch.zeros(B, L, dtype=torch.long)
    wst = torch.zeros(B, W, dtype=torch.long)
    spans = [all_spans(r['nw'], args.max_span) for r in recs]
    S = max(max(len(s), 1) for s in spans)
    sp = torch.zeros(B, S, 2, dtype=torch.long); smask = torch.zeros(B, S, dtype=torch.bool)
    slab = torch.zeros(B, S, dtype=torch.long)
    kgv = torch.zeros(B, S, (kg.emb.size(1) + 1) if kg else 1)
    pairs_meta = []
    for i, r in enumerate(recs):
        ids[i, :len(r['ids'])] = torch.tensor(r['ids']); att[i, :len(r['ids'])] = 1
        wst[i, :r['nw']] = torch.tensor(r['wstart']) if r['nw'] else 0
        gold = {(s, e): ENT.index(t) for s, e, t in r['ents']}
        for j, (s, e) in enumerate(spans[i]):
            sp[i, j, 0], sp[i, j, 1] = s, e; smask[i, j] = True; slab[i, j] = gold.get((s, e), 0)
            if kg and (s, e) in r['kg']:
                kgv[i, j, :-1] = kg.emb[kg.row[r['kg'][(s, e)]]]; kgv[i, j, -1] = 1
        pairs_meta.append(candidate_pairs([x for x in ents_of(r) if x[1] < r['nw'] and x[1] - x[0] < args.max_span]))
    P = max(max(len(p), 1) for p in pairs_meta)
    pa = torch.zeros(B, P, dtype=torch.long); pb = torch.zeros(B, P, dtype=torch.long)
    tp = torch.zeros(B, P, dtype=torch.long); pmask = torch.zeros(B, P, dtype=torch.bool)
    plab = torch.zeros(B, P, dtype=torch.long)
    fam = torch.zeros(B, P, 2 * len(FAMS) if kg else 1)
    for i, (r, prs) in enumerate(zip(recs, pairs_meta)):
        idx = {se: j for j, se in enumerate(spans[i])}
        for k, (a, b) in enumerate(prs):
            pa[i, k], pb[i, k] = idx[(a[0], a[1])], idx[(b[0], b[1])]
            tp[i, k] = TP_LIST.index((a[2], b[2])); pmask[i, k] = True
            plab[i, k] = REL.index(r['rels'].get((a, b), 'no_relation'))
            if kg:
                kr = r.get('kg_rel', r['kg'])
                fam[i, k] = torch.tensor(kg.fam_vec(kr.get((a[0], a[1])), kr.get((b[0], b[1]))))
    t = lambda x: x.to(dev)
    return dict(ids=t(ids), att=t(att), wst=t(wst), sp=t(sp), smask=t(smask), slab=t(slab), kgv=t(kgv),
                pa=t(pa), pb=t(pb), tp=t(tp), pmask=t(pmask), plab=t(plab), fam=t(fam), spans=spans, pairs=pairs_meta)


def decode_entities(logits, spans, nw):
    prob = logits.softmax(-1)
    best = prob[:, 1:].max(-1)
    cand = [(best.values[j].item(), spans[j], ENT[best.indices[j].item() + 1])
            for j in range(len(spans)) if logits[j].argmax().item() != 0]
    cand.sort(key=lambda x: -x[0])
    used, out = [False] * nw, []
    for _, (s, e), t in cand:
        if not any(used[s:e + 1]):
            out.append((s, e, t))
            for x in range(s, e + 1):
                used[x] = True
    return sorted(out)


@torch.no_grad()
def evaluate(model, recs, args, kg, dev, dump=None):
    model.eval()
    ner_tp = ner_p = ner_g = 0
    e2e_tp = e2e_p = 0
    or_tp = or_p = 0
    n_gold_rel = sum(len(r['rels']) for r in recs)
    rows = []
    for i in range(0, len(recs), args.eval_batch):
        chunk = recs[i:i + args.eval_batch]
        b = make_batch(chunk, args, kg, lambda r: r['ents'], dev)
        wv = model.words(b['ids'], b['att'], b['wst'])
        sr, cs = model.span_repr(wv, b['sp'], b['kgv'] if kg else None)
        nl = model.ner(sr)
        rl = model.pair_repr(sr, cs, b['sp'], b['pa'], b['pb'], b['tp'], b['fam'] if kg else None)
        preds = []
        orel = []
        oprob = []
        for k, r in enumerate(chunk):
            S = len(b['spans'][k])
            pe = decode_entities(nl[k, :S], b['spans'][k], r['nw'])
            preds.append(pe)
            ner_tp += len(set(pe) & set(r['ents'])); ner_p += len(pe); ner_g += len(r['ents'])
            ok_rel = []
            op = []
            for j, (a, bb) in enumerate(b['pairs'][k]):
                y = REL[rl[k, j].argmax().item()]
                op.append([list(a), list(bb), y, round(rl[k, j].softmax(-1).max().item(), 4)])
                if y != 'no_relation':
                    or_p += 1; or_tp += r['rels'].get((a, bb)) == y
                    ok_rel.append([list(a), list(bb), y])
            orel.append(ok_rel)
            oprob.append(op)
        pr_meta = [candidate_pairs(p) for p in preds]
        P = max(max(len(p), 1) for p in pr_meta)
        Bn = len(chunk)
        pa = torch.zeros(Bn, P, dtype=torch.long, device=dev); pb = torch.zeros_like(pa); tp = torch.zeros_like(pa)
        fam = torch.zeros(Bn, P, 2 * len(FAMS) if kg else 1, device=dev)
        for k, (r, prs) in enumerate(zip(chunk, pr_meta)):
            idx = {se: j for j, se in enumerate(b['spans'][k])}
            for q, (a, bb) in enumerate(prs):
                pa[k, q], pb[k, q] = idx[(a[0], a[1])], idx[(bb[0], bb[1])]
                tp[k, q] = TP_LIST.index((a[2], bb[2]))
                if kg:
                    fam[k, q] = torch.tensor(kg.fam_vec(r['kg'].get((a[0], a[1])), r['kg'].get((bb[0], bb[1]))), device=dev)
        rl2 = model.pair_repr(sr, cs, b['sp'], pa, pb, tp, fam if kg else None)
        for k, (r, prs) in enumerate(zip(chunk, pr_meta)):
            prel = []
            for q, (a, bb) in enumerate(prs):
                y = REL[rl2[k, q].argmax().item()]
                if y != 'no_relation':
                    e2e_p += 1; e2e_tp += r['rels'].get((a, bb)) == y
                    prel.append([list(a), list(bb), y])
            if dump is not None:
                rows.append({'words': r['words'], 'pred_ents': [list(x) for x in preds[k]], 'gold_ents': [list(x) for x in r['ents']],
                             'pred_rels': prel, 'oracle_rels': orel[k], 'oracle_probs': oprob[k],
                             'gold_rels': [[list(a), list(bb), y] for (a, bb), y in r['rels'].items()]})
    f = lambda tp_, p_, g_: (2 * tp_ / max(1, p_ + g_)) * 100
    m = {'ner_f1': f(ner_tp, ner_p, ner_g), 'ner_p': ner_tp / max(1, ner_p) * 100, 'ner_r': ner_tp / max(1, ner_g) * 100,
         'e2e_f1': f(e2e_tp, e2e_p, n_gold_rel), 'e2e_p': e2e_tp / max(1, e2e_p) * 100, 'e2e_r': e2e_tp / max(1, n_gold_rel) * 100,
         'oracle_re_f1': f(or_tp, or_p, n_gold_rel)}
    if dump is not None:
        with open(dump, 'w', encoding='utf-8') as fo:
            for x in rows:
                fo.write(json.dumps(x, ensure_ascii=False) + '\n')
    model.train()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--kg', action='store_true')
    ap.add_argument('--bert', default='vinai/phobert-base')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--eval_batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--head_lr', type=float, default=1e-3)
    ap.add_argument('--max_span', type=int, default=12)
    ap.add_argument('--max_len', type=int, default=256)
    ap.add_argument('--none_weight', type=float, default=0.2, help='weight of the none class in the NER head')
    ap.add_argument('--re_weight', type=float, default=1.0)
    ap.add_argument('--limit', type=int, default=0, help='use only the first N units of each split')
    ap.add_argument('--schema', choices=list(SCHEMAS), default='n2c2')
    ap.add_argument('--kg_parts', choices=['both', 'emb', 'fam'], default='both',
                    help='KG channels: both = node embeddings in the span representation and relation family vector in the pair representation; emb = node embeddings only (identity knowledge); fam = relation family vector only (relational knowledge)')
    ap.add_argument('--kg_emb', default=None, help='node embedding file (default: combined embeddings of the main graph)')
    ap.add_argument('--kg_snap', default=None, help='graph directory used for the relation family vector (default: the main graph)')
    ap.add_argument('--kg_link_en', action='store_true',
                    help='with --kg: link gold entities through the original English terms when computing the relation family vector')
    ap.add_argument('--dump_dev', action='store_true', help='write development predictions at the last epoch (with pair probabilities) for the hybrid model')
    ap.add_argument('--fold', type=int, default=0, help='with --schema ade: index of the test fold (0..nfold-1)')
    ap.add_argument('--nfold', type=int, default=10)
    ap.add_argument('--pip_order', choices=['annotated', 'position'], default='annotated',
                    help='annotated: PIP in the annotated direction, both directions are candidates; position: order PIP pairs by position and ignore direction')
    a = ap.parse_args()
    global PIP_ORDER
    PIP_ORDER = a.pip_order
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device(f'cuda:{a.gpu}')
    OUT.mkdir(exist_ok=True)
    log('[cmd]', ' '.join(sys.argv)); log('configuration:', vars(a))
    global SNAP, KG_EMB
    if a.kg_snap:
        SNAP = Path(a.kg_snap)
    if a.kg_emb:
        KG_EMB = Path(a.kg_emb)
    raw = set_schema(a.schema, a.fold, a.nfold)
    recs = {k: load(v) for k, v in raw.items()}
    if a.limit:
        recs = {k: v[:a.limit] for k, v in recs.items()}
    for k, v in recs.items():
        log(f'  {k}: {len(v):,} sentences, {sum((len(r['ents']) for r in v)):,} entities, {sum((len(r['rels']) for r in v)):,} relations')
    tok = AutoTokenizer.from_pretrained(a.bert)
    a.pad_id = tok.pad_token_id
    for v in recs.values():
        encode(v, tok, a.max_len)
    kg = KG([r for v in recs.values() for r in v], a.max_span, a.kg_link_en) if a.kg else None
    if kg:
        for k, v in recs.items():
            g = [x for r in v for x in r['ents']]
            hit = sum((x[0], x[1]) in r['kg'] for r in v for x in r['ents'])
            log(f'  KG {k}: {hit / max(1, len(g)) * 100:.1f}% of gold entities exactly match a name of the base graph')
    model = Joint(a.bert, a.max_span, kg.emb.size(1) if kg and a.kg_parts in ('both', 'emb') else 0,
                  2 * len(FAMS) if kg and a.kg_parts in ('both', 'fam') else 0).to(dev)
    enc_p = list(model.enc.parameters())
    head_p = [p for n, p in model.named_parameters() if not n.startswith('enc.')]
    opt = torch.optim.AdamW([{'params': enc_p, 'lr': a.lr}, {'params': head_p, 'lr': a.head_lr}], weight_decay=0.01)
    assert {id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in model.parameters()}
    cnt = Counter()
    for r in recs['train']:
        for pr in candidate_pairs(r['ents']):
            cnt[r['rels'].get(pr, 'no_relation')] += 1
    tot = sum(cnt.values())
    rel_w = torch.tensor([tot / (len(REL) * max(1, cnt[x])) for x in REL], device=dev)
    ent_w = torch.tensor([a.none_weight] + [1] * (len(ENT) - 1), device=dev)
    log('  RE class weights:', {x: round(w, 2) for x, w in zip(REL, rel_w.tolist())})
    steps = (len(recs['train']) + a.batch - 1) // a.batch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, 0.1 * steps)) * max(0.0, (steps - s) / max(1, 0.9 * steps)))
    rng = random.Random(a.seed)
    best, best_ep = -1, 0
    ck = OUT / f'{a.tag}_best.pt'
    for ep in range(1, a.epochs + 1):
        order = list(range(len(recs['train']))); rng.shuffle(order)
        tl = 0.0
        for i in range(0, len(order), a.batch):
            chunk = [recs['train'][j] for j in order[i:i + a.batch]]
            b = make_batch(chunk, a, kg, lambda r: r['ents'], dev)
            wv = model.words(b['ids'], b['att'], b['wst'])
            sr, cs = model.span_repr(wv, b['sp'], b['kgv'] if kg else None)
            nl = model.ner(sr)
            l_ner = F.cross_entropy(nl[b['smask']], b['slab'][b['smask']], weight=ent_w)
            loss = l_ner
            if b['pmask'].any():
                rl = model.pair_repr(sr, cs, b['sp'], b['pa'], b['pb'], b['tp'], b['fam'] if kg else None)
                loss = loss + a.re_weight * F.cross_entropy(rl[b['pmask']], b['plab'][b['pmask']], weight=rel_w)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item()
        m = evaluate(model, recs['dev'], a, kg, dev)
        log(f'epoch {ep}/{a.epochs} loss {tl:.1f} | DEV NER F1 {m['ner_f1']:.2f} | end-to-end RE F1 {m['e2e_f1']:.2f} (P {m['e2e_p']:.1f} R {m['e2e_r']:.1f}) | RE span gold F1 {m['oracle_re_f1']:.2f}')
        # NER-only datasets (ncbi): select the checkpoint by NER F1.
        sel = m['e2e_f1'] if len(REL) > 1 else m['ner_f1']
        if sel > best:
            best, best_ep = sel, ep
            torch.save(model.state_dict(), ck)
    # Score the test set at the last epoch (the same epoch for all configurations) before reloading the best
    # checkpoint. Evaluation does not use the random number generator, so checkpoint results are unaffected.
    mt_last = evaluate(model, recs['test'], a, kg, dev, dump=OUT / f'{a.tag}_test_preds_last.jsonl')
    if a.dump_dev:
        evaluate(model, recs['dev'], a, kg, dev, dump=OUT / f'{a.tag}_dev_preds_last.jsonl')
    log(f'[{a.tag}] TEST (last epoch {a.epochs}): NER F1 {mt_last['ner_f1']:.2f} | END-TO-END RE F1 {mt_last['e2e_f1']:.2f} | RE span gold F1 {mt_last['oracle_re_f1']:.2f}')
    model.load_state_dict(torch.load(ck, map_location=dev))
    mt = evaluate(model, recs['test'], a, kg, dev, dump=OUT / f'{a.tag}_test_preds.jsonl')
    log(f'[{a.tag}] TEST (epoch {best_ep}): NER F1 {mt['ner_f1']:.2f} (P {mt['ner_p']:.1f} R {mt['ner_r']:.1f}) | END-TO-END RE F1 {mt['e2e_f1']:.2f} (P {mt['e2e_p']:.1f} R {mt['e2e_r']:.1f}) | RE span gold F1 {mt['oracle_re_f1']:.2f}')
    json.dump({'tag': a.tag, 'args': vars(a), 'cmd': ' '.join(sys.argv), 'best_epoch': best_ep, 'dev_e2e_f1': best, 'test': mt, 'test_last': mt_last},
              open(OUT / f'{a.tag}_results.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
