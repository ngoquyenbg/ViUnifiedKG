"""Supervised relation extraction on Vietnamese n2c2 2010 with gold entities.

Pair representation = [left context; entity 1; middle context; entity 2; right context] (mean or attention
pooling), with optional KG mechanisms:
  - graph paths between the two nodes (Path-GNN) and direct relation types;
  - hard or soft matched node embeddings of each entity;
  - a knowledge sentence (semantic types, relations) as second segment;
  - deep injection of KG embeddings into the encoder.
Labels are constrained by the pair of entity types. The checkpoint is selected by development F1.

  python train_vi_bert_path_gnn_attnpool.py --tag <name> --seed 42 [KG options]
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse
import json
import logging
import os
import random
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from collections import Counter, defaultdict, deque
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, precision_score, recall_score

sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = Path(PROJECT_ROOT, 'experiments/n2c2')
CKPT_DIR = Path(PROJECT_ROOT, 'experiments/n2c2/re') / "checkpoints_vi"
KG_EXPANDED_DIR = Path(f'{PROJECT_ROOT}/UnifiedKG/kg_expanded')
N2C2_UMLS_ENRICHED_PATH = BASE_DIR / 'n2c2_umls_enriched.jsonl'
KG_NODES = KG_EXPANDED_DIR / 'nodes.jsonl'
KG_EDGES = KG_EXPANDED_DIR / 'edges.jsonl'
KG_RGAT_NPZ = KG_EXPANDED_DIR / 'kg_rgat_d128_expanded_v2.npz'

REL_TYPES = ['no_relation', 'TeRP', 'TrAP', 'PIP', 'TrCP', 'TeCP', 'TrIP', 'TrNAP', 'TrWP']
REL2IDX   = {r: i for i, r in enumerate(REL_TYPES)}
IDX2REL   = {i: r for i, r in enumerate(REL_TYPES)}
NUM_RELS  = len(REL_TYPES)
ENT_TYPES = ['Problem', 'Test', 'Treatment']

VALID_ENT_PAIRS = {
    ('Treatment', 'Problem'),
    ('Test',      'Problem'),
    ('Problem',   'Problem'),
}

TYPE_PAIR_ALLOWED_LABELS = {
    ('Treatment', 'Problem'): {'no_relation', 'TrAP', 'TrCP', 'TrIP', 'TrNAP', 'TrWP'},
    ('Test',      'Problem'): {'no_relation', 'TeRP', 'TeCP'},
    ('Problem',   'Problem'): {'no_relation', 'PIP'},
}

MAX_PATH_HOPS = 4
NO_PATH_REL = '__no_path__'
PAD_REL = '__pad__'

TRIP_CUE_WORDS = {
    'cải_thiện', 'cải thiện', 'giảm', 'thuyên_giảm', 'thuyên giảm', 'đỡ',
    'khỏi', 'hết', 'ổn_định', 'ổn định', 'bớt', 'phục_hồi', 'phục hồi',
    'tốt_hơn', 'tốt hơn', 'giảm_bớt', 'giảm bớt',
}
PIP_CONJ_CUE_WORDS = {'và', 'với', 'kèm', 'kèm_theo', 'kèm theo'}


def compute_lex_features(tokens, e1_span, e2_span):
    e1s, e1e = e1_span
    e2s, e2e = e2_span
    if e1s <= e2s:
        between = tokens[e1e + 1:e2s]
    else:
        between = tokens[e2e + 1:e1s]
    between_lower = [t.lower() for t in between]
    trip_cue = 1.0 if any(t in TRIP_CUE_WORDS for t in between_lower) else 0.0
    pip_cue = 1.0 if any(t in PIP_CONJ_CUE_WORDS for t in between_lower) else 0.0
    return trip_cue, pip_cue


def _unify(nid: str) -> str:
    return nid[4:] if nid.startswith('cui:') else nid


def build_graph():
    graph = defaultdict(list)
    for line in open(KG_EDGES, encoding='utf-8'):
        e = json.loads(line)
        if e.get('flag'):
            continue
        h, r, t = _unify(e['subject_id']), e['relation'], _unify(e['object_id'])
        graph[h].append((r, t))
        graph[t].append((r + '_inv', h))
    return graph


def bfs_path(graph, start, end, max_depth=MAX_PATH_HOPS, max_visited=2000):
    if start == end:
        return []
    if start not in graph:
        return None
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        if len(visited) > max_visited:
            return None
        node, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        for rel, nxt in graph.get(node, []):
            if nxt == end:
                return path + [(rel, nxt)]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [(rel, nxt)]))
    return None


def _inv_rel(r):
    return r[:-4] if r.endswith('_inv') else r + '_inv'


def bidir_bfs_path(graph, start, end, max_depth=MAX_PATH_HOPS, max_expand=200000):
    if start == end:
        return []
    if start not in graph or end not in graph:
        return None
    par_s, par_e = {start: None}, {end: None}
    front_s, front_e = [start], [end]
    depth_s = depth_e = 0
    expanded = 0
    while front_s and front_e and depth_s + depth_e < max_depth:
        grow_s = len(front_s) <= len(front_e)
        front, par, other = (front_s, par_s, par_e) if grow_s else (front_e, par_e, par_s)
        nxt_front, meet = [], None
        for x in front:
            for rel, y in graph.get(x, []):
                expanded += 1
                if y in par:
                    continue
                par[y] = (x, rel if grow_s else _inv_rel(rel))
                nxt_front.append(y)
                if y in other and meet is None:
                    meet = y
            if meet is not None or expanded > max_expand:
                break
        if grow_s:
            front_s, depth_s = nxt_front, depth_s + 1
        else:
            front_e, depth_e = nxt_front, depth_e + 1
        if meet is not None:
            left, x = [], meet
            while par_s[x] is not None:
                p, r = par_s[x]
                left.append((r, x))
                x = p
            path = left[::-1]
            x = meet
            while par_e[x] is not None:
                p, r = par_e[x]
                path.append((r, p))
                x = p
            return path
        if expanded > max_expand:
            return None
    return None


def typed_rel_sets(graph, n1, n2, max_mid=200000):
    if not n1 or not n2 or n1 == n2 or n1 not in graph or n2 not in graph:
        return set(), set(), set()
    direct = {r for r, y in graph[n1] if y == n2}
    into_n2 = defaultdict(set)
    for r, m in graph[n2]:
        into_n2[m].add(_inv_rel(r))
    hop1, hop2 = set(), set()
    for k, (r1, m) in enumerate(graph[n1]):
        if k > max_mid:
            break
        if m != n2 and m in into_n2:
            hop1.add(r1)
            hop2 |= into_n2[m]
    return direct, hop1, hop2


def build_node2vec_expanded(npz_path, npz_path2=None):
    data = np.load(npz_path, allow_pickle=True)
    node_ids = data['node_ids']
    node_emb = data['node_emb'].astype(np.float32)
    if len(node_emb) != len(node_ids):
        raise ValueError(f'{npz_path}: node_emb {len(node_emb)} rows != node_ids {len(node_ids)} -- positional concatenation would be misaligned, an aligned file is required')

    if npz_path2:
        data2 = np.load(npz_path2, allow_pickle=True)
        node_ids2 = data2['node_ids']
        node_emb2 = data2['node_emb'].astype(np.float32)
        if len(node_emb2) != len(node_ids2):
            raise ValueError(f'{npz_path2}: node_emb {len(node_emb2)} rows != node_ids {len(node_ids2)} -- positional concatenation would be misaligned, an aligned file is required')
        if not np.array_equal(node_ids, node_ids2):
            raise ValueError(f'node_ids order mismatch between {npz_path} and {npz_path2} '
                              '-- cannot concatenate by direct index alignment')
        node_emb = np.concatenate([node_emb, node_emb2], axis=1)

    node2vec = {}
    for i, nid in enumerate(node_ids):
        key = nid[4:] if nid.startswith('cui:') else nid
        node2vec[key] = node_emb[i]
    return node2vec, node_emb.shape[1]


def build_term2node(kg_nodes_path):
    term2node = {}
    for line in open(kg_nodes_path, encoding='utf-8'):
        n = json.loads(line)
        nid = n['cui'] if n.get('cui') else n['id']
        for t in n.get('vi_terms') or []:
            k = t.lower().strip()
            if k:
                term2node.setdefault(k, nid)
    return term2node


def build_en_term2cui(enriched_path):
    term2cui = {}
    for line in open(enriched_path, encoding='utf-8'):
        d = json.loads(line)
        if d.get('cui'):
            term2cui[d['en_term'].lower().strip()] = d['cui']
    return term2cui


def build_kg_en_term2node(kg_nodes_path):
    m = {}
    for line in open(kg_nodes_path, encoding='utf-8'):
        n = json.loads(line)
        nid = n['cui'] if n.get('cui') else n['id']
        for t in n.get('en_terms') or []:
            k = t.lower().strip()
            if k:
                m.setdefault(k, nid)
    return m


KG_EN_TERM2NODE = None
LINK_CUI_ONLY = False
ENT_KG_DIM = 0


def resolve_node(vi_term, en_term, term2node, en_term2cui):
    cui = en_term2cui.get(en_term)
    if cui:
        return cui
    if LINK_CUI_ONLY:
        return None
    nid = term2node.get(vi_term)
    if nid is None and KG_EN_TERM2NODE is not None:
        nid = KG_EN_TERM2NODE.get(en_term)
    return nid


def build_rel_vocab(graph):
    rels = {NO_PATH_REL, PAD_REL}
    for node, nbrs in graph.items():
        for r, _ in nbrs:
            rels.add(r)
    return {r: i for i, r in enumerate(sorted(rels))}


def _overlaps(s1, e1, s2, e2):
    return s1 <= e2 and s2 <= e1


def load_en_entities_by_line(en_path):
    out = []
    for line in open(en_path, encoding='utf-8'):
        r = json.loads(line)
        out.append({e['id']: e.get('en_term', '') for e in r.get('entities', [])})
    return out


def generate_pairs_vi(vi_record, en_ents_by_id, path_cache, stats=None):
    tokens   = vi_record.get('vi_sentence_str', '').split()
    entities = vi_record.get('entities', [])
    rels     = vi_record.get('relations', [])
    rel_map  = {(r['subject_id'], r['object_id']): r['label'] for r in rels}

    examples = []
    for e1, e2 in permutations(entities, 2):
        if (e1['label'], e2['label']) not in VALID_ENT_PAIRS:
            continue
        e1_start = e1.get('vi_start_token_idx', 0)
        e1_end   = e1.get('vi_end_token_idx', 0)
        e2_start = e2.get('vi_start_token_idx', 0)
        e2_end   = e2.get('vi_end_token_idx', 0)
        if _overlaps(e1_start, e1_end, e2_start, e2_end):
            if stats is not None:
                stats['skipped_overlap'] += 1
            continue
        label = REL2IDX.get(rel_map.get((e1['id'], e2['id']), 'no_relation'), 0)

        e1_vi = e1.get('vi_term', '').lower().strip().replace('_', ' ')
        e2_vi = e2.get('vi_term', '').lower().strip().replace('_', ' ')
        e1_en = en_ents_by_id.get(e1['id'], '').lower().strip()
        e2_en = en_ents_by_id.get(e2['id'], '').lower().strip()

        examples.append({
            'tokens':   tokens,
            'e1_span':  (e1_start, e1_end),
            'e1_type':  e1['label'],
            'e1_vi':    e1_vi, 'e1_en': e1_en,
            'e2_span':  (e2_start, e2_end),
            'e2_type':  e2['label'],
            'e2_vi':    e2_vi, 'e2_en': e2_en,
            'label':    label,
        })
    return examples


def load_examples_vi(vi_path, en_path, stats=None):
    en_by_line = load_en_entities_by_line(en_path)
    examples = []
    for i, line in enumerate(open(vi_path, encoding='utf-8')):
        vi_record = json.loads(line)
        en_ents_by_id = en_by_line[i] if i < len(en_by_line) else {}
        exs = generate_pairs_vi(vi_record, en_ents_by_id, None, stats)
        for ex in exs:
            ex['sent_id'] = i
        examples.extend(exs)
    return examples


def attach_kge_rel_indicator(npz_path, splits, log):
    z = np.load(npz_path)
    E, Rel, ids = z['node_emb'].astype(np.float32), z['rel_emb'].astype(np.float32), z['node_ids']
    row = {(i[4:] if i.startswith('cui:') else i): k for k, i in enumerate(ids)}
    d = E.shape[1] // 2
    rr, ri = Rel[:, :d], Rel[:, d:]
    un = lambda n: (n[4:] if isinstance(n, str) and n.startswith('cui:') else n)
    feats = {}
    for name, exs in splits:
        pairs = sorted({(row[un(ex.get('_n1'))], row[un(ex.get('_n2'))]) for ex in exs
                        if un(ex.get('_n1')) in row and un(ex.get('_n2')) in row})
        if pairs:
            P = np.array(pairs); H, T = E[P[:, 0]], E[P[:, 1]]
            hr, hi, tr, ti = H[:, :d], H[:, d:], T[:, :d], T[:, d:]
            S = (hr * tr + hi * ti) @ rr.T + (hr * ti - hi * tr) @ ri.T
            feats[name] = {pq: S[k] for k, pq in enumerate(pairs)}
        else:
            feats[name] = {}
    allv = np.stack(list(feats['train'].values())) if feats['train'] else np.zeros((1, Rel.shape[0]), np.float32)
    mu, sd = allv.mean(0), allv.std(0) + 1e-6
    R = Rel.shape[0]
    for name, exs in splits:
        n_ok = 0
        for ex in exs:
            k = (row.get(un(ex.get('_n1'))), row.get(un(ex.get('_n2'))))
            v = np.zeros(R + 1, dtype=np.float32)
            if k in feats[name]:
                v[:R] = (feats[name][k] - mu) / sd; v[R] = 1.0; n_ok += 1
            ex['_kge'] = v
        log(f'  kge_rel_indicator {name}: {n_ok}/{len(exs)} pairs with a KGE score ({R} relations, {npz_path.split('/')[-1]})')
    return R + 1


def symmetrize_pip(exs):
    key = lambda ex, a, b: (' '.join(ex['tokens']), tuple(ex[a]), tuple(ex[b]))
    pip = {key(ex, 'e1_span', 'e2_span') for ex in exs if ex['label'] == REL2IDX['PIP']}
    n = 0
    for ex in exs:
        if (ex['e1_type'] == ex['e2_type'] == 'Problem' and ex['label'] == REL2IDX['no_relation']
                and key(ex, 'e2_span', 'e1_span') in pip):
            ex['label'] = REL2IDX['PIP']; n += 1
    return n


def load_examples_vi_split(vi_path, en_path, dev_frac, dev_seed, stats=None):
    en_by_line = load_en_entities_by_line(en_path)
    lines = list(open(vi_path, encoding='utf-8'))
    idx = list(range(len(lines)))
    rng = random.Random(dev_seed)
    rng.shuffle(idx)
    n_dev = max(1, int(len(idx) * dev_frac))
    dev_idx = set(idx[:n_dev])

    train_examples, dev_examples = [], []
    for i, line in enumerate(lines):
        vi_record = json.loads(line)
        en_ents_by_id = en_by_line[i] if i < len(en_by_line) else {}
        exs = generate_pairs_vi(vi_record, en_ents_by_id, None, stats)
        for ex in exs:
            ex['sent_id'] = i
        (dev_examples if i in dev_idx else train_examples).extend(exs)
    return train_examples, dev_examples


def load_examples_vi_augment(path, stats=None):
    examples = []
    for line in open(path, encoding='utf-8'):
        vi_record = json.loads(line)
        en_ents_by_id = {e['id']: e.get('en_term', '') for e in vi_record.get('entities', [])}
        examples.extend(generate_pairs_vi(vi_record, en_ents_by_id, None, stats))
    return examples


PATH_SEARCH = {'bidir': False, 'max_visited': 2000}


def build_path_cache(examples, graph, term2node, en_term2cui, max_pairs_log=None):
    cache = {}
    n_resolved_both = 0
    for ex in examples:
        n1 = resolve_node(ex['e1_vi'], ex['e1_en'], term2node, en_term2cui)
        n2 = resolve_node(ex['e2_vi'], ex['e2_en'], term2node, en_term2cui)
        ex['_n1'], ex['_n2'] = n1, n2
        if n1 and n2:
            n_resolved_both += 1
            key = (n1, n2)
            if key not in cache:
                cache[key] = (None if PATH_SEARCH.get('skip')
                              else bidir_bfs_path(graph, n1, n2) if PATH_SEARCH['bidir']
                              else bfs_path(graph, n1, n2, max_visited=PATH_SEARCH['max_visited']))
    return cache, n_resolved_both


CLINICAL_RELS = [
    'treated_by_drug', 'treated_by_procedure', 'may_treat', 'may_be_treated_by', 'alleviates',
    'may_prevent', 'may_be_prevented_by',
    'contraindicated_for', 'has_contraindicated_drug', 'contraindicated_with_disease',
    'contraindicated_class_of', 'has_contraindicated_class',
    'caused_by', 'cause_of', 'due_to', 'has_causative_agent', 'causative_agent_of', 'induces', 'induced_by',
    'is_physiologic_effect_of_chemical_or_drug', 'chemical_or_drug_has_physiologic_effect',
    'diagnosed_by', 'may_diagnose', 'may_be_diagnosed_by', 'has_finding_method', 'finding_method_of',
    'is_interpreted_by', 'interprets', 'has_diagnostic_marker',
    'has_manifestation', 'manifestation_of', 'disease_has_finding', 'is_finding_of_disease',
    'disease_may_have_finding', 'may_be_finding_of_disease', 'has_finding', 'clinically_associated_with',
    'disease_may_have_associated_disease', 'may_be_associated_disease_of_disease', 'has_associated_finding',
    'associated_finding_of', 'has_definitional_manifestation', 'definitional_manifestation_of',
    'has_sign_or_symptom', 'sign_or_symptom_of', 'associated_with',
]
TAXO_RELS = {'isa', 'is_a', 'inverse_isa', 'PAR', 'CHD'}
MAX_MID_DEGREE = 5000


def _rel_base(r):
    return r[:-4] if r.endswith('_inv') else r


SEMTYPE_VI = {
    'Finding': 'phát hiện lâm sàng', 'Disease or Syndrome': 'bệnh hoặc hội chứng',
    'Organic Chemical': 'hợp chất hữu cơ', 'Therapeutic or Preventive Procedure': 'thủ thuật điều trị hoặc dự phòng',
    'Diagnostic Procedure': 'thủ thuật chẩn đoán', 'Sign or Symptom': 'dấu hiệu hoặc triệu chứng',
    'Pathologic Function': 'chức năng bệnh lý', 'Amino Acid, Peptide, or Protein': 'protein hoặc peptide',
    'Neoplastic Process': 'quá trình tân sinh', 'Laboratory Procedure': 'xét nghiệm',
    'Health Care Activity': 'hoạt động chăm sóc y tế', 'Clinical Attribute': 'thuộc tính lâm sàng',
    'Medical Device': 'thiết bị y tế', 'Pharmacologic Substance': 'chất dược lý', 'Clinical Drug': 'thuốc',
    'Injury or Poisoning': 'chấn thương hoặc ngộ độc', 'Intellectual Product': 'khái niệm',
    'Laboratory or Test Result': 'kết quả xét nghiệm', 'Mental or Behavioral Dysfunction': 'rối loạn tâm thần hoặc hành vi',
    'Qualitative Concept': 'khái niệm định tính', 'Functional Concept': 'khái niệm chức năng', 'Gene or Genome': 'gen',
    'Quantitative Concept': 'khái niệm định lượng', 'Bacterium': 'vi khuẩn', 'Anatomical Abnormality': 'bất thường giải phẫu',
    'Body Part, Organ, or Organ Component': 'bộ phận cơ thể', 'Body Substance': 'chất dịch cơ thể',
    'Congenital Abnormality': 'dị tật bẩm sinh', 'Cell': 'tế bào', 'Spatial Concept': 'khái niệm không gian',
    'Nucleic Acid, Nucleoside, or Nucleotide': 'axit nucleic', 'Acquired Abnormality': 'bất thường mắc phải',
    'Organ or Tissue Function': 'chức năng cơ quan', 'Organism Function': 'chức năng cơ thể', 'Food': 'thực phẩm',
    'Manufactured Object': 'vật dụng', 'Physiologic Function': 'chức năng sinh lý', 'Body Location or Region': 'vùng cơ thể',
    'Virus': 'vi rút', 'Hormone': 'hormone', 'Antibiotic': 'kháng sinh', 'Vitamin': 'vitamin', 'Enzyme': 'enzyme',
    'Immunologic Factor': 'yếu tố miễn dịch', 'Biologically Active Substance': 'chất có hoạt tính sinh học',
    'Fungus': 'nấm', 'Inorganic Chemical': 'hợp chất vô cơ', 'Element, Ion, or Isotope': 'nguyên tố hoặc ion',
    'Hazardous or Poisonous Substance': 'chất độc', 'Cell or Molecular Dysfunction': 'rối loạn tế bào',
}
REL_VI = {
    'treated_by_drug': 'được điều trị bằng', 'treated_by_procedure': 'được điều trị bằng', 'may_treat': 'có thể điều trị',
    'may_be_treated_by': 'có thể được điều trị bằng', 'alleviates': 'làm giảm', 'may_prevent': 'có thể phòng ngừa',
    'may_be_prevented_by': 'có thể được phòng ngừa bằng', 'contraindicated_for': 'chống chỉ định với',
    'has_contraindicated_drug': 'chống chỉ định dùng', 'contraindicated_with_disease': 'chống chỉ định khi có',
    'contraindicated_class_of': 'là nhóm thuốc chống chỉ định với', 'has_contraindicated_class': 'chống chỉ định nhóm thuốc',
    'caused_by': 'được gây ra bởi', 'cause_of': 'là nguyên nhân của', 'due_to': 'là do', 'has_causative_agent': 'có tác nhân gây bệnh là',
    'causative_agent_of': 'là tác nhân gây', 'induces': 'gây ra', 'induced_by': 'được gây ra bởi',
    'is_physiologic_effect_of_chemical_or_drug': 'là tác dụng sinh lý của', 'chemical_or_drug_has_physiologic_effect': 'có tác dụng sinh lý',
    'diagnosed_by': 'được chẩn đoán bằng', 'has_diagnostic_marker': 'được chẩn đoán dựa vào', 'may_diagnose': 'có thể chẩn đoán', 'may_be_diagnosed_by': 'có thể được chẩn đoán bằng',
    'has_finding_method': 'được phát hiện bằng', 'finding_method_of': 'là phương pháp phát hiện', 'is_interpreted_by': 'được đánh giá bằng',
    'interprets': 'dùng để đánh giá', 'has_manifestation': 'có biểu hiện', 'manifestation_of': 'là biểu hiện của',
    'disease_has_finding': 'có dấu hiệu', 'is_finding_of_disease': 'là dấu hiệu của', 'disease_may_have_finding': 'có thể có dấu hiệu',
    'may_be_finding_of_disease': 'có thể là dấu hiệu của', 'has_finding': 'có phát hiện', 'clinically_associated_with': 'có liên quan lâm sàng với',
    'disease_may_have_associated_disease': 'có thể đi kèm', 'may_be_associated_disease_of_disease': 'có thể đi kèm',
    'has_associated_finding': 'có phát hiện đi kèm', 'associated_finding_of': 'là phát hiện đi kèm của',
    'has_definitional_manifestation': 'có biểu hiện đặc trưng', 'definitional_manifestation_of': 'là biểu hiện đặc trưng của',
    'has_sign_or_symptom': 'có triệu chứng', 'sign_or_symptom_of': 'là triệu chứng của', 'associated_with': 'có liên quan với',
}


REL_FAMILY = {}
for _fam, _rels in {
    'điều trị': ['treated_by_drug', 'treated_by_procedure', 'may_treat', 'may_be_treated_by', 'alleviates'],
    'phòng ngừa': ['may_prevent', 'may_be_prevented_by', 'prevention_mentions'],
    'chống chỉ định': ['contraindicated_for', 'has_contraindicated_drug', 'contraindicated_with_disease',
                       'contraindicated_class_of', 'has_contraindicated_class'],
    'nguyên nhân': ['caused_by', 'cause_of', 'due_to', 'has_causative_agent', 'causative_agent_of', 'induces', 'induced_by',
                    'is_physiologic_effect_of_chemical_or_drug', 'chemical_or_drug_has_physiologic_effect'],
    'chẩn đoán': ['diagnosed_by', 'may_diagnose', 'may_be_diagnosed_by', 'has_finding_method', 'finding_method_of',
                  'is_interpreted_by', 'interprets', 'has_diagnostic_marker'],
    'biểu hiện': ['has_manifestation', 'manifestation_of', 'disease_has_finding', 'is_finding_of_disease',
                  'disease_may_have_finding', 'may_be_finding_of_disease', 'has_finding', 'has_associated_finding',
                  'associated_finding_of', 'has_definitional_manifestation', 'definitional_manifestation_of',
                  'has_sign_or_symptom', 'sign_or_symptom_of'],
    'liên quan': ['clinically_associated_with', 'disease_may_have_associated_disease',
                  'may_be_associated_disease_of_disease', 'associated_with'],
}.items():
    for _r in _rels:
        REL_FAMILY[_r] = _fam
UP_FROM = {'isa', 'is_a', 'inverse_isa_inv'}
UP_INTO = {'isa_inv', 'is_a_inv', 'inverse_isa'}


FAMILY_ORDER = ['điều trị', 'phòng ngừa', 'chống chỉ định', 'nguyên nhân', 'chẩn đoán', 'biểu hiện', 'liên quan']


def kg_pair_families(graph, n1, n2, max_facts=3):
    if not n1 or not n2 or n1 == n2 or n1 not in graph or n2 not in graph:
        return []
    fams = {REL_FAMILY.get(_rel_base(r)) for r, y in graph[n1] if y == n2}
    return [f for f in FAMILY_ORDER if f in fams][:max_facts]


_TP = {'điều trị': '{T} có thể điều trị {P}', 'phòng ngừa': '{T} có thể phòng ngừa {P}',
       'chống chỉ định': '{T} chống chỉ định khi có {P}', 'nguyên nhân': '{T} có thể gây ra {P}',
       'chẩn đoán': '{T} có liên quan với {P}', 'biểu hiện': '{T} có liên quan với {P}', 'liên quan': '{T} có liên quan với {P}'}
_TeP = {'chẩn đoán': '{T} dùng để chẩn đoán {P}', 'biểu hiện': '{T} dùng để phát hiện {P}'}
_PP = {'nguyên nhân': '{A} và {B} có quan hệ nhân quả', 'biểu hiện': '{A} và {B} có quan hệ bệnh – dấu hiệu',
       'liên quan': '{A} có liên quan với {B}'}


def _fact_text(fam, m1, t1, m2, t2):
    roles = {t1: m1, t2: m2}
    if {t1, t2} == {'Treatment', 'Problem'}:
        return _TP[fam].format(T=roles['Treatment'], P=roles['Problem'])
    if {t1, t2} == {'Test', 'Problem'}:
        return _TeP.get(fam, '{T} có liên quan với {P}').format(T=roles['Test'], P=roles['Problem'])
    return _PP.get(fam, '{A} có liên quan với {B}').format(A=m1, B=m2)


def build_kg_sentence(mode, m1, t1, m2, t2, n1, n2, fams, meta):
    parts = []
    if mode in ('types', 'both'):
        for txt, n in ((m1, n1), (m2, n2)):
            if n and n in meta:
                st = meta[n][1]
                parts.append(f'{txt} là {SEMTYPE_VI.get(st, st.lower())}')
        if not parts and mode == 'types':
            parts.append('không rõ kiểu')
    if mode in ('rels', 'both'):
        if not (n1 and n2):
            parts.append('[R] không rõ [/R]')
        elif not fams:
            parts.append('[R] không có quan hệ đã biết [/R]')
        else:
            parts.append('[R] ' + ' ; '.join(_fact_text(f, m1, t1, m2, t2) for f in fams) + ' [/R]')
    return ' ; '.join(parts)


def clinical_rel_vec(graph, n1, n2, deg):
    C = len(CLINICAL_RELS)
    idx = {}
    for k, r in enumerate(CLINICAL_RELS):
        idx[r] = 2 * k
        idx[r + '_inv'] = 2 * k + 1
    v = np.zeros(3 * 2 * C + 1, dtype=np.float32)
    if not n1 or not n2 or n1 not in graph or n2 not in graph or n1 == n2:
        return v
    v[-1] = 1.0
    for r, y in graph[n1]:
        if y == n2 and r in idx:
            v[idx[r]] = 1.0
    into_n2 = defaultdict(set)
    for r, m in graph[n2]:
        into_n2[m].add(_inv_rel(r))
    for r1, m in graph[n1]:
        if m == n2 or m not in into_n2 or deg.get(m, 0) > MAX_MID_DEGREE:
            continue
        for r2 in into_n2[m]:
            c1, c2 = r1 in idx, r2 in idx
            t1, t2 = _rel_base(r1) in TAXO_RELS, _rel_base(r2) in TAXO_RELS
            if c1 and c2:
                v[2 * C + idx[r1]] = 1.0
                v[2 * C + idx[r2]] = 1.0
            elif c2 and t1:
                v[4 * C + idx[r2]] = 1.0
            elif c1 and t2:
                v[4 * C + idx[r1]] = 1.0
    return v


def build_typed_rel_cache(examples, graph):
    cache = {}
    for ex in examples:
        key = (ex.get('_n1'), ex.get('_n2'))
        if key[0] and key[1] and key not in cache:
            cache[key] = typed_rel_sets(graph, *key)
    return cache


class REDataset(Dataset):
    def __init__(self, examples, tokenizer, path_cache, node2vec, rel2idx, kg_dim, max_len=256,
                 typed_rel_cache=None):
        self.examples = examples
        self.tokenizer = tokenizer
        self.path_cache = path_cache
        self.node2vec = node2vec
        self.rel2idx = rel2idx
        self.kg_dim = kg_dim
        self.max_len = max_len
        self.zero_vec = np.zeros(kg_dim, dtype=np.float32)
        self.typed_rel_cache = typed_rel_cache

    def _typed_rel_vec(self, ex):
        if '_kge' in ex:
            return ex['_kge']
        R = len(self.rel2idx)
        v = np.zeros(3 * R, dtype=np.float32)
        sets = self.typed_rel_cache.get((ex.get('_n1'), ex.get('_n2')))
        if sets:
            for block, rels in enumerate(sets):
                for r in rels:
                    if r in self.rel2idx:
                        v[block * R + self.rel2idx[r]] = 1.0
        return v

    def __len__(self): return len(self.examples)

    def _get_path_hops(self, ex):
        n1, n2 = ex.get('_n1'), ex.get('_n2')
        path = self.path_cache.get((n1, n2)) if (n1 and n2) else None
        if not path:
            return [(NO_PATH_REL, self.zero_vec)]
        hops = []
        for rel, node_id in path[:MAX_PATH_HOPS]:
            vec = self.node2vec.get(node_id, self.zero_vec)
            hops.append((rel, vec))
        return hops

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

        kgsent = ex.get('_kgsent')
        if kgsent:
            enc = self.tokenizer(
                marked, kgsent.split(), is_split_into_words=True,
                max_length=self.max_len, truncation='only_first', padding='max_length',
                return_tensors='pt',
            )
        else:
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

        if e1_tok[0] <= e2_tok[0]:
            first_span, second_span = e1_tok, e2_tok
        else:
            first_span, second_span = e2_tok, e1_tok

        last_real = int(sum(enc['attention_mask'].squeeze(0).tolist())) - 1
        sep_id = self.tokenizer.sep_token_id
        first_sep = input_ids.index(sep_id, 1) if sep_id in input_ids[1:] else last_real
        before_span = (1, first_span[0] - 1)
        between_span = (first_span[1] + 1, second_span[0] - 1)
        after_span = (second_span[1] + 1, max(second_span[1] + 1, first_sep - 1))
        rel_tok = find_span('[R]', '[/R]') if kgsent and '[R]' in kgsent else (1, 0)

        hops = self._get_path_hops(ex)
        path_rel_ids = np.full(MAX_PATH_HOPS, self.rel2idx[PAD_REL], dtype=np.int64)
        path_vecs = np.zeros((MAX_PATH_HOPS, self.kg_dim), dtype=np.float32)
        path_mask = np.zeros(MAX_PATH_HOPS, dtype=np.float32)
        for i, (rel, vec) in enumerate(hops[:MAX_PATH_HOPS]):
            path_rel_ids[i] = self.rel2idx.get(rel, self.rel2idx[NO_PATH_REL])
            path_vecs[i] = vec
            path_mask[i] = 1.0

        type_pair_id = TYPE_PAIR_LIST.index((e1t, e2t))
        lex_feat = compute_lex_features(tokens, ex['e1_span'], ex['e2_span'])
        typed_rel = (self._typed_rel_vec(ex) if self.typed_rel_cache is not None
                     else np.zeros(1, dtype=np.float32))
        if ENT_KG_DIM:
            z = (np.zeros(ENT_KG_DIM, dtype=np.float32), 0.0)
            k1, k2 = ex.get('_kg1') or z, ex.get('_kg2') or z
            ent_kg = np.stack([k1[0], k2[0]]).astype(np.float32)
            ent_flag = np.array([k1[1], k2[1]], dtype=np.float32)
        else:
            ent_kg, ent_flag = np.zeros((2, 1), dtype=np.float32), np.zeros(2, dtype=np.float32)
        clin = ex['_clin'] if '_clin' in ex else np.zeros(1, dtype=np.float32)

        return {
            'kd':             torch.tensor(ex['_kd'] if '_kd' in ex else np.zeros(NUM_RELS), dtype=torch.float32),
            'ent_kg':         torch.tensor(ent_kg),
            'ent_flag':       torch.tensor(ent_flag),
            'clin':           torch.tensor(clin),
            'typed_rel':      torch.tensor(typed_rel),
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'e1_span':        torch.tensor(e1_tok),
            'e2_span':        torch.tensor(e2_tok),
            'before_span':    torch.tensor(before_span),
            'between_span':   torch.tensor(between_span),
            'after_span':     torch.tensor(after_span),
            'rel_span':       torch.tensor(rel_tok),
            'path_rel_ids':   torch.tensor(path_rel_ids),
            'path_vecs':      torch.tensor(path_vecs),
            'path_mask':      torch.tensor(path_mask),
            'type_pair_id':   torch.tensor(type_pair_id, dtype=torch.long),
            'lex_feat':       torch.tensor(lex_feat, dtype=torch.float32),
            'label':          torch.tensor(ex['label'], dtype=torch.long),
        }


TYPE_PAIR_LIST = sorted(VALID_ENT_PAIRS)

def build_type_mask():
    mask = torch.zeros(len(TYPE_PAIR_LIST), NUM_RELS)
    for i, pair in enumerate(TYPE_PAIR_LIST):
        allowed = TYPE_PAIR_ALLOWED_LABELS[pair]
        for j, rel in enumerate(REL_TYPES):
            if rel not in allowed:
                mask[i, j] = float('-inf')
    return mask


class PathGNNEncoder(nn.Module):

    def __init__(self, kg_dim: int, num_rels: int, rel_dim: int = 32, hidden: int = 64):
        super().__init__()
        self.rel_emb = nn.Embedding(num_rels, rel_dim)
        self.gru = nn.GRU(kg_dim + rel_dim, hidden, batch_first=True, bidirectional=True)
        self.out_dim = hidden * 2

    def forward(self, path_rel_ids, path_vecs, path_mask):
        rel_vecs = self.rel_emb(path_rel_ids)
        hop_in = torch.cat([path_vecs, rel_vecs], dim=-1)
        lengths = path_mask.sum(dim=1).clamp(min=1).long().cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            hop_in, lengths, batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        e_path = torch.cat([h_n[0], h_n[1]], dim=-1)
        return e_path


class BertREPathGNN(nn.Module):
    def __init__(self, bert_model: str, num_rels: int, kg_dim: int, num_kg_rels: int,
                 type_mask: torch.Tensor, dropout: float = 0.1,
                 use_lexical_feat: bool = False, use_rel_type_feat: bool = False,
                 rel_type_dim: int = 16, use_kg_path: bool = True,
                 typed_rel_in: int = 0, typed_rel_dim: int = 32, pooling: str = 'attn',
                 ent_kg_in: int = 0, ent_kg_dim: int = 64, clin_in: int = 0, clin_dim: int = 32,
                 kg_rel_feat: bool = False, kg_inject: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(bert_model)
        hidden = self.encoder.config.hidden_size

        self.use_kg_path = use_kg_path
        self.path_encoder = PathGNNEncoder(kg_dim, num_kg_rels) if use_kg_path else None
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('type_mask', type_mask)

        self.span_attn = nn.Linear(hidden, 1) if pooling == 'attn' else None

        feat_dim = hidden * 5 + (self.path_encoder.out_dim if use_kg_path else 0)

        self.use_lexical_feat = use_lexical_feat
        if use_lexical_feat:
            feat_dim += 2

        self.use_rel_type_feat = use_rel_type_feat
        if use_rel_type_feat:
            self.rel_type_emb = nn.Embedding(num_kg_rels, rel_type_dim)
            feat_dim += rel_type_dim

        self.typed_rel_proj = nn.Linear(typed_rel_in, typed_rel_dim) if typed_rel_in else None
        if self.typed_rel_proj is not None:
            feat_dim += typed_rel_dim

        self.ent_kg_proj = nn.Linear(ent_kg_in, ent_kg_dim) if ent_kg_in else None
        if self.ent_kg_proj is not None:
            feat_dim += 4 * ent_kg_dim + 2
        self.kg_inject_proj = (nn.Sequential(nn.Linear(ent_kg_in, hidden), nn.LayerNorm(hidden))
                               if kg_inject and ent_kg_in else None)
        self.kg_inject_gate = nn.Parameter(torch.zeros(1)) if self.kg_inject_proj is not None else None
        self.clin_proj = nn.Linear(clin_in, clin_dim) if clin_in else None
        if self.clin_proj is not None:
            feat_dim += clin_dim
        self.kg_rel_feat = kg_rel_feat
        if kg_rel_feat:
            feat_dim += hidden

        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_rels),
        )

    def extract_features(self, input_ids, attention_mask, e1_span, e2_span,
                          before_span, between_span, after_span,
                          path_rel_ids, path_vecs, path_mask, lex_feat=None, typed_rel=None,
                          ent_kg=None, ent_flag=None, clin=None, rel_span=None):
        if self.kg_inject_proj is None:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            emb = self.encoder.embeddings.word_embeddings(input_ids)
            L = input_ids.size(1)
            pos_idx = torch.arange(L, device=input_ids.device)
            add = 0
            for k, spans in ((0, e1_span), (1, e2_span)):
                sp = torch.as_tensor(spans, device=input_ids.device)
                m = ((pos_idx[None] >= sp[:, :1]) & (pos_idx[None] <= sp[:, 1:])).to(emb.dtype)
                v = self.kg_inject_proj(ent_kg[:, k]) * ent_flag[:, k:k + 1]
                add = add + m[..., None] * v[:, None, :]
            emb = emb + self.kg_inject_gate * add
            pad = self.encoder.config.pad_token_id
            nm = input_ids.ne(pad).int()
            position_ids = (torch.cumsum(nm, dim=1) * nm).long() + pad
            out = self.encoder(inputs_embeds=emb, attention_mask=attention_mask, position_ids=position_ids)
        h   = out.last_hidden_state
        hidden = h.size(-1)

        def avg_span(spans):
            vecs = []
            for i, (s, e) in enumerate(spans):
                if e >= s:
                    span_h = h[i, s:e + 1]
                    if self.span_attn is None:
                        vecs.append(span_h.mean(0))
                        continue
                    scores = self.span_attn(span_h)
                    weights = torch.softmax(scores, dim=0)
                    vecs.append((weights * span_h).sum(0))
                else:
                    vecs.append(torch.zeros(hidden, device=h.device, dtype=h.dtype))
            return torch.stack(vecs)

        c_before = avg_span(before_span)
        e1_bert = avg_span(e1_span)
        c_between = avg_span(between_span)
        e2_bert = avg_span(e2_span)
        c_after = avg_span(after_span)

        parts = [c_before, e1_bert, c_between, e2_bert, c_after]
        if self.kg_rel_feat:
            parts.append(avg_span(rel_span))
        if self.use_kg_path:
            parts.append(self.path_encoder(path_rel_ids, path_vecs, path_mask))
        if self.use_lexical_feat:
            parts.append(lex_feat)
        if self.use_rel_type_feat:
            parts.append(self.rel_type_emb(path_rel_ids[:, 0]))
        if self.typed_rel_proj is not None:
            parts.append(torch.relu(self.typed_rel_proj(typed_rel)))
        if self.ent_kg_proj is not None:
            pa = torch.tanh(self.ent_kg_proj(ent_kg[:, 0])) * ent_flag[:, 0:1]
            pb = torch.tanh(self.ent_kg_proj(ent_kg[:, 1])) * ent_flag[:, 1:2]
            parts.extend([pa, pb, pa * pb, (pa - pb).abs(), ent_flag])
        if self.clin_proj is not None:
            parts.append(torch.relu(self.clin_proj(clin)))

        return self.dropout(torch.cat(parts, dim=-1))

    def forward(self, input_ids, attention_mask, e1_span, e2_span,
                before_span, between_span, after_span,
                path_rel_ids, path_vecs, path_mask, type_pair_id, lex_feat=None, typed_rel=None,
                ent_kg=None, ent_flag=None, clin=None, rel_span=None):
        feat = self.extract_features(input_ids, attention_mask, e1_span, e2_span,
                                      before_span, between_span, after_span,
                                      path_rel_ids, path_vecs, path_mask, lex_feat, typed_rel,
                                      ent_kg, ent_flag, clin, rel_span)
        logits = self.classifier(feat)

        mask = self.type_mask[type_pair_id]
        return logits + mask


def collate(batch):
    return {
        'input_ids':      torch.stack([b['input_ids'] for b in batch]),
        'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
        'e1_span':        torch.stack([b['e1_span'] for b in batch]),
        'e2_span':        torch.stack([b['e2_span'] for b in batch]),
        'before_span':    torch.stack([b['before_span'] for b in batch]),
        'between_span':   torch.stack([b['between_span'] for b in batch]),
        'after_span':     torch.stack([b['after_span'] for b in batch]),
        'rel_span':       torch.stack([b['rel_span'] for b in batch]),
        'path_rel_ids':   torch.stack([b['path_rel_ids'] for b in batch]),
        'path_vecs':      torch.stack([b['path_vecs'] for b in batch]),
        'path_mask':      torch.stack([b['path_mask'] for b in batch]),
        'type_pair_id':   torch.stack([b['type_pair_id'] for b in batch]),
        'lex_feat':       torch.stack([b['lex_feat'] for b in batch]),
        'typed_rel':      torch.stack([b['typed_rel'] for b in batch]),
        'kd':             torch.stack([b['kd'] for b in batch]),
        'ent_kg':         torch.stack([b['ent_kg'] for b in batch]),
        'ent_flag':       torch.stack([b['ent_flag'] for b in batch]),
        'clin':           torch.stack([b['clin'] for b in batch]),
        'label':          torch.stack([b['label'] for b in batch]),
    }


def evaluate(model, loader, device, return_preds=False):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
                batch['e1_span'].tolist(),
                batch['e2_span'].tolist(),
                batch['before_span'].tolist(),
                batch['between_span'].tolist(),
                batch['after_span'].tolist(),
                batch['path_rel_ids'].to(device),
                batch['path_vecs'].to(device),
                batch['path_mask'].to(device),
                batch['type_pair_id'].to(device),
                batch['lex_feat'].to(device),
                batch['typed_rel'].to(device),
                batch['ent_kg'].to(device),
                batch['ent_flag'].to(device),
                batch['clin'].to(device),
                batch['rel_span'].tolist(),
            )
            all_preds.extend(logits.argmax(-1).cpu().tolist())
            all_labels.extend(batch['label'].tolist())
            if return_preds:
                all_probs.extend(torch.softmax(logits.float(), -1).cpu().tolist())

    labels = list(range(1, NUM_RELS))
    p = precision_score(all_labels, all_preds, labels=labels, average='micro', zero_division=0)
    r = recall_score(all_labels, all_preds, labels=labels, average='micro', zero_division=0)
    f = f1_score(all_labels, all_preds, labels=labels, average='micro', zero_division=0)
    if return_preds:
        return p, r, f, all_preds, all_labels, all_probs
    return p, r, f


def dump_preds(path, exs, preds, labels, probs):
    with open(path, 'w', encoding='utf-8') as fo:
        for i, (ex, pr, gl, pb) in enumerate(zip(exs, preds, labels, probs)):
            assert ex['label'] == gl, 'order mismatch between test_exs and DataLoader'
            fo.write(json.dumps({'i': i, 'gold': IDX2REL[gl], 'pred': IDX2REL[pr], 'probs': [round(x, 4) for x in pb],
                                 'e1': ex.get('e1_vi'), 'e2': ex.get('e2_vi'), 't1': ex.get('e1_type'), 't2': ex.get('e2_type'),
                                 'n1': ex.get('_n1'), 'n2': ex.get('_n2'), 'sent': ' '.join(ex.get('tokens') or []),
                                 'e1_span': ex.get('e1_span'), 'e2_span': ex.get('e2_span')}, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bert_model', default='vinai/phobert-base')
    parser.add_argument('--epochs',     type=int,   default=10,
                        help='fixed number of training epochs')
    parser.add_argument('--batch_size', type=int,   default=32)
    parser.add_argument('--lr',         type=float, default=2e-5)
    parser.add_argument('--max_len',    type=int,   default=256)
    parser.add_argument('--gpu',        type=int,   default=0)
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--tag',        default=None)
    parser.add_argument('--dump_train_preds', default=None,
                        help='with --eval_only: also write probabilities on the training set')
    parser.add_argument('--kd_teacher', default=None,
                        help='distillation: comma-separated files of teacher probabilities on the training set')
    parser.add_argument('--kd_alpha', type=float, default=0.5)
    parser.add_argument('--kd_T', type=float, default=2.0)
    parser.add_argument('--train_en', default=None,
                        help='English file parallel to --train_vi (aligned by line)')
    parser.add_argument('--kge_rel_indicator', default=None,
                        help='ComplEx file (node_emb, rel_emb, node_ids). Scores of all relation types between the two nodes are used as features')
    parser.add_argument('--pip_symmetric', action='store_true',
                        help='treat PIP as symmetric during training (the reversed pair is also labelled PIP)')
    parser.add_argument('--class_weight_power', type=float, default=1.0,
                        help='class weight = (balanced)^p, 1 = fully balanced, 0 = unweighted')
    parser.add_argument('--kg_inject', choices=['none', 'mention'], default='none',
                        help='mention: add the KG vector (zero-initialised gate) to the input embeddings of entity tokens (deep injection). Requires --entity_kg')
    parser.add_argument('--eval_only',  default=None,
                        help='_best.pt checkpoint: no training, run only the test set and write predictions to --dump_preds')
    parser.add_argument('--dump_preds', default=None, help='JSONL file of per-pair test predictions')
    parser.add_argument('--dump_dev_preds', default=None,
                        help='with --eval_only: also write per-pair development predictions')
    parser.add_argument('--nodes_path', default=None,
                        help='nodes.jsonl file of the graph')
    parser.add_argument('--edges_path', default=None)
    parser.add_argument('--kg_rgat_npz', default=None,
                        help='node embedding file (node_ids, node_emb) matching --nodes_path')
    parser.add_argument('--kg_rgat_npz2', default=None,
                        help='second node embedding file, concatenated with --kg_rgat_npz per node (same node_ids order)')
    parser.add_argument('--kg_name', default='kg_expanded',
                        help='label written to the results file')
    parser.add_argument('--augment_path', default=None,
                        help='JSONL file of synthetic data appended to the training set')
    parser.add_argument('--dev_frac', type=float, default=0.1,
                        help='proportion of training sentences used as development set for checkpoint selection')
    parser.add_argument('--dev_seed', type=int, default=1234,
                        help='seed for the train/dev split, separate from --seed so that all seeds share the development set')
    parser.add_argument('--oversample_classes', nargs='+', default=[],
                        help='relation labels repeated in the training set')
    parser.add_argument('--oversample_factor', type=int, default=3,
                        help='number of occurrences of each example of --oversample_classes')
    parser.add_argument('--lexical_features', action='store_true',
                        help='add two binary lexical features to the classifier (compute_lex_features)')
    parser.add_argument('--rel_type_feature', action='store_true',
                        help='add the relation type embedding of the first step of the KG path')
    parser.add_argument('--focal_gamma', type=float, default=0.0,
                        help='0 = class-weighted cross-entropy, > 0 = focal loss with this exponent')
    parser.add_argument('--disable_kg_path', action='store_true',
                        help='remove the KG path representation from the classifier and keep the other components')
    parser.add_argument('--bidir_bfs', action='store_true',
                        help='find KG paths with bidirectional BFS')
    parser.add_argument('--bfs_max_visited', type=int, default=2000,
                        help='limit on the number of visited nodes of one-directional BFS')
    parser.add_argument('--typed_rel_feature', action='store_true',
                        help='add a multi-hot vector of direct and two-hop KG relation types between the two entities')
    parser.add_argument('--en_term_kg_fallback', action='store_true',
                        help='entity linking: when neither the CUI nor the Vietnamese term is found, look up the English terms of the nodes')
    parser.add_argument('--link_cui_only', action='store_true',
                        help='link entities only through the CUI of the English term')
    parser.add_argument('--entity_kg', choices=['none', 'hard', 'soft'], default='none',
                        help='hard: node embedding of the linked entity (--kg_rgat_npz); soft: embedding of the nearest KG term (--soft_kg_npz, --soft_kg_termvecs)')
    parser.add_argument('--soft_kg_npz', default=None, help='embedding file with terms and matrix for soft matching')
    parser.add_argument('--soft_kg_termvecs', default=None, help='term vectors for soft matching (build_soft_kg_termvecs.py)')
    parser.add_argument('--soft_kg_crossfit', type=int, default=0,
                        help='K > 0: K-fold cross-fitting for soft matching of train/dev entities')
    parser.add_argument('--pre_ner_nodes',
                        default=f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG_before_ner_terms/nodes.jsonl',
                        help='nodes.jsonl of the graph before terms from the NER data were added')
    parser.add_argument('--kg_sentence', choices=['none', 'types', 'rels', 'both'], default='none',
                        help='knowledge sentence as second segment: types = semantic types, rels = clinical relations, both = both')
    parser.add_argument('--clinical_rel_feature', action='store_true',
                        help='add a multi-hot vector of direct and two-hop clinical relations between the two entities')
    parser.add_argument('--pooling', choices=['attn', 'mean'], default='attn',
                        help='token pooling within each region: attn = attention pooling, mean = mean pooling')
    parser.add_argument('--train_vi', default=None, help='Vietnamese training file')
    parser.add_argument('--test_vi', default=None, help='Vietnamese test file')
    args = parser.parse_args()

    global KG_NODES, KG_EDGES, KG_RGAT_NPZ
    if args.nodes_path:
        KG_NODES = Path(args.nodes_path)
    if args.edges_path:
        KG_EDGES = Path(args.edges_path)
    if args.kg_rgat_npz:
        KG_RGAT_NPZ = Path(args.kg_rgat_npz)
    KG_RGAT_NPZ2 = Path(args.kg_rgat_npz2) if args.kg_rgat_npz2 else None

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    model_short = args.bert_model.split('/')[-1]
    tag = args.tag or f'{model_short}_path_gnn_attnpool'
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = CKPT_DIR.parent / 'logs_vi' / f'{tag}.log'
    log_path.parent.mkdir(exist_ok=True)

    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    def log(msg):
        print(msg, flush=True)
        logging.info(msg)

    def file_stamp(p):
        if p is None:
            return None
        st = Path(p).stat()
        return f'{p} (size={st.st_size} mtime={st.st_mtime:.0f})'

    cmd = ' '.join([sys.executable] + sys.argv)
    log(f'[cmd] {cmd}')
    log(f'[determinism] seed={args.seed} dev_seed={args.dev_seed} cudnn.deterministic=True '
        f'cudnn.benchmark=False use_deterministic_algorithms=True '
        f'CUBLAS_WORKSPACE_CONFIG={os.environ.get("CUBLAS_WORKSPACE_CONFIG")} '
        f'PYTHONHASHSEED={os.environ.get("PYTHONHASHSEED")}')
    log(f'[config] model={args.bert_model} tag={tag} device={device} kg={args.kg_name} data=fixed_wseg')
    log(f'  nodes={file_stamp(KG_NODES)}\n  edges={file_stamp(KG_EDGES)}\n  rgat_npz={file_stamp(KG_RGAT_NPZ)}'
        + (f'\n  rgat_npz2={file_stamp(KG_RGAT_NPZ2)} (concatenated)' if KG_RGAT_NPZ2 else ''))

    log('Building KG graph, node2vec (node-id-keyed), term2node, en_term2cui...')
    node2vec, kg_dim = build_node2vec_expanded(KG_RGAT_NPZ, KG_RGAT_NPZ2)
    term2node = build_term2node(KG_NODES)
    en_term2cui = build_en_term2cui(N2C2_UMLS_ENRICHED_PATH)
    global KG_EN_TERM2NODE
    if args.en_term_kg_fallback:
        KG_EN_TERM2NODE = build_kg_en_term2node(KG_NODES)
        log(f'  en_term_kg_fallback: {len(KG_EN_TERM2NODE)} en_terms from KG nodes')
    global LINK_CUI_ONLY, ENT_KG_DIM
    LINK_CUI_ONLY = args.link_cui_only
    log(f'  entity linking: {('ONLY through the CUI of en_term' if LINK_CUI_ONLY else 'CUI first, then vi_term')}')
    PATH_SEARCH['bidir'] = args.bidir_bfs
    PATH_SEARCH['max_visited'] = args.bfs_max_visited
    PATH_SEARCH['skip'] = args.disable_kg_path
    log(f'  path search: {('bidirectional BFS' if args.bidir_bfs else f'one-directional BFS, max_visited={args.bfs_max_visited}')}')
    graph = build_graph()
    rel2idx = build_rel_vocab(graph)
    log(f'  node2vec={len(node2vec)} kg_dim={kg_dim} term2node={len(term2node)} '
        f'en_term2cui={len(en_term2cui)} graph_nodes={len(graph)} num_kg_rels={len(rel2idx)}')

    stats = Counter()
    log('Loading data...')
    train_vi = Path(args.train_vi) if args.train_vi else BASE_DIR / 'n2c2_2010_train_vi_fixed_wseg.jsonl'
    train_en = Path(args.train_en) if args.train_en else BASE_DIR / 'n2c2_2010_train_en.jsonl'
    test_vi  = Path(args.test_vi) if args.test_vi else BASE_DIR / 'n2c2_2010_test_vi_fixed_wseg.jsonl'
    test_en  = BASE_DIR / 'n2c2_2010_test_en.jsonl'
    log(f'  train_vi={file_stamp(train_vi)}\n  test_vi={file_stamp(test_vi)}')

    train_exs, dev_exs = load_examples_vi_split(train_vi, train_en, args.dev_frac, args.dev_seed, stats)
    log(f'  n2c2 train/dev examples: {len(train_exs)}/{len(dev_exs)}  '
        f'(dev_frac={args.dev_frac} dev_seed={args.dev_seed}, sentence-level split, '
        f'skipped overlap: {stats["skipped_overlap"]})')
    if args.pip_symmetric:
        n_tr, n_dv = symmetrize_pip(train_exs), symmetrize_pip(dev_exs)
        log(f'  pip_symmetric: reversed PIP pairs labelled PIP, train +{n_tr}, dev +{n_dv} (test unchanged)')
    if args.augment_path:
        aug_exs = load_examples_vi_augment(Path(args.augment_path), stats)
        log(f'  augment examples: {len(aug_exs)}  (from {args.augment_path})')
        train_exs.extend(aug_exs)
    if args.oversample_classes:
        target_idxs = {REL2IDX[c] for c in args.oversample_classes}
        to_dup = [ex for ex in train_exs if ex['label'] in target_idxs]
        for _ in range(args.oversample_factor - 1):
            train_exs.extend(to_dup)
        log(f'  oversampled {args.oversample_classes} x{args.oversample_factor}: '
            f'{len(to_dup)} unique -> +{len(to_dup) * (args.oversample_factor - 1)} duplicated examples')
    test_stats = Counter()
    test_exs = load_examples_vi(test_vi, test_en, test_stats)
    log(f'  test examples: {len(test_exs)}  (skipped overlap: {test_stats["skipped_overlap"]})')

    log('Resolving entity pairs to KG nodes and computing BFS paths (cached per node-pair)...')
    train_path_cache, n_train_resolved = build_path_cache(train_exs, graph, term2node, en_term2cui)
    dev_path_cache, n_dev_resolved = build_path_cache(dev_exs, graph, term2node, en_term2cui)
    test_path_cache, n_test_resolved = build_path_cache(test_exs, graph, term2node, en_term2cui)
    n_train_found = sum(1 for v in train_path_cache.values() if v)
    n_test_found = sum(1 for v in test_path_cache.values() if v)
    log(f'  train: {n_train_resolved}/{len(train_exs)} pairs both-resolved, '
        f'{n_train_found}/{max(1,len(train_path_cache))} distinct pairs have a real path')
    log(f'  dev:   {n_dev_resolved}/{len(dev_exs)} pairs both-resolved')
    log(f'  test:  {n_test_resolved}/{len(test_exs)} pairs both-resolved, '
        f'{n_test_found}/{max(1,len(test_path_cache))} distinct pairs have a real path')

    log(f'  train/dev/test: {len(train_exs)}/{len(dev_exs)}/{len(test_exs)}  '
        f'(fixed {args.epochs}-epoch schedule; best-dev-F1 checkpoint tracked across epochs '
        f'and used for the primary reported test result, final-epoch also reported for comparison)')

    all_splits = [('train', train_exs), ('dev', dev_exs), ('test', test_exs)]
    if args.entity_kg == 'hard':
        ENT_KG_DIM = kg_dim
        for name, exs in all_splits:
            n_hit = 0
            for ex in exs:
                for k in ('1', '2'):
                    nid = ex.get(f'_n{k}')
                    nid = nid[4:] if nid and nid.startswith('cui:') else nid
                    v = node2vec.get(nid) if nid else None
                    ex[f'_kg{k}'] = (v.astype(np.float32), 1.0) if v is not None else None
                    n_hit += v is not None
            log(f'  entity_kg=hard {name}: {n_hit}/{2 * len(exs)} entities with an R-GCN embedding ({n_hit / max(1, 2 * len(exs)) * 100:.1f}%)')
    elif args.entity_kg == 'soft':
        tv = np.load(args.soft_kg_termvecs, allow_pickle=True)
        kgm = np.load(args.soft_kg_npz, allow_pickle=True)['matrix'].astype(np.float32)
        assert len(kgm) == len(tv['term_vecs_centered']), 'soft_kg_npz and soft_kg_termvecs have different term lists'
        ENT_KG_DIM = kgm.shape[1]
        enc_name = str(tv['encoder'][0])
        etok = AutoTokenizer.from_pretrained(enc_name)
        enc = AutoModel.from_pretrained(enc_name).to(device).eval()
        T = torch.from_numpy(tv['term_vecs_centered'].astype(np.float32)).to(device)
        mean_vec = torch.from_numpy(tv['mean_vec']).to(device)
        strings = sorted({ex[f'e{k}_vi'] for _, exs in all_splits for ex in exs for k in ('1', '2')})
        TOPK = 20
        best = {}
        with torch.no_grad():
            for i in range(0, len(strings), 256):
                b = strings[i:i + 256]
                t = etok(b, padding=True, truncation=True, max_length=32, return_tensors='pt').to(device)
                h = enc(**t).last_hidden_state
                m = t['attention_mask'].unsqueeze(-1).float()
                q = (h * m).sum(1) / m.sum(1).clamp(min=1e-9) - mean_vec
                q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                val, idx = (q @ T.T).topk(TOPK, dim=1)
                for s, rs, cs in zip(b, idx.tolist(), val.tolist()):
                    best[s] = list(zip(rs, cs))
        del enc, T
        torch.cuda.empty_cache()
        excl_fold = {}
        fold_of = {}
        if args.soft_kg_crossfit:
            nrm = lambda s: ' '.join(s.replace('_', ' ').lower().split())
            pre = set()
            for line in open(args.pre_ner_nodes, encoding='utf-8'):
                for t_ in json.loads(line).get('vi_terms') or []:
                    pre.add(nrm(t_))
            tr_lines = [json.loads(l) for l in open(train_vi, encoding='utf-8')]
            rng_f = random.Random(2026)
            fold_of = {i: rng_f.randrange(args.soft_kg_crossfit) for i in range(len(tr_lines))}
            occ = defaultdict(set)
            for i, r in enumerate(tr_lines):
                for e in r['entities']:
                    occ[nrm(e['vi_term'])].add(fold_of[i])
            terms_n = [nrm(str(t_)) for t_ in np.load(args.soft_kg_npz, allow_pickle=True)['terms']]
            for row, t_ in enumerate(terms_n):
                if t_ in occ and t_ not in pre and len(occ[t_]) == 1:
                    excl_fold[row] = next(iter(occ[t_]))
            log(f'  soft_kg_crossfit K={args.soft_kg_crossfit}: {len(excl_fold)} terms from the training data occur in one fold only (ignored for mentions of that fold)')
        n_fallback = 0
        for name, exs in all_splits:
            sc = []
            for ex in exs:
                f = fold_of.get(ex['sent_id']) if (args.soft_kg_crossfit and name != 'test') else None
                for k in ('1', '2'):
                    cands = best[ex[f'e{k}_vi']]
                    pick = next(((r, c) for r, c in cands if f is None or excl_fold.get(r) != f), None)
                    if pick is None:
                        n_fallback += 1
                        ex[f'_kg{k}'] = None
                        sc.append(0.0)
                        continue
                    r, c = pick
                    ex[f'_kg{k}'] = (kgm[r], max(0.0, c))
                    sc.append(max(0.0, c))
            log(f'  entity_kg=soft {name}: mean confidence {np.mean(sc):.4f}, share >= 0.95: {np.mean(np.array(sc) >= 0.95) * 100:.1f}%')
        if n_fallback:
            log(f'  entity_kg=soft: {n_fallback} mentions with both top-{TOPK} removed by cross-fitting -> no KG assignment')
    if args.clinical_rel_feature:
        deg = {k: len(v) for k, v in graph.items()}
        cache = {}
        for name, exs in all_splits:
            n_any = 0
            for ex in exs:
                key = (ex.get('_n1'), ex.get('_n2'))
                if key not in cache:
                    cache[key] = clinical_rel_vec(graph, key[0], key[1], deg)
                ex['_clin'] = cache[key]
                n_any += cache[key][:-1].any()
            log(f'  clinical_rel {name}: {n_any}/{len(exs)} pairs with a direct/two-hop clinical relation ({n_any / max(1, len(exs)) * 100:.1f}%)')
        clin_in = len(next(iter(cache.values())))
    else:
        clin_in = 0

    if args.kg_sentence != 'none':
        deg_s = {k: len(v) for k, v in graph.items()}
        meta = {}
        for line in open(KG_NODES, encoding='utf-8'):
            n = json.loads(line)
            nid = n['cui'] if n.get('cui') else n['id']
            nid = nid[4:] if nid.startswith('cui:') else nid
            nm = ((n.get('vi_terms') or [None])[0] or n.get('umls_pref_name') or nid).replace('_', ' ')
            meta[nid] = (nm, (n.get('semantic_types') or ['?'])[0])
        fact_cache = {}
        for name, exs in all_splits:
            c = Counter()
            for ex in exs:
                n1, n2 = ex.get('_n1'), ex.get('_n2')
                n1 = n1[4:] if n1 and n1.startswith('cui:') else n1
                n2 = n2[4:] if n2 and n2.startswith('cui:') else n2
                if (n1, n2) not in fact_cache:
                    fact_cache[(n1, n2)] = kg_pair_families(graph, n1, n2)
                facts = fact_cache[(n1, n2)]
                m1 = ' '.join(ex['tokens'][ex['e1_span'][0]:ex['e1_span'][1] + 1]) or ex['e1_vi']
                m2 = ' '.join(ex['tokens'][ex['e2_span'][0]:ex['e2_span'][1] + 1]) or ex['e2_vi']
                ex['_kgsent'] = build_kg_sentence(args.kg_sentence, m1, ex['e1_type'], m2, ex['e2_type'], n1, n2, facts, meta)
                c['with relation'] += bool(facts)
                c['both linked'] += bool(n1 and n2)
            log(f'  kg_sentence={args.kg_sentence} {name}: both linked {c['both linked'] / max(1, len(exs)) * 100:.1f}% | with clinical relation {c['with relation'] / max(1, len(exs)) * 100:.1f}%')
        for ex in [e for e in dev_exs if fact_cache.get((e.get('_n1'), e.get('_n2')))][:3]:
            log(f'    example: [{ex['e1_vi']}] / [{ex['e2_vi']}] -> {ex['_kgsent']}')

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model)
    special_tokens = [f'{pfx}-{et}]' for et in ENT_TYPES for pfx in ['[E1', '[/E1', '[E2', '[/E2']]
    if args.kg_sentence in ('rels', 'both'):
        special_tokens += ['[R]', '[/R]']
    tokenizer.add_tokens(special_tokens)

    typed = {}
    kge_in = 0
    if args.kge_rel_indicator:
        assert not args.typed_rel_feature, '--kge_rel_indicator shares the typed_rel channel, do not combine with --typed_rel_feature'
        kge_in = attach_kge_rel_indicator(args.kge_rel_indicator,
                                          [('train', train_exs), ('dev', dev_exs), ('test', test_exs)], log)
        typed = {'train': {}, 'dev': {}, 'test': {}}
    if args.typed_rel_feature:
        for name, exs in [('train', train_exs), ('dev', dev_exs), ('test', test_exs)]:
            typed[name] = build_typed_rel_cache(exs, graph)
            n_any = sum(1 for v in typed[name].values() if any(v))
            log(f'  typed_rel {name}: {n_any}/{max(1, len(typed[name]))} node pairs with a direct/two-hop relation')
    if args.kd_teacher:
        tps = [[json.loads(l) for l in open(f, encoding='utf-8')] for f in args.kd_teacher.split(',')]
        for T in tps:
            assert len(T) == len(train_exs), f'teacher has {len(T)} examples != train {len(train_exs)}'
        for i, ex in enumerate(train_exs):
            for T in tps:
                assert T[i]['gold'] == IDX2REL[ex['label']] and T[i]['e1'] == ex.get('e1_vi'), f'order mismatch at example {i}'
            ex['_kd'] = np.mean([T[i]['probs'] for T in tps], axis=0).astype(np.float32)
        log(f'  distillation: {len(tps)} teachers, alpha={args.kd_alpha}, T={args.kd_T}')
    train_ds = REDataset(train_exs, tokenizer, train_path_cache, node2vec, rel2idx, kg_dim, args.max_len, typed.get('train'))
    dev_ds   = REDataset(dev_exs,   tokenizer, dev_path_cache,   node2vec, rel2idx, kg_dim, args.max_len, typed.get('dev'))
    test_ds  = REDataset(test_exs,  tokenizer, test_path_cache,  node2vec, rel2idx, kg_dim, args.max_len, typed.get('test'))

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

    type_mask = build_type_mask()
    model = BertREPathGNN(args.bert_model, NUM_RELS, kg_dim, len(rel2idx), type_mask,
                           use_lexical_feat=args.lexical_features,
                           use_rel_type_feat=args.rel_type_feature,
                           use_kg_path=not args.disable_kg_path,
                           typed_rel_in=(3 * len(rel2idx) if args.typed_rel_feature else kge_in),
                           pooling=args.pooling, ent_kg_in=ENT_KG_DIM, clin_in=clin_in,
                           kg_rel_feat=args.kg_sentence in ('rels', 'both'),
                           kg_inject=args.kg_inject == 'mention').to(device)
    assert args.kg_inject == 'none' or ENT_KG_DIM, '--kg_inject mention requires --entity_kg hard/soft'
    model.encoder.resize_token_embeddings(len(tokenizer))
    if args.eval_only:
        model.load_state_dict(torch.load(args.eval_only, map_location=device))
        etp, etr, etf, ep_, el_, eb_ = evaluate(model, test_loader, device, return_preds=True)
        log(f'[eval_only {args.eval_only}] Test P={etp:.4f} R={etr:.4f} F1={etf:.4f}')
        dump_preds(args.dump_preds, test_exs, ep_, el_, eb_)
        log(f'  predictions -> {args.dump_preds}')
        if args.dump_train_preds:
            tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)
            _, _, ttf, tp_, tl_, tb_ = evaluate(model, tl, device, return_preds=True)
            log(f'[eval_only] Train F1={ttf:.4f}')
            dump_preds(args.dump_train_preds, train_exs, tp_, tl_, tb_)
            log(f'  training probabilities -> {args.dump_train_preds}')
        if args.dump_dev_preds:
            dtp, dtr, dtf, dp_, dl_, db_ = evaluate(model, dev_loader, device, return_preds=True)
            log(f'[eval_only] Dev P={dtp:.4f} R={dtr:.4f} F1={dtf:.4f}')
            dump_preds(args.dump_dev_preds, dev_exs, dp_, dl_, db_)
            log(f'  development predictions -> {args.dump_dev_preds}')
        return

    head_groups = [{'params': model.encoder.parameters(), 'lr': args.lr}]
    if model.path_encoder is not None:
        head_groups.append({'params': model.path_encoder.parameters(), 'lr': args.lr * 10})
    if model.typed_rel_proj is not None:
        head_groups.append({'params': model.typed_rel_proj.parameters(), 'lr': args.lr * 10})
    if model.ent_kg_proj is not None:
        head_groups.append({'params': model.ent_kg_proj.parameters(), 'lr': args.lr * 10})
    if model.clin_proj is not None:
        head_groups.append({'params': model.clin_proj.parameters(), 'lr': args.lr * 10})
    if model.kg_inject_proj is not None:
        head_groups.append({'params': list(model.kg_inject_proj.parameters()) + [model.kg_inject_gate], 'lr': args.lr * 10})
    if model.span_attn is not None:
        head_groups.append({'params': model.span_attn.parameters(), 'lr': args.lr * 10})
    if model.use_rel_type_feat:
        head_groups.append({'params': model.rel_type_emb.parameters(), 'lr': args.lr * 10})
    head_groups.append({'params': model.classifier.parameters(), 'lr': args.lr * 10})
    optimizer = torch.optim.AdamW(head_groups, weight_decay=1e-4)
    in_opt = {id(p) for g in optimizer.param_groups for p in g['params']}
    missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in in_opt]
    assert not missing, f'parameters missing from the optimizer: {missing}'

    label_counts = Counter(ex['label'] for ex in train_exs)
    n_total = len(train_exs)
    class_weights = torch.tensor(
        [(n_total / (NUM_RELS * label_counts.get(i, 1))) ** args.class_weight_power for i in range(NUM_RELS)],
        dtype=torch.float32, device=device)
    log(f'  class weights: { {IDX2REL[i]: round(w, 2) for i, w in enumerate(class_weights.tolist())} }')

    if args.focal_gamma > 0:
        def criterion(logits, target):
            logpt = torch.log_softmax(logits, dim=-1)
            logpt = logpt.gather(1, target.unsqueeze(1)).squeeze(1)
            pt = logpt.exp()
            alpha_t = class_weights[target]
            return (-alpha_t * (1 - pt) ** args.focal_gamma * logpt).mean()
        log(f'  loss: focal (gamma={args.focal_gamma}), alpha=class_weights')
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        log('  loss: plain class-weighted CrossEntropyLoss')

    final_ckpt = CKPT_DIR / f'{tag}_final.pt'
    best_ckpt  = CKPT_DIR / f'{tag}_best.pt'

    log(f'\n{"Epoch":>6} {"Loss":>9} {"Dev-P":>7} {"Dev-R":>7} {"Dev-F1":>8} {"Best":>8}')
    log('-' * 50)

    best_dev_f1 = -1.0
    best_epoch = 0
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
                batch['before_span'].tolist(),
                batch['between_span'].tolist(),
                batch['after_span'].tolist(),
                batch['path_rel_ids'].to(device),
                batch['path_vecs'].to(device),
                batch['path_mask'].to(device),
                batch['type_pair_id'].to(device),
                batch['lex_feat'].to(device),
                batch['typed_rel'].to(device),
                batch['ent_kg'].to(device),
                batch['ent_flag'].to(device),
                batch['clin'].to(device),
                batch['rel_span'].tolist(),
            )
            loss = criterion(logits, batch['label'].to(device))
            if args.kd_teacher:
                T = args.kd_T
                pt = batch['kd'].to(device)
                pt_T = torch.softmax(torch.log(pt.clamp_min(1e-8)) / T, -1) * (pt > 0)
                pt_T = pt_T / pt_T.sum(-1, keepdim=True).clamp_min(1e-12)
                lq = torch.log_softmax(logits / T, -1)
                kl = torch.where(pt_T > 0, pt_T * (torch.log(pt_T.clamp_min(1e-12)) - lq), torch.zeros_like(lq)).sum(-1).mean()
                loss = (1 - args.kd_alpha) * loss + args.kd_alpha * T * T * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        dp, dr, df = evaluate(model, dev_loader, device)
        marker = ''
        if df > best_dev_f1:
            best_dev_f1 = df
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt)
            marker = ' ***'
        log(f'{epoch:>6}  {avg_loss:>9.4f}  {dp:>7.4f}  {dr:>7.4f}  {df:>8.4f}  {best_dev_f1:>8.4f}{marker}')

    torch.save(model.state_dict(), final_ckpt)
    log(f'\nSaved final (epoch {args.epochs}) checkpoint. Evaluating on test (final epoch)...')
    tp, tr, tf = evaluate(model, test_loader, device)
    log(f'[{tag}] Test (final epoch)  P={tp:.4f}  R={tr:.4f}  F1={tf:.4f}')

    log(f'Loading best-dev checkpoint (epoch {best_epoch}, dev_f1={best_dev_f1:.4f}) for test evaluation...')
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    btp, btr, btf, bp_, bl_, bb_ = evaluate(model, test_loader, device, return_preds=True)
    log(f'[{tag}] Test (best-dev ckpt, epoch {best_epoch})  P={btp:.4f}  R={btr:.4f}  F1={btf:.4f}')
    if model.kg_inject_gate is not None:
        log(f'  KG deep injection gate (kg_inject_gate) after training = {model.kg_inject_gate.item():+.4f}')
    dump_preds(args.dump_preds or CKPT_DIR / f'{tag}_test_preds.jsonl', test_exs, bp_, bl_, bb_)

    result = {'tag': tag,
              'test_p': btp, 'test_r': btr, 'test_f1': btf,
              'test_p_final_epoch': tp, 'test_r_final_epoch': tr, 'test_f1_final_epoch': tf,
              'best_dev_f1': best_dev_f1, 'best_epoch': best_epoch,
              'seed': args.seed, 'dev_frac': args.dev_frac, 'dev_seed': args.dev_seed,
              'oversample_classes': args.oversample_classes, 'oversample_factor': args.oversample_factor,
              'bert_model': args.bert_model, 'fixed_epochs': args.epochs,
              'kg_emb': 'path_gnn_type_masked_attnpool', 'kg_dim': kg_dim, 'kg': args.kg_name,
              'nodes_path': str(KG_NODES), 'rgat_npz': str(KG_RGAT_NPZ),
              'rgat_npz2': str(KG_RGAT_NPZ2) if KG_RGAT_NPZ2 else None,
              'lexical_features': args.lexical_features, 'rel_type_feature': args.rel_type_feature,
              'focal_gamma': args.focal_gamma, 'disable_kg_path': args.disable_kg_path,
              'data': 'fixed_wseg',
              'edges_path': str(KG_EDGES), 'augment_path': args.augment_path, 'pip_symmetric': args.pip_symmetric, 'kge_rel_indicator': args.kge_rel_indicator,
              'deterministic': True, 'cmd': cmd,
              'bidir_bfs': args.bidir_bfs, 'bfs_max_visited': args.bfs_max_visited,
              'pooling': args.pooling, 'span_attn_trained': args.pooling == 'attn',
              'link_cui_only': args.link_cui_only, 'entity_kg': args.entity_kg,
              'soft_kg_npz': args.soft_kg_npz, 'soft_kg_termvecs': args.soft_kg_termvecs,
              'clinical_rel_feature': args.clinical_rel_feature, 'soft_kg_crossfit': args.soft_kg_crossfit,
              'kg_sentence': args.kg_sentence, 'kg_inject': args.kg_inject, 'class_weight_power': args.class_weight_power,
              'kd_teacher': args.kd_teacher, 'kd_alpha': args.kd_alpha, 'kd_T': args.kd_T,
              'kg_inject_gate': float(model.kg_inject_gate.item()) if model.kg_inject_gate is not None else None,
              'typed_rel_feature': args.typed_rel_feature, 'en_term_kg_fallback': args.en_term_kg_fallback,
              'train_vi': str(train_vi), 'test_vi': str(test_vi),
              'kg_files': {'nodes': file_stamp(KG_NODES), 'edges': file_stamp(KG_EDGES),
                           'npz': file_stamp(KG_RGAT_NPZ), 'npz2': file_stamp(KG_RGAT_NPZ2)}}
    with open(CKPT_DIR / f'{tag}_results.json', 'w') as f:
        json.dump(result, f, indent=2)
    log(f'Results saved → checkpoints_vi/{tag}_results.json')


if __name__ == '__main__':
    main()
