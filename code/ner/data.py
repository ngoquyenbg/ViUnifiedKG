"""Load NER data (word-segmented JSONL), convert between BIO and span labels, and attach auxiliary features, namely
the Vietnamese UMLS dictionary, graph features and KG node embeddings (exact and soft matching, with
cross-fitting).
"""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

import config as C
from umls_dependency import build_dependency_parents, MAX_PARENTS as MAX_DEP_PARENTS


def load_umls_vi(path=C.VI_SYNONYM):
    term2semtype = {}
    term2cui = {}
    cui2idx = {}
    max_len = 1
    for line in open(path, encoding='utf-8'):
        d = json.loads(line)
        sem_types = d.get('semantic_types', [])
        semtype_idx = (C.SEMTYPE2IDX.get(sem_types[0], C.NUM_SEM_TYPES - 1)
                       if sem_types else C.NUM_SEM_TYPES - 1)
        cui = d.get('cui', '')
        if cui and cui not in cui2idx:
            cui2idx[cui] = len(cui2idx) + 1
        cui_idx = cui2idx.get(cui, 0)
        for vi_list in [d.get('vi_terms_existing', []), d.get('vi_translate', [])]:
            if isinstance(vi_list, str):
                vi_list = [vi_list]
            for term in vi_list:
                if not term:
                    continue
                toks = term.lower().split()
                key = ' '.join(toks)
                term2semtype[key] = semtype_idx
                if cui_idx:
                    term2cui[key] = cui_idx
                max_len = max(max_len, len(toks))
    return term2semtype, max_len, term2cui, len(cui2idx), cui2idx


def _gazetteer_phrase(words, i, span):
    return ' '.join(w.lower().replace('_', ' ') for w in words[i:i + span])


def _match_pos(offset, span):
    if span == 1:
        return 4
    return 1 if offset == 0 else (3 if offset == span - 1 else 2)


def span_surface_form(words, i, j):
    return ' '.join(words[i:j + 1]).replace('_', ' ')


def collect_train_forms(dataset):
    from train import extract_spans

    forms = set()
    for rec in load_split(C.DATASETS[dataset]['train']):
        for (i, j, _t) in extract_spans(rec['bio']):
            forms.add(span_surface_form(rec['words'], i, j))
    return forms


def umls_features(words, term2semtype, term2cui, max_term_len, vi_sim_index=None):
    n = len(words)
    semtype_feats = [C.NUM_SEM_TYPES - 1] * n
    cui_feats     = [0] * n
    i = 0
    while i < n:
        matched = False
        for span in range(min(max_term_len, n - i), 0, -1):
            phrase = _gazetteer_phrase(words, i, span)
            if phrase in term2semtype:
                for j in range(i, i + span):
                    semtype_feats[j] = term2semtype[phrase]
                    cui_feats[j]     = term2cui.get(phrase, 0)
                i += span
                matched = True
                break
        if not matched and vi_sim_index is not None:
            for span in range(min(4, n - i), 0, -1):
                phrase = _gazetteer_phrase(words, i, span)
                st, ci = vi_sim_index.lookup(phrase)
                if ci > 0:
                    for j in range(i, i + span):
                        semtype_feats[j] = st
                        cui_feats[j]     = ci
                    i += span
                    matched = True
                    break
        if not matched:
            i += 1
    return semtype_feats, cui_feats


def bio_to_boundary_and_types(bio_labels):
    n = len(bio_labels)
    boundary_seq = ['OUT'] * n
    span_starts, span_ends, span_types = [], [], []
    i = 0
    while i < n:
        lbl = bio_labels[i]
        if lbl.startswith('B-'):
            etype    = lbl[2:]
            type_idx = C.STYPE2IDX.get(etype, 0)
            j = i + 1
            while j < n and bio_labels[j] == f'I-{etype}':
                j += 1
            if j == i + 1:
                boundary_seq[i] = 'EMIT'
                span_starts.append(i)
                span_ends.append(i)
                span_types.append(type_idx)
            else:
                for k in range(i, j - 1):
                    boundary_seq[k] = 'SH'
                boundary_seq[j - 1] = 'RE'
                span_starts.append(i)
                span_ends.append(j - 1)
                span_types.append(type_idx)
            i = j
        else:
            boundary_seq[i] = 'OUT'
            i += 1
    return boundary_seq, span_starts, span_ends, span_types


def boundary_and_types_to_bio(boundary_seq, span_type_map):
    n = len(boundary_seq)
    bio = ['O'] * n
    stack_start = None
    for i, action in enumerate(boundary_seq):
        if action == 'OUT':
            stack_start = None
        elif action == 'SH':
            if stack_start is None:
                stack_start = i
        elif action == 'RE':
            etype = span_type_map.get(i, 'Problem')
            start = stack_start if stack_start is not None else i
            bio[start] = f'B-{etype}'
            for j in range(start + 1, i + 1):
                bio[j] = f'I-{etype}'
            stack_start = None
        elif action == 'EMIT':
            bio[i] = f'B-{span_type_map.get(i, "Problem")}'
            stack_start = None
    return bio


def bio_to_transitions(bio_labels):
    n = len(bio_labels)
    transitions = ['OUT'] * n
    i = 0
    while i < n:
        lbl = bio_labels[i]
        if lbl.startswith('B-'):
            etype = lbl[2:]
            j = i + 1
            while j < n and bio_labels[j] == f'I-{etype}':
                j += 1
            if j == i + 1:
                transitions[i] = f'EMIT-{etype}'
            else:
                for k in range(i, j - 1):
                    transitions[k] = 'SH'
                transitions[j - 1] = f'RE-{etype}'
            i = j
        else:
            transitions[i] = 'OUT'
            i += 1
    return transitions


def transitions_to_bio(transitions):
    bio = ['O'] * len(transitions)
    stack_start = None
    for i, action in enumerate(transitions):
        if action == 'OUT':
            stack_start = None
        elif action == 'SH':
            if stack_start is None:
                stack_start = i
        elif action.startswith('RE-'):
            etype = action[3:]
            start = stack_start if stack_start is not None else i
            bio[start] = f'B-{etype}'
            for j in range(start + 1, i + 1):
                bio[j] = f'I-{etype}'
            stack_start = None
        elif action.startswith('EMIT-'):
            etype = action[5:]
            bio[i] = f'B-{etype}'
            stack_start = None
    return bio


def _entities_to_bio(words, entities, label_map=None):
    n = len(words)
    bio = ['O'] * n
    cand = []
    for ent in entities:
        s   = ent.get('vi_start_token_idx', -1)
        e   = ent.get('vi_end_token_idx', -1)
        raw = ent.get('label', '')
        lbl = raw if label_map is None else label_map.get(raw)
        if not lbl or s < 0 or s >= n:
            continue
        cand.append((s, min(e, n - 1), lbl))

    cand.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    for s, e, lbl in cand:
        if any(bio[j] != 'O' for j in range(s, e + 1)):
            continue
        bio[s] = f'B-{lbl}'
        for j in range(s + 1, e + 1):
            bio[j] = f'I-{lbl}'
    return bio


_pos_cache = None


def _load_pos_cache():
    global _pos_cache
    if _pos_cache is None:
        _pos_cache = {}
        if Path(C.POS_CACHE).exists():
            for line in open(C.POS_CACHE, encoding='utf-8'):
                d = json.loads(line)
                _pos_cache[d['vi_sentence_str']] = d['pos_tags']
    return _pos_cache


def load_split(path, label_map=None, use_pos=False):
    pos_cache = _load_pos_cache() if use_pos else None
    records = []
    for line in open(path, encoding='utf-8'):
        d = json.loads(line)
        words = d["vi_sentence_str"].lower().split()
        bio = _entities_to_bio(words, d.get('entities', []), label_map)
        transitions = bio_to_transitions(bio)
        rec = {'words': words, 'bio': bio, 'transitions': transitions}
        if use_pos:
            pos_tags = pos_cache.get(d['vi_sentence_str'])
            if pos_tags is None or len(pos_tags) != len(words):
                pos_tags = ['X'] * len(words)
            rec['pos_feat'] = [C.POS2IDX.get(t, 0) for t in pos_tags]
        records.append(rec)
    return records


def attach_umls_features(records, term2semtype, max_term_len,
                         term2cui, vi_sim_index=None):
    if vi_sim_index is None:
        for rec in records:
            sf, cf = umls_features(rec['words'], term2semtype, term2cui,
                                   max_term_len, vi_sim_index=None)
            rec['semtype_feat'] = sf
            rec['cui_feat']     = cf
        return

    EXACT_CAP = min(max_term_len, 10)
    unique_phrases = set()
    for rec in records:
        words = rec['words']
        n = len(words)
        lwords = [w.lower().replace('_', ' ') for w in words]
        i = 0
        while i < n:
            matched = False
            for span in range(min(max_term_len, n - i), 0, -1):
                phrase = ' '.join(lwords[i:i + span])
                if phrase in term2semtype:
                    i += span
                    matched = True
                    break
            if not matched:
                for span in range(min(4, n - i), 0, -1):
                    unique_phrases.add(' '.join(lwords[i:i + span]))
                i += 1

    phrase_list   = list(unique_phrases)
    sim_results   = vi_sim_index.batch_lookup(phrase_list)
    sim_cache     = {p: r for p, r in zip(phrase_list, sim_results)}

    default_st = C.NUM_SEM_TYPES - 1
    for rec in records:
        words = rec['words']
        n = len(words)
        semtype_feats = [default_st] * n
        cui_feats     = [0] * n
        i = 0
        while i < n:
            matched = False
            for span in range(min(max_term_len, n - i), 0, -1):
                phrase = _gazetteer_phrase(words, i, span)
                if phrase in term2semtype:
                    for j in range(i, i + span):
                        semtype_feats[j] = term2semtype[phrase]
                        cui_feats[j]     = term2cui.get(phrase, 0)
                    i += span
                    matched = True
                    break
            if not matched:
                for span in range(min(4, n - i), 0, -1):
                    phrase = _gazetteer_phrase(words, i, span)
                    st, ci = sim_cache.get(phrase, (default_st, 0))
                    if ci > 0:
                        for j in range(i, i + span):
                            semtype_feats[j] = st
                            cui_feats[j]     = ci
                        i += span
                        matched = True
                        break
            if not matched:
                i += 1
        rec['semtype_feat'] = semtype_feats
        rec['cui_feat']     = cui_feats


def load_n2c2_vi(path):
    if not Path(path).exists():
        return []
    return load_split(path)


def build_cui2term(graph_dir):
    import json
    cui2term = {}
    jsonl_path = Path(graph_dir) / 'nodes.jsonl'
    if not jsonl_path.exists():
        return cui2term
    with open(jsonl_path, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            cui = (d.get('cui') or '').strip()
            if not cui or cui in cui2term:
                continue
            for t in (d.get('vi_terms') or []):
                t = t.strip().lower()
                if t:
                    cui2term[cui] = t
                    break
    return cui2term


GRAPH_NODE_MAP = {
    'Disease': 1, 'Finding': 1, 'Pathogen': 1,
    'Drug': 2, 'TherapeuticProcedure': 2,
    'DiagnosticTest': 3,
}
NUM_GRAPH_TYPES = 4


def load_graph_gazetteer(graph_dir):
    import re
    term2gtype = {}
    max_len = 1

    jsonl_path = Path(graph_dir) / 'nodes.jsonl'
    csv_path   = Path(graph_dir) / 'nodes.csv'

    def _index(nid, entity_types, vi_terms):
        nonlocal max_len
        if not nid or not re.match(r'^(cui:|vi:)', nid):
            return
        primary_type = entity_types[0] if entity_types else ''
        gtype = GRAPH_NODE_MAP.get(primary_type, 0)
        if gtype == 0:
            return
        for term in vi_terms:
            term = term.strip().lower()
            if term:
                term2gtype[term] = gtype
                max_len = max(max_len, len(term.split()))

    if jsonl_path.exists():
        import json
        with open(jsonl_path, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                _index(d.get('id', '').strip(),
                       d.get('entity_types', []) or [],
                       d.get('vi_terms', []) or [])
    else:
        import csv
        with open(csv_path, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                raw_types = row.get('entity_types', row.get('type', ''))
                raw_vi    = row.get('aliases_vi', '')
                _index(row.get('id', '').strip(),
                       [t.strip() for t in raw_types.split('|') if t.strip()],
                       [t for t in raw_vi.split('|')] if raw_vi else [])

    return term2gtype, max_len


def attach_graph_features(records, term2gtype, max_gterm_len,
                          vi_sim_index=None, cui2term=None):
    if vi_sim_index is None or not cui2term:
        for rec in records:
            words = rec['words']
            n = len(words)
            gfeat = [0] * n
            i = 0
            while i < n:
                matched = False
                for span in range(min(max_gterm_len, n - i), 0, -1):
                    phrase = _gazetteer_phrase(words, i, span)
                    if phrase in term2gtype:
                        for j in range(i, i + span):
                            gfeat[j] = term2gtype[phrase]
                        i += span
                        matched = True
                        break
                if not matched:
                    i += 1
            rec['graph_feat'] = gfeat
        return

    unique_phrases = set()
    for rec in records:
        words = rec['words']
        n = len(words)
        i = 0
        while i < n:
            matched = False
            for span in range(min(max_gterm_len, n - i), 0, -1):
                phrase = _gazetteer_phrase(words, i, span)
                if phrase in term2gtype:
                    i += span
                    matched = True
                    break
            if not matched:
                for span in range(min(4, n - i), 0, -1):
                    unique_phrases.add(_gazetteer_phrase(words, i, span))
                i += 1

    phrase_list = list(unique_phrases)
    cui_results  = vi_sim_index.batch_lookup_cui(phrase_list)
    sim_cache    = {}
    for p, cui in zip(phrase_list, cui_results):
        term = cui2term.get(cui) if cui else None
        sim_cache[p] = term2gtype.get(term, 0) if term else 0

    for rec in records:
        words = rec['words']
        n = len(words)
        gfeat = [0] * n
        i = 0
        while i < n:
            matched = False
            for span in range(min(max_gterm_len, n - i), 0, -1):
                phrase = _gazetteer_phrase(words, i, span)
                if phrase in term2gtype:
                    for j in range(i, i + span):
                        gfeat[j] = term2gtype[phrase]
                    i += span
                    matched = True
                    break
            if not matched:
                for span in range(min(4, n - i), 0, -1):
                    phrase = _gazetteer_phrase(words, i, span)
                    gt = sim_cache.get(phrase, 0)
                    if gt > 0:
                        for j in range(i, i + span):
                            gfeat[j] = gt
                        i += span
                        matched = True
                        break
            if not matched:
                i += 1
        rec['graph_feat'] = gfeat


import numpy as np

def fill_kg_soft_match(records, term_vecs_npz, gpu=0, batch_size=256, max_len=32, excl=None, folds=None,
                       min_score=None):
    import torch
    _qkey = lambda w: ' '.join(w.lower().replace('_', ' ').split())
    from transformers import AutoModel, AutoTokenizer

    device = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
    cache = np.load(term_vecs_npz, allow_pickle=True)
    term_vecs = torch.from_numpy(cache['term_vecs_centered'].astype(np.float32)).to(device)
    mean_vec = torch.from_numpy(cache['mean_vec']).to(device)
    encoder_name = str(cache['encoder'][0])

    tok = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModel.from_pretrained(encoder_name).to(device).eval()

    todo = []
    uniq_words = {}
    for ri, rec in enumerate(records):
        feat = rec.get('kg_term_id_feat')
        if feat is None:
            continue
        for wi, tid in enumerate(feat):
            if tid == 0:
                w = rec['words'][wi]
                todo.append((ri, wi, w))
                uniq_words.setdefault(_qkey(w), len(uniq_words))

    if not todo:
        return

    words_list = list(uniq_words.keys())
    print(f'  [soft-match] {len(todo):,} vi tri ID=0, {len(words_list):,} tu duy nhat can tra cuu dense',
         flush=True)

    q_vecs = []
    with torch.no_grad():
        for i in range(0, len(words_list), batch_size):
            batch = words_list[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len,
                      return_tensors='pt').to(device)
            out = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            v = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            q_vecs.append(v)
    q_vecs = torch.cat(q_vecs, dim=0)
    q_centered = q_vecs - mean_vec
    q_norm = q_centered.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    q_n = q_centered / q_norm

    if excl:
        TOPK = 20
        cand = {}
        CH = 512
        for i in range(0, q_n.shape[0], CH):
            val, idx = (q_n[i:i + CH] @ term_vecs.T).topk(TOPK, dim=1)
            for r, (vs, ix) in enumerate(zip(val.cpu().tolist(), idx.cpu().tolist())):
                cand[i + r] = list(zip(ix, vs))
        n_none = 0
        for ri, wi, w in todo:
            rec = records[ri]
            f = folds[ri] if folds is not None else None
            pick = next(((row, s) for row, s in cand[uniq_words[_qkey(w)]]
                         if f is None or excl.get(row + 1) != f), None)
            if pick is None or (min_score is not None and pick[1] < min_score):
                n_none += 1
                continue
            rec['kg_term_id_feat'][wi] = pick[0] + 1
            rec['kg_score_feat'][wi] = max(0.0, pick[1])
        sc = [records[ri]['kg_score_feat'][wi] for ri, wi, _ in todo]
        print(f'  [soft-match, cross-fitting] da gan {len(todo) - n_none:,}/{len(todo):,} vi tri '
              f'(score TB={sum(sc)/max(len(sc),1):.4f})', flush=True)
        return

    best_row = torch.zeros(len(words_list), dtype=torch.long)
    best_score = torch.zeros(len(words_list), dtype=torch.float32)
    CH = 512
    for i in range(0, q_n.shape[0], CH):
        sims = q_n[i:i + CH] @ term_vecs.T
        val, idx = sims.max(dim=1)
        best_row[i:i + CH] = idx.cpu()
        best_score[i:i + CH] = val.cpu()

    word2row = {w: int(best_row[r]) for w, r in uniq_words.items()}
    word2score = {w: max(0.0, float(best_score[r])) for w, r in uniq_words.items()}

    n_below = 0
    for ri, wi, w in todo:
        rec = records[ri]
        if min_score is not None and float(best_score[uniq_words[_qkey(w)]]) < min_score:
            n_below += 1
            continue
        rec['kg_term_id_feat'][wi] = word2row[_qkey(w)] + 1
        rec['kg_score_feat'][wi] = word2score[_qkey(w)]

    n_filled = sum(1 for _, _, w in todo if word2score[_qkey(w)] > 0)
    print(f'  [soft-match] da gan {len(todo):,} vi tri (score trung binh='
         f'{sum(word2score.values())/max(len(word2score),1):.4f})', flush=True)
    if min_score is not None:
        print(f'  [soft-match] nguong {min_score}: bo {n_below:,}/{len(todo):,} vi tri duoi nguong', flush=True)


def load_kg_embeddings(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    terms  = data['terms']
    matrix = data['matrix']
    if 'term2row' in data.files:
        rows = data['term2row']
        term2idx = {t: int(r) + 1 for t, r in zip(terms, rows)}
    else:
        term2idx = {t: i + 1 for i, t in enumerate(terms)}
    return term2idx, matrix, matrix.shape[1]


def attach_kg_emb_features(records, term2idx, max_term_len,
                           vi_sim_index=None, cui2term=None, excl=None, folds=None):
    if vi_sim_index is None or not cui2term:
        for ri, rec in enumerate(records):
            words = rec['words']
            n = len(words)
            kgfeat = [0] * n
            kgpos = [0] * n
            kgscore = [1.0] * n
            f = folds[ri] if folds is not None else None
            i = 0
            while i < n:
                matched = False
                for span in range(min(max_term_len, n - i), 0, -1):
                    phrase = _gazetteer_phrase(words, i, span)
                    if phrase in term2idx and not (excl and f is not None and excl.get(term2idx[phrase]) == f):
                        term_id = term2idx[phrase]
                        for j in range(i, i + span):
                            kgfeat[j] = term_id
                            kgpos[j] = _match_pos(j - i, span)
                        i += span
                        matched = True
                        break
                if not matched:
                    i += 1
            rec['kg_term_id_feat'] = kgfeat
            rec['kg_pos_feat'] = kgpos
            rec['kg_score_feat'] = kgscore
        return

    unique_phrases = set()
    for rec in records:
        words = rec['words']
        n = len(words)
        i = 0
        while i < n:
            matched = False
            for span in range(min(max_term_len, n - i), 0, -1):
                phrase = _gazetteer_phrase(words, i, span)
                if phrase in term2idx:
                    i += span
                    matched = True
                    break
            if not matched:
                for span in range(min(4, n - i), 0, -1):
                    unique_phrases.add(_gazetteer_phrase(words, i, span))
                i += 1

    phrase_list = list(unique_phrases)
    cui_results  = vi_sim_index.batch_lookup_cui(phrase_list)
    sim_cache    = {}
    for p, cui in zip(phrase_list, cui_results):
        term = cui2term.get(cui) if cui else None
        sim_cache[p] = term2idx.get(term, 0) if term else 0

    for rec in records:
        words = rec['words']
        n = len(words)
        kgfeat = [0] * n
        kgpos = [0] * n
        i = 0
        while i < n:
            matched = False
            for span in range(min(max_term_len, n - i), 0, -1):
                phrase = _gazetteer_phrase(words, i, span)
                if phrase in term2idx:
                    term_id = term2idx[phrase]
                    for j in range(i, i + span):
                        kgfeat[j] = term_id
                        kgpos[j] = _match_pos(j - i, span)
                    i += span
                    matched = True
                    break
            if not matched:
                for span in range(min(4, n - i), 0, -1):
                    phrase = _gazetteer_phrase(words, i, span)
                    tid = sim_cache.get(phrase, 0)
                    if tid > 0:
                        for j in range(i, i + span):
                            kgfeat[j] = tid
                            kgpos[j] = _match_pos(j - i, span)
                        i += span
                        matched = True
                        break
            if not matched:
                i += 1
        rec['kg_term_id_feat'] = kgfeat
        rec['kg_pos_feat'] = kgpos


def load_span_kg_cache(path):
    z = np.load(path, allow_pickle=True)
    forms = [str(f) for f in z['forms']]
    return {
        'form2idx': {f: k for k, f in enumerate(forms)},
        'kg_id': z['kg_id'],
        'match_type': z['match_type'],
        'semtype_ids': z['semtype_ids'],
        'semtype_vocab': [str(s) for s in z['semtype_vocab']],
    }


def attach_span_kg_features(records, cache, max_span_len, maximal_only=False):
    form2idx = cache['form2idx']
    row_src, mt_src, sty_src = (cache['kg_id'], cache['match_type'],
                                cache['semtype_ids'])
    n_sty = sty_src.shape[1] if sty_src.size else 4

    for rec in records:
        words = rec['words']
        n = min(len(words), C.MAX_WORDS)
        row = np.zeros((C.MAX_WORDS, max_span_len), dtype=np.int64)
        match = np.zeros((C.MAX_WORDS, max_span_len), dtype=np.int64)
        sem = np.zeros((C.MAX_WORDS, max_span_len, n_sty), dtype=np.int64)

        hits = []
        for i in range(n):
            for l in range(min(max_span_len, n - i)):
                k = form2idx.get(span_surface_form(words, i, i + l))
                if k is None or mt_src[k] == 0:
                    continue
                row[i, l] = int(row_src[k])
                match[i, l] = int(mt_src[k])
                ids = sty_src[k]
                sem[i, l] = np.where(ids >= 0, ids + 1, 0)
                hits.append((i, i + l))

        if maximal_only:
            hitset = set(hits)
            for (a, b) in hits:
                if any(c <= a and b <= d and (c, d) != (a, b) for (c, d) in hitset):
                    row[a, b - a] = 0
                    match[a, b - a] = 0
                    sem[a, b - a] = 0

        rec['span_kg'] = (row, match, sem)


def attach_gaz_span_features(records, term2gtype, max_gterm_len, max_span_len=12):
    for rec in records:
        words = rec['words']
        n = len(words)
        spans = []
        for i in range(n):
            for span in range(1, min(max_span_len, max_gterm_len, n - i) + 1):
                phrase = _gazetteer_phrase(words, i, span)
                if phrase in term2gtype:
                    spans.append((i, i + span - 1, term2gtype[phrase]))
        rec['gaz_spans'] = spans


def build_trigger_lexicon(records, min_freq=5, min_prob=0.5):
    from collections import Counter, defaultdict
    begin_cnt = Counter()
    total_cnt = Counter()
    begin_type = defaultdict(Counter)
    for rec in records:
        for w, lbl in zip(rec['words'], rec['bio']):
            wl = w.lower()
            total_cnt[wl] += 1
            if lbl.startswith('B-'):
                begin_cnt[wl] += 1
                begin_type[wl][lbl[2:]] += 1
    lexicon = {}
    for w, tot in total_cnt.items():
        if tot >= min_freq and begin_cnt[w] / tot >= min_prob:
            lexicon[w] = begin_type[w].most_common(1)[0][0]
    return lexicon


def attach_trigger_features(records, lexicon, type2idx):
    for rec in records:
        feat = []
        for w in rec['words']:
            t = lexicon.get(w.lower())
            feat.append(type2idx.get(t, 0) if t else 0)
        rec['trigger_feat'] = feat


class NERDataset(Dataset):
    def __init__(self, records, tokenizer, term2semtype, max_term_len,
                 term2cui=None, max_len=C.MAX_SEQ_LEN, vi_sim_index=None,
                 bio2idx=None, kg_dim=0, use_dep=False, use_span_kg=False):
        self.records      = records
        self.tokenizer    = tokenizer
        self.term2semtype = term2semtype
        self.max_term_len = max_term_len
        self.term2cui     = term2cui or {}
        self.max_len      = max_len
        self.vi_sim_index = vi_sim_index
        self.bio2idx      = bio2idx if bio2idx is not None else C.BIO2IDX
        self.kg_dim       = kg_dim
        self.use_dep      = use_dep
        self.use_span_kg  = use_span_kg
        self.word_pos_start = 0 if getattr(tokenizer, 'cls_token', None) is None else 1

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec   = self.records[idx]
        words = rec['words']
        bio   = rec['bio']
        trans = rec['transitions']

        if 'semtype_feat' in rec:
            semtype_feat = rec['semtype_feat']
            cui_feat     = rec['cui_feat']
        else:
            semtype_feat, cui_feat = umls_features(
                words, self.term2semtype, self.term2cui, self.max_term_len,
                vi_sim_index=self.vi_sim_index)

        enc = self.tokenizer(
            words + rec['kg_text'] if 'kg_text' in rec else words,
            is_split_into_words=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        input_ids      = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        token_type_ids = enc.get('token_type_ids',
                                 torch.zeros_like(input_ids)).squeeze(0)
        L = input_ids.size(0)

        word_bpe_spans = []
        pos = self.word_pos_start
        for word in words:
            toks = self.tokenizer.tokenize(word)
            if not toks or pos >= self.max_len - 1:
                word_bpe_spans.append(None)
                continue
            end = min(pos + len(toks), self.max_len - 1)
            word_bpe_spans.append((pos, end))
            pos = end

        graph_feat     = rec.get('graph_feat',       [0] * len(words))
        pos_feat       = rec.get('pos_feat',         [0] * len(words))
        trigger_feat   = rec.get('trigger_feat',     [0] * len(words))
        kg_term_id_feat = rec.get('kg_term_id_feat', None)
        kg_pos_feat     = rec.get('kg_pos_feat', None)
        kg_score_feat   = rec.get('kg_score_feat', None)

        bio_ids        = torch.zeros(L, dtype=torch.long)
        trans_ids      = torch.zeros(L, dtype=torch.long)
        umls_ids       = torch.full((L,), C.NUM_SEM_TYPES - 1, dtype=torch.long)
        cui_ids        = torch.zeros(L, dtype=torch.long)
        graph_type_ids = torch.zeros(L, dtype=torch.long)
        pos_ids        = torch.zeros(L, dtype=torch.long)
        trigger_ids    = torch.zeros(L, dtype=torch.long)
        word_start     = torch.zeros(L, dtype=torch.bool)
        if self.kg_dim > 0:
            kg_term_id = torch.zeros(L, dtype=torch.long)
            kg_pos_id  = torch.zeros(L, dtype=torch.long)
            kg_score   = torch.ones(L, dtype=torch.float32)
        else:
            kg_term_id = kg_pos_id = kg_score = None

        if self.use_dep:
            dep_parents_by_word = build_dependency_parents(semtype_feat)
            dep_parent_bpe  = torch.zeros(L, MAX_DEP_PARENTS, dtype=torch.long)
            dep_parent_mask = torch.zeros(L, MAX_DEP_PARENTS, dtype=torch.bool)
        else:
            dep_parent_bpe = dep_parent_mask = None

        for wi, span in enumerate(word_bpe_spans):
            if span is None or wi >= len(bio):
                continue
            bpe_start, bpe_end = span
            word_bio    = bio[wi]
            word_trans  = trans[wi]
            word_umls   = semtype_feat[wi]
            word_cui    = cui_feat[wi]
            word_gtype  = graph_feat[wi] if wi < len(graph_feat) else 0
            word_pos    = pos_feat[wi] if wi < len(pos_feat) else 0
            word_trig   = trigger_feat[wi] if wi < len(trigger_feat) else 0

            bio_ids[bpe_start]        = self.bio2idx.get(word_bio, 0)
            trans_ids[bpe_start]      = C.TRANS2IDX.get(word_trans, 0)
            umls_ids[bpe_start]       = word_umls
            cui_ids[bpe_start]        = word_cui
            graph_type_ids[bpe_start] = word_gtype
            pos_ids[bpe_start]        = word_pos
            trigger_ids[bpe_start]    = word_trig
            word_start[bpe_start]     = True

            if kg_term_id is not None and kg_term_id_feat is not None and wi < len(kg_term_id_feat):
                kg_term_id[bpe_start] = kg_term_id_feat[wi]
                if kg_pos_feat is not None and wi < len(kg_pos_feat):
                    kg_pos_id[bpe_start] = kg_pos_feat[wi]
                if kg_score_feat is not None and wi < len(kg_score_feat):
                    kg_score[bpe_start] = kg_score_feat[wi]

            if self.use_dep and wi < len(dep_parents_by_word):
                for k, parent_wi in enumerate(dep_parents_by_word[wi][:MAX_DEP_PARENTS]):
                    parent_span = (word_bpe_spans[parent_wi]
                                    if parent_wi < len(word_bpe_spans) else None)
                    if parent_span is None:
                        continue
                    dep_parent_bpe[bpe_start, k]  = parent_span[0]
                    dep_parent_mask[bpe_start, k] = True

            if bpe_end > bpe_start + 1:
                if word_bio.startswith(('B-', 'I-')):
                    cont_bio = self.bio2idx.get('I-' + word_bio.split('-', 1)[1], 0)
                else:
                    cont_bio = 0
                for j in range(bpe_start + 1, bpe_end):
                    bio_ids[j]        = cont_bio
                    umls_ids[j]       = word_umls
                    cui_ids[j]        = word_cui
                    graph_type_ids[j] = word_gtype
                    pos_ids[j]        = word_pos
                    trigger_ids[j]    = word_trig
                    if kg_term_id is not None and kg_term_id_feat is not None and wi < len(kg_term_id_feat):
                        kg_term_id[j] = kg_term_id_feat[wi]
                        if kg_pos_feat is not None and wi < len(kg_pos_feat):
                            kg_pos_id[j] = kg_pos_feat[wi]
                        if kg_score_feat is not None and wi < len(kg_score_feat):
                            kg_score[j] = kg_score_feat[wi]
                    if self.use_dep:
                        dep_parent_bpe[j]  = dep_parent_bpe[bpe_start]
                        dep_parent_mask[j] = dep_parent_mask[bpe_start]

        word_trans_ids = torch.full((C.MAX_WORDS,), -100, dtype=torch.long)
        word_umls_ids  = torch.full((C.MAX_WORDS,), C.NUM_SEM_TYPES - 1, dtype=torch.long)
        word_cui_ids   = torch.zeros(C.MAX_WORDS, dtype=torch.long)
        w_idx = 0
        for wi, span in enumerate(word_bpe_spans):
            if span is None or wi >= len(trans) or w_idx >= C.MAX_WORDS:
                continue
            word_trans_ids[w_idx] = C.TRANS2IDX.get(trans[wi], 0)
            word_umls_ids[w_idx]  = semtype_feat[wi]
            word_cui_ids[w_idx]   = cui_feat[wi]
            w_idx += 1
        word_length = torch.tensor(w_idx, dtype=torch.long)

        out = {
            'input_ids':       input_ids,
            'attention_mask':  attention_mask,
            'token_type_ids':  token_type_ids,
            'bio_labels':      bio_ids,
            'trans_labels':    trans_ids,
            'umls_ids':        umls_ids,
            'cui_ids':         cui_ids,
            'graph_type_ids':  graph_type_ids,
            'pos_ids':         pos_ids,
            'trigger_ids':     trigger_ids,
            'word_start':      word_start,
            'word_trans_ids':  word_trans_ids,
            'word_umls_ids':   word_umls_ids,
            'word_cui_ids':    word_cui_ids,
            'word_length':     word_length,
        }
        if kg_term_id is not None:
            out['kg_term_id'] = kg_term_id
            out['kg_pos_id']  = kg_pos_id
            out['kg_score']   = kg_score
        if self.use_dep:
            out['dep_parent_bpe']  = dep_parent_bpe
            out['dep_parent_mask'] = dep_parent_mask
        if self.use_span_kg and 'span_kg' in rec:
            row, match, sem = rec['span_kg']
            out['span_kg_row'] = torch.from_numpy(row)
            out['span_kg_match'] = torch.from_numpy(match)
            out['span_kg_semtype'] = torch.from_numpy(sem)
        return out


def collate_fn(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


class NERDataset2Stage(Dataset):

    def __init__(self, records, tokenizer, term2semtype, max_term_len,
                 term2cui=None, max_len=C.MAX_SEQ_LEN, vi_sim_index=None):
        self.records      = records
        self.tokenizer    = tokenizer
        self.term2semtype = term2semtype
        self.max_term_len = max_term_len
        self.term2cui     = term2cui or {}
        self.max_len      = max_len
        self.vi_sim_index = vi_sim_index
        self.word_pos_start = 0 if getattr(tokenizer, 'cls_token', None) is None else 1

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec   = self.records[idx]
        words = rec['words']
        bio   = rec['bio']

        boundary_seq, span_starts_l, span_ends_l, span_types_l = \
            bio_to_boundary_and_types(bio)

        if 'semtype_feat' in rec:
            semtype_feat = rec['semtype_feat']
            cui_feat     = rec['cui_feat']
        else:
            semtype_feat, cui_feat = umls_features(
                words, self.term2semtype, self.term2cui, self.max_term_len,
                vi_sim_index=self.vi_sim_index)

        enc = self.tokenizer(
            words,
            is_split_into_words=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        input_ids      = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        token_type_ids = enc.get('token_type_ids',
                                 torch.zeros_like(input_ids)).squeeze(0)
        L = input_ids.size(0)

        word_bpe_spans = []
        pos = self.word_pos_start
        for word in words:
            toks = self.tokenizer.tokenize(word)
            if not toks or pos >= self.max_len - 1:
                word_bpe_spans.append(None)
                continue
            end = min(pos + len(toks), self.max_len - 1)
            word_bpe_spans.append((pos, end))
            pos = end

        umls_ids = torch.full((L,), C.NUM_SEM_TYPES - 1, dtype=torch.long)
        cui_ids  = torch.zeros(L, dtype=torch.long)
        word_start = torch.zeros(L, dtype=torch.bool)

        for wi, span in enumerate(word_bpe_spans):
            if span is None or wi >= len(bio):
                continue
            bpe_start, bpe_end = span
            umls_ids[bpe_start] = semtype_feat[wi]
            cui_ids[bpe_start]  = cui_feat[wi]
            word_start[bpe_start] = True
            for j in range(bpe_start + 1, bpe_end):
                umls_ids[j] = semtype_feat[wi]
                cui_ids[j]  = cui_feat[wi]

        word_bound_ids = torch.full((C.MAX_WORDS,), -100, dtype=torch.long)
        word_umls_ids  = torch.full((C.MAX_WORDS,), C.NUM_SEM_TYPES - 1, dtype=torch.long)
        word_cui_ids   = torch.zeros(C.MAX_WORDS, dtype=torch.long)
        w_idx = 0
        for wi, span in enumerate(word_bpe_spans):
            if span is None or wi >= len(boundary_seq) or w_idx >= C.MAX_WORDS:
                continue
            word_bound_ids[w_idx] = C.BOUND2IDX.get(boundary_seq[wi], 0)
            word_umls_ids[w_idx]  = semtype_feat[wi]
            word_cui_ids[w_idx]   = cui_feat[wi]
            w_idx += 1
        word_length = torch.tensor(w_idx, dtype=torch.long)

        orig_to_wlevel = {}
        w = 0
        for wi, span in enumerate(word_bpe_spans):
            if span is not None and wi < len(boundary_seq) and w < C.MAX_WORDS:
                orig_to_wlevel[wi] = w
                w += 1

        M = C.MAX_SPANS_PER_SENT
        span_starts_t = torch.zeros(M, dtype=torch.long)
        span_ends_t   = torch.zeros(M, dtype=torch.long)
        span_types_t  = torch.full((M,), -100, dtype=torch.long)

        n_spans = 0
        for s, e, t in zip(span_starts_l, span_ends_l, span_types_l):
            if n_spans >= M:
                break
            ws = orig_to_wlevel.get(s, -1)
            we = orig_to_wlevel.get(e, -1)
            if ws >= 0 and we >= 0:
                span_starts_t[n_spans] = ws
                span_ends_t[n_spans]   = we
                span_types_t[n_spans]  = t
                n_spans += 1

        return {
            'input_ids':      input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'umls_ids':       umls_ids,
            'cui_ids':        cui_ids,
            'word_start':     word_start,
            'word_bound_ids': word_bound_ids,
            'word_umls_ids':  word_umls_ids,
            'word_cui_ids':   word_cui_ids,
            'word_length':    word_length,
            'span_starts':    span_starts_t,
            'span_ends':      span_ends_t,
            'span_types':     span_types_t,
            'num_spans':      torch.tensor(n_spans, dtype=torch.long),
        }


def load_nested(path, label_map=None):
    import json as _json
    recs = []
    for line in open(path, encoding='utf-8'):
        d = _json.loads(line)
        words = d['vi_sentence_str'].lower().split()
        spans = []
        for e in d.get('entities', []):
            a, b = e['vi_start_token_idx'], e['vi_end_token_idx']
            lbl = label_map.get(e['label'], e['label']) if label_map else e['label']
            if 0 <= a <= b < len(words):
                spans.append((a, b, lbl))
        bio = ['O'] * len(words)
        for (a, b, t) in sorted(spans, key=lambda x: (-(x[1] - x[0]), x[0])):
            if any(bio[k] != 'O' for k in range(a, b + 1)):
                continue
            bio[a] = 'B-' + t
            for k in range(a + 1, b + 1):
                bio[k] = 'I-' + t
        recs.append({'words': words, 'bio': bio,
                     'transitions': ['OUT'] * len(words),
                     'gold_spans': spans})
    return recs
