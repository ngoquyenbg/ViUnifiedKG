#!/usr/bin/env python3
"""Generate knowledge text snippets from the KG to append to the input sentence (option --kg_text of train_span.py)."""
import argparse
import json
import re
from pathlib import Path

MAX_NODES_PER_SENT = 3
MAX_LIST_ITEMS = 3


def norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower())


def build_snippets(graph_dir, max_term_words=8):
    out = {}
    for line in open(Path(graph_dir) / 'nodes.jsonl', encoding='utf-8'):
        d = json.loads(line)
        vts = [t for t in (d.get('vi_terms') or []) if t.strip()]
        if not vts:
            continue
        head = vts[0].strip()
        parts = []
        stys = d.get('semantic_types') or []
        if stys:
            parts.append(f'{head} là {stys[0].lower()}')
        else:
            ets = d.get('entity_types') or []
            if ets:
                parts.append(f'{head} là {ets[0].lower()}')
        sym = d.get('disease_symptom')
        if sym:
            items = [norm(x) for x in re.split(r'[,;、]', str(sym)) if x.strip()]
            if items:
                parts.append('triệu chứng gồm ' + ', '.join(items[:MAX_LIST_ITEMS]))
        chk = d.get('check_method')
        if chk:
            items = [norm(x) for x in re.split(r'[,;、]', str(chk)) if x.strip()]
            if items:
                parts.append('chẩn đoán bằng ' + ', '.join(items[:MAX_LIST_ITEMS]))
        drg = d.get('drug_common') or d.get('drug_recommend')
        if drg:
            items = [norm(x) for x in re.split(r'[,;、]', str(drg)) if x.strip()]
            if items:
                parts.append('điều trị bằng ' + ', '.join(items[:MAX_LIST_ITEMS]))
        if not parts:
            continue
        snippet = ' ; '.join(parts)
        for t in vts:
            k = norm(t)
            if k and len(k.split()) <= max_term_words and k not in out:
                out[k] = snippet
    return out


def attach_kg_text(records, snippets, max_term_words=8, max_words=48):
    n_hit = 0
    for rec in records:
        w = rec['words']
        n = len(w)
        picked, seen = [], set()
        i = 0
        while i < n and len(picked) < MAX_NODES_PER_SENT:
            for L in range(min(max_term_words, n - i), 0, -1):
                key = ' '.join(w[i:i + L]).replace('_', ' ')
                snip = snippets.get(key)
                if snip is not None and snip not in seen:
                    picked.append(snip)
                    seen.add(snip)
                    i += L
                    break
            else:
                i += 1
                continue
        if picked:
            toks = ' . '.join(picked).lower().split()
            rec['kg_text'] = toks[:max_words]
            n_hit += 1
        else:
            rec.pop('kg_text', None)
    return n_hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graph', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    snip = build_snippets(args.graph)
    Path(args.out).write_text(json.dumps(snip, ensure_ascii=False), encoding='utf-8')
    print(f'{len(snip):,} terms with a knowledge snippet -> {args.out}')
    ex = list(snip.items())[:3]
    for k, v in ex:
        print(f'  {k}  ->  {v[:160]}')


if __name__ == '__main__':
    main()
