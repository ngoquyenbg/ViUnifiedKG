#!/usr/bin/env python3
"""Statistics of ViUnifiedKG: node and edge counts, sources, relation labels, layers, degrees and isolated nodes.
Writes outputs/data/kg_stats.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from collections import Counter
SN = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
CORE = {'vietmedkg', 'wikipedia', 'wikidata'}
n = Counter(); src = Counter(); layer = {}; st = Counter(); et = Counter()
for l in open(f'{SN}/nodes.jsonl', encoding='utf-8'):
    x = json.loads(l); n['nodes'] += 1
    s = set(x.get('sources') or [])
    for k in s: src[k] += 1
    core = bool(s & CORE); layer[x['id']] = 'core' if core else 'umls'
    n['core' if core else 'umls'] += 1
    n['cui'] += bool(x.get('cui')); n['vi'] += bool(x.get('vi_terms')); n['en'] += bool(x.get('en_terms') or x.get('text_en'))
    n['sty'] += bool(x.get('semantic_types')); n['def'] += bool(x.get('definition') or x.get('definitions') or x.get('description'))
    n['vi_terms_total'] += len(x.get('vi_terms') or [])
    for t in x.get('semantic_types') or []: st[t] += 1
    for t in x.get('entity_types') or []: et[t] += 1
deg = Counter(); rel = Counter(); flag = Counter(); el = Counter(); srcE = Counter()
for l in open(f'{SN}/edges.jsonl', encoding='utf-8'):
    e = json.loads(l)
    if e.get('flag'): flag[e['relation']] += 1; continue
    rel[e['relation']] += 1; deg[e['subject_id']] += 1; deg[e['object_id']] += 1
    a, b = layer.get(e['subject_id'], 'umls'), layer.get(e['object_id'], 'umls')
    el['core-core' if a == b == 'core' else ('umls-umls' if a == b else 'core-umls')] += 1
    srcE[e.get('source') or '?'] += 1
iso = [k for k in layer if deg[k] == 0]
out = {'n': dict(n), 'sources': dict(src), 'edges': sum(rel.values()), 'flagged': sum(flag.values()), 'n_rel': len(rel),
       'rel': rel.most_common(), 'edge_layers': dict(el), 'edge_source': srcE.most_common(15),
       'isolated': len(iso), 'isolated_core': sum(layer[k] == 'core' for k in iso),
       'sty_top': st.most_common(15), 'et_top': et.most_common(15),
       'deg_mean': sum(deg.values()) / len(layer), 'deg_median': sorted(deg[k] for k in layer)[len(layer) // 2]}
json.dump(out, open(f'{PROJECT_ROOT}/outputs/data/kg_stats.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('rel', 'sty_top', 'et_top')}, ensure_ascii=False))
