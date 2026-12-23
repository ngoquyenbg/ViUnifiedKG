"""Convert the VietMedKG disease table into nodes and edges.

Each value of a list column becomes a node whose entity type is given by the column, connected to the disease node
by an edge whose label is also given by the column (for example a drug in the drug column becomes a drug node with
a treated_by_drug edge). Also provides the functions that attach the entities extracted from the prevention text
and back-fill CUIs from the linking output.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import ast
import csv
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

BASE     = Path(PROJECT_ROOT, 'VietMedKG')
DATA_CSV = BASE / 'data' / 'data_translated.csv'
LINKED_PATH = BASE / 'data' / 'linked' / 'vietmedkg_linked.jsonl'
PREVENTION_CACHE_PATH = BASE / 'data' / 'linked' / 'vietmedkg_prevention_extracted.jsonl'
OUT_DIR  = BASE / 'graph_paper_schema'
OUT_DIR.mkdir(parents=True, exist_ok=True)

SKIP = {'không có thông tin', 'n/a', 'nan', '', 'none', 'không rõ',
        'không có', 'chưa rõ', 'không xác định'}

PAPER_LABEL = {
    'disease': 'BỆNH', 'treatment': 'ĐIỀU TRỊ', 'symptom': 'TRIỆU CHỨNG',
    'medicine': 'THUỐC', 'advice': 'LỜI KHUYÊN',
}
PREFIX = {'disease': 'd', 'treatment': 't', 'symptom': 's',
          'medicine': 'm', 'advice': 'a',
          'Finding': 'f', 'DiagnosticTest': 'te', 'Drug': 'dr',
          'TherapeuticProcedure': 'p', 'Food': 'fo', 'Dish': 'di',
          'Pathogen': 'pg', 'Anatomy': 'an'}

PAPER_LABEL_RELATIONS = {'HAS_TREATMENT', 'HAS_SYMPTOM', 'USE_MEDICINE',
                          'HAS_ADVICE', 'IS_LINKED_WITH'}

UNBUNDLED_RELATION = {
    'Finding': 'has_finding',
    'DiagnosticTest': 'diagnosed_by',
    'Drug': 'treated_by_drug',
    'TherapeuticProcedure': 'treated_by_procedure',
}
FOOD_DISH_RELATION = {
    'nên_ăn_thực_phẩm_chứa': 'dietary_recommendation',
    'không_nên_ăn_thực_phẩm_chứa': 'dietary_avoidance',
    'đề_xuất_món_ăn': 'dish_recommendation',
}

PREVENTION_RELATION = {
    'Drug': 'prevention_mentions_drug',
    'DiagnosticTest': 'prevention_mentions_test',
    'TherapeuticProcedure': 'prevention_mentions_procedure',
    'Finding': 'prevention_mentions_finding',
    'Food': 'prevention_mentions_food',
    'Dish': 'prevention_mentions_dish',
    'Pathogen': 'prevention_mentions_pathogen',
    'Anatomy': 'prevention_mentions_anatomy',
    'Disease': 'prevention_mentions_disease',
}

TRIPLE_RELATION = {
    'alleviates': 'alleviates',
    'caused_by': 'caused_by',
    'diagnosed_by': 'diagnosed_by',
    'affects': 'affects',
    'part_of': 'part_of',
    'associated_with': 'associated_with',
    'contraindicated_for': 'contraindicated_for',
}


PAD_TOKEN = '<pad>'


def clean_text(s: str) -> str:
    if not s:
        return s
    s = html.unescape(s)
    if PAD_TOKEN in s:
        s = s.split(PAD_TOKEN)[0]
    s = re.sub(r'\.{2,}', '.', s)
    return s.strip()


def strip_artifacts(item: str) -> str:
    item = clean_text(item)
    item = re.sub(r"^['\"\[\]]+", '', item)
    item = re.sub(r"['\"\[\]]+\.?$", '', item)
    item = item.strip()
    while item.endswith(')') and item.count('(') < item.count(')'):
        item = item[:-1].strip()
    while item.startswith('(') and item.count('(') > item.count(')'):
        item = item[1:].strip()
    return item


def norm(s: str) -> str:
    return ' '.join(unicodedata.normalize('NFC', s).lower().split())


def valid(t: str) -> bool:
    t = t.strip()
    return len(t) >= 2 and t.lower() not in SKIP and not t.isdigit()


def plist(raw: str) -> list[str]:
    if not raw or raw.strip().lower() in SKIP:
        return []
    raw = raw.strip()
    looks_like_list = (
        raw.startswith('[') or raw.endswith(']')
        or re.search(r'["\']\s*,\s*["\']', raw)
        or re.search(r'["\']\s*và\s*["\']', raw)
    )
    if looks_like_list:
        if raw.startswith('['):
            try:
                v = ast.literal_eval(raw)
                if isinstance(v, list):
                    return [strip_artifacts(str(x)) for x in v if x]
            except Exception:
                pass
        raw = re.sub(r'(["\'])\s*và\s*(["\'])', r'\1,\2', raw)
        items = [strip_artifacts(x) for x in raw.strip('[]').split(',')]
        return [x for x in items if x]
    return [strip_artifacts(raw)]


class Registry:
    def __init__(self):
        self.nodes = {}
        self.disease_by_norm = {}
        self.entity_by_norm = {}
        self.counters = Counter()

    def _new_id(self, entity_type: str) -> str:
        prefix = PREFIX[entity_type]
        n = self.counters[prefix]
        self.counters[prefix] += 1
        return f'pk:{prefix}{n:06d}'

    def get_or_create_disease(self, name: str) -> str:
        k = norm(name)
        if k in self.disease_by_norm:
            return self.disease_by_norm[k]
        nid = self._new_id('disease')
        self.nodes[nid] = {
            'id': nid, 'entity_types': ['disease'], 'paper_label': PAPER_LABEL['disease'],
            'vi_terms': [name], 'cui': None, 'umls_pref_name': '', 'text_en': '',
            'semantic_types': [], 'linked': False, 'sources': ['vietmedkg'],
            'description': '', 'disease_type': '', 'cause': '',
        }
        self.disease_by_norm[k] = nid
        return nid

    def get_or_create_entity(self, term: str, entity_type: str) -> str:
        key = f'{entity_type}:{norm(term)}'
        if key in self.entity_by_norm:
            nid = self.entity_by_norm[key]
            node = self.nodes[nid]
            if term not in node['vi_terms']:
                node['vi_terms'].append(term)
            return nid
        nid = self._new_id(entity_type)
        self.nodes[nid] = {
            'id': nid, 'entity_types': [entity_type], 'paper_label': '',
            'vi_terms': [term], 'cui': None, 'umls_pref_name': '', 'text_en': '',
            'semantic_types': [], 'linked': False, 'sources': ['vietmedkg'],
        }
        self.entity_by_norm[key] = nid
        return nid

    def create_bundle(self, entity_type: str, disease_name: str, fields: dict) -> str:
        nid = self._new_id(entity_type)
        node = {
            'id': nid, 'entity_types': [entity_type], 'paper_label': PAPER_LABEL[entity_type],
            'vi_terms': [disease_name], 'cui': None, 'umls_pref_name': '', 'text_en': '',
            'semantic_types': [], 'linked': False, 'sources': ['vietmedkg'],
        }
        node.update(fields)
        self.nodes[nid] = node
        return nid


def extract(reg: Registry):
    edges = []

    def add_edge(subj_id, rel, obj_id):
        edges.append({
            'id': f'pk_e{len(edges):07d}', 'subject_id': subj_id, 'relation': rel,
            'object_id': obj_id, 'source': 'vietmedkg', 'article_title': '',
            'sources': [], 'evidence': '', 'confidence': 0.9,
        })

    with open(DATA_CSV, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        name = row.get('tên_bệnh', '').strip()
        if not valid(name):
            continue
        dis_id = reg.get_or_create_disease(name)
        dis_node = reg.nodes[dis_id]

        description = clean_text(row.get('mô_tả_bệnh', '').strip())
        disease_type_items = plist(row.get('loại_bệnh', ''))
        cause = clean_text(row.get('nguyên_nhân', '').strip())
        if valid(description) and disease_type_items and valid(cause):
            if not dis_node['description']:
                dis_node['description'] = description
            joined_type = ', '.join(disease_type_items)
            if not dis_node['disease_type'] and valid(joined_type):
                dis_node['disease_type'] = joined_type
            if not dis_node['cause']:
                dis_node['cause'] = cause

        method = clean_text(row.get('phương_pháp', '').strip())
        method_items = plist(row.get('phương_pháp', ''))
        department_items = plist(row.get('khoa_điều_trị', ''))
        cure_rate = clean_text(row.get('tỉ_lệ_chữa_khỏi', '').strip())
        if valid(method) and department_items and valid(cure_rate):
            tid = reg.create_bundle('treatment', name, {
                'cure_method': method, 'cure_department': ', '.join(department_items),
                'cure_probability': cure_rate,
            })
            add_edge(dis_id, 'HAS_TREATMENT', tid)
        for m in method_items:
            if valid(m):
                pid = reg.get_or_create_entity(m, 'TherapeuticProcedure')
                add_edge(dis_id, UNBUNDLED_RELATION['TherapeuticProcedure'], pid)

        symptom_items = plist(row.get('triệu_chứng', ''))
        test_items = plist(row.get('kiểm_tra', ''))
        susceptible = clean_text(row.get('đối_tượng_dễ_mắc_bệnh', '').strip())
        if symptom_items and test_items and valid(susceptible):
            sid = reg.create_bundle('symptom', name, {
                'disease_symptom': ', '.join(symptom_items),
                'check_method': ', '.join(test_items),
                'people_easy_get': susceptible,
            })
            add_edge(dis_id, 'HAS_SYMPTOM', sid)
        for s in symptom_items:
            if valid(s):
                fid = reg.get_or_create_entity(s, 'Finding')
                add_edge(dis_id, UNBUNDLED_RELATION['Finding'], fid)
        for t in test_items:
            if valid(t):
                teid = reg.get_or_create_entity(t, 'DiagnosticTest')
                add_edge(dis_id, UNBUNDLED_RELATION['DiagnosticTest'], teid)

        common_drug_items = plist(row.get('thuốc_phổ_biến', ''))
        drug_detail_items = plist(row.get('thông_tin_thuốc', ''))
        recommended_drug_items = plist(row.get('đề_xuất_thuốc', ''))
        if common_drug_items and drug_detail_items and recommended_drug_items:
            mid = reg.create_bundle('medicine', name, {
                'drug_common': ', '.join(common_drug_items),
                'drug_detail': ', '.join(drug_detail_items),
                'drug_recommend': ', '.join(recommended_drug_items),
            })
            add_edge(dis_id, 'USE_MEDICINE', mid)
        for d in common_drug_items + recommended_drug_items:
            if valid(d):
                drid = reg.get_or_create_entity(d, 'Drug')
                add_edge(dis_id, UNBUNDLED_RELATION['Drug'], drid)

        food_do_items = plist(row.get('nên_ăn_thực_phẩm_chứa', ''))
        food_avoid_items = plist(row.get('không_nên_ăn_thực_phẩm_chứa', ''))
        dish_items = plist(row.get('đề_xuất_món_ăn', ''))
        prevention = clean_text(row.get('cách_phòng_tránh', '').strip())
        if food_do_items and food_avoid_items and dish_items and valid(prevention):
            aid = reg.create_bundle('advice', name, {
                'nutrition_do_eat': ', '.join(food_do_items),
                'nutrition_not_eat': ', '.join(food_avoid_items),
                'nutrition_recommend_meal': ', '.join(dish_items),
                'disease_prevention': prevention,
            })
            add_edge(dis_id, 'HAS_ADVICE', aid)
        for f in food_do_items:
            if valid(f):
                foid = reg.get_or_create_entity(f, 'Food')
                add_edge(dis_id, FOOD_DISH_RELATION['nên_ăn_thực_phẩm_chứa'], foid)
        for f in food_avoid_items:
            if valid(f):
                foid = reg.get_or_create_entity(f, 'Food')
                add_edge(dis_id, FOOD_DISH_RELATION['không_nên_ăn_thực_phẩm_chứa'], foid)
        for d in dish_items:
            if valid(d):
                diid = reg.get_or_create_entity(d, 'Dish')
                add_edge(dis_id, FOOD_DISH_RELATION['đề_xuất_món_ăn'], diid)

        for assoc in plist(row.get('bệnh_đi_kèm', '')):
            if valid(assoc):
                assoc_id = reg.get_or_create_disease(assoc)
                add_edge(dis_id, 'IS_LINKED_WITH', assoc_id)

    return edges


BUNDLE_TYPES = {'treatment', 'symptom', 'medicine', 'advice'}


def backfill_cui(nodes: dict, linked_path: Path = LINKED_PATH) -> int:
    if not linked_path.exists():
        return 0
    by_vi = {}
    with open(linked_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            vi = r.get('vi')
            if vi:
                by_vi[vi] = r

    n = 0
    for node in nodes.values():
        if node['entity_types'][0] in BUNDLE_TYPES:
            continue
        record = by_vi.get(node['vi_terms'][0])
        if record is None or not record.get('en'):
            continue
        node['text_en'] = record['en']
        node['cui'] = record['cui']
        node['umls_pref_name'] = record.get('pref_name') or ''
        node['semantic_types'] = record.get('semantic_types') or []
        node['linked'] = bool(record.get('cui'))
        n += 1
    return n


def _attach_prevention_entities(reg: Registry, edges: list, dis_id: str, items: list,
                                 advice_id: str):
    term_to_id = {}
    for item in items:
        term = item.get('vi', '')
        etype = item.get('type', '')
        if not valid(term) or etype not in PREVENTION_RELATION:
            continue
        if etype == 'Disease':
            eid = reg.get_or_create_disease(term)
            if eid == dis_id:
                continue
        else:
            eid = reg.get_or_create_entity(term, etype)
        node = reg.nodes[eid]
        if not node['text_en'] and item.get('en'):
            node['text_en'] = item['en']
        source_ids = node.setdefault('prevention_source_ids', [])
        if advice_id not in source_ids:
            source_ids.append(advice_id)
        edges.append({'id': f'pk_e{len(edges):07d}', 'subject_id': dis_id,
                       'relation': PREVENTION_RELATION[etype], 'object_id': eid,
                       'source': 'vietmedkg', 'article_title': '', 'sources': [],
                       'evidence': '', 'confidence': 0.9})
        term_to_id[term] = eid
    return term_to_id


def _attach_prevention_triples(edges: list, term_to_id: dict, triples: list):
    for t in triples:
        subj = t.get('subject', '')
        obj = t.get('object', '')
        rel = t.get('relation', '')
        if rel not in TRIPLE_RELATION or subj not in term_to_id or obj not in term_to_id:
            continue
        subj_id = term_to_id[subj]
        obj_id = term_to_id[obj]
        if subj_id == obj_id:
            continue
        edges.append({'id': f'pk_e{len(edges):07d}', 'subject_id': subj_id,
                       'relation': TRIPLE_RELATION[rel], 'object_id': obj_id,
                       'source': 'vietmedkg', 'article_title': '', 'sources': [],
                       'evidence': '', 'confidence': 0.9})


def apply_prevention_extraction(reg: Registry, edges: list,
                                 cache_path: Path = PREVENTION_CACHE_PATH) -> int:
    if not cache_path.exists():
        return 0
    by_text = {}
    with open(cache_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_text[r['prevention_text']] = r

    n = 0
    for node in list(reg.nodes.values()):
        if node['entity_types'] != ['advice']:
            continue
        record = by_text.get(node.get('disease_prevention', ''))
        if not record:
            continue
        dis_id = reg.disease_by_norm.get(norm(node['vi_terms'][0]))
        if not dis_id:
            continue
        term_to_id = _attach_prevention_entities(reg, edges, dis_id, record.get('entities') or [],
                                                  node['id'])
        _attach_prevention_triples(edges, term_to_id, record.get('triples') or [])
        n += 1
    return n


def write_jsonl(path: Path, records):
    with open(path, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    reg = Registry()
    edges = extract(reg)
    nodes = reg.nodes

    n_prevention = apply_prevention_extraction(reg, edges)
    print(f"Prevention extraction: {n_prevention} advice bundles enriched with mentioned entities")

    n_backfilled = backfill_cui(nodes)
    print(f"CUI backfill: {n_backfilled} nodes linked (disease + unbundled entities)")

    by_type = Counter(n['entity_types'][0] for n in nodes.values())
    by_rel = Counter(e['relation'] for e in edges)
    paper_types = set(PAPER_LABEL)
    print(f"\nNodes: {len(nodes)}")
    print("  -- paper-faithful bundle types (Table 1) --")
    for t, c in by_type.most_common():
        if t in paper_types:
            print(f"  {t} ({PAPER_LABEL[t]}): {c}")
    print("  -- unbundled individual entities (ViMedKGWiki-mapped, for retrieval) --")
    for t, c in by_type.most_common():
        if t not in paper_types:
            print(f"  {t}: {c}")
    print(f"\nEdges: {len(edges)}")
    print("  -- paper-faithful relations (Table 2) --")
    for r, c in by_rel.most_common():
        if r in PAPER_LABEL_RELATIONS:
            print(f"  {r}: {c}")
    print("  -- unbundled relations (ViMedKGWiki-mapped where possible) --")
    for r, c in by_rel.most_common():
        if r not in PAPER_LABEL_RELATIONS:
            print(f"  {r}: {c}")

    write_jsonl(OUT_DIR / 'nodes.jsonl', nodes.values())
    write_jsonl(OUT_DIR / 'edges.jsonl', edges)
    print(f"\nNodes -> {OUT_DIR / 'nodes.jsonl'}")
    print(f"Edges -> {OUT_DIR / 'edges.jsonl'}")


if __name__ == '__main__':
    main()
