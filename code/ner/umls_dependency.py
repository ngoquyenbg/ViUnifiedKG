"""Dependency features based on UMLS semantic types (following Le et al., 2025). A concept span is a sequence of
consecutive words with the same semantic type in the Vietnamese UMLS dictionary, and the last word of the span is
the head of the other words.
"""
import config as C

_COARSE_GROUP = {
    'Disease or Syndrome':     'problem',
    'Sign or Symptom':         'problem',
    'Finding':                 'problem',
    'Injury or Poisoning':     'problem',
    'Therapeutic or Preventive Procedure': 'treatment',
    'Pharmacologic Substance': 'treatment',
    'Clinical Drug':           'treatment',
    'Diagnostic Procedure':    'test',
    'Laboratory Procedure':    'test',
}

_RELATED_GROUPS = {
    ('problem', 'treatment'), ('treatment', 'problem'),
    ('problem', 'test'),      ('test', 'problem'),
}

MAX_PARENTS = 4


def find_concept_spans(semtype_feats):
    n = len(semtype_feats)
    other_id = C.NUM_SEM_TYPES - 1
    spans = []
    i = 0
    while i < n:
        if semtype_feats[i] == other_id:
            i += 1
            continue
        j = i
        while j + 1 < n and semtype_feats[j + 1] == semtype_feats[i]:
            j += 1
        spans.append((i, j, semtype_feats[i]))
        i = j + 1
    return spans


def build_dependency_parents(semtype_feats):
    n = len(semtype_feats)
    parents = [[] for _ in range(n)]
    spans = find_concept_spans(semtype_feats)

    span_group = []
    for (s, e, sem_id) in spans:
        root = e
        for k in range(s, e):
            parents[k].append(root)
        sem_name = C.UMLS_SEM_TYPES[sem_id] if sem_id < len(C.UMLS_SEM_TYPES) else None
        span_group.append((root, _COARSE_GROUP.get(sem_name)))

    for a in range(len(span_group)):
        root_a, group_a = span_group[a]
        if group_a is None:
            continue
        for b in range(a + 1, len(span_group)):
            root_b, group_b = span_group[b]
            if group_b is None:
                continue
            if (group_a, group_b) in _RELATED_GROUPS:
                parents[root_a].append(root_b)
                parents[root_b].append(root_a)

    for i in range(n):
        seen = []
        for p in parents[i]:
            if p != i and p not in seen:
                seen.append(p)
        parents[i] = seen[:MAX_PARENTS]
    return parents
