#!/usr/bin/env python3
"""Concept-level CID evaluation for BC5CDR from the prediction file of joint_ner_re.py (--schema bc5cdr).

  gold entities : mention pairs predicted as CID -> MeSH pairs of the document, compared with all gold CID pairs.
  end-to-end    : a predicted mention receives a MeSH code only when it exactly matches a gold mention.

  python eval_cid.py [--last] <tag> [<tag> ...]     # --last: score the predictions of the last epoch
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
import sys
from pathlib import Path

HERE = Path(PROJECT_ROOT, 'experiments/bc5cdr')
RUNS = HERE.parent / 'n2c2/joint/runs'


def meshes(m):
    return [x for x in (m or '').split('|') if x and x != '-1']


def f1(p, g):
    tp = len(p & g); P = tp / max(1, len(p)); R = tp / max(1, len(g))
    return 2 * P * R / max(1e-9, P + R) * 100, P * 100, R * 100


def score(tag, last=False):
    W = [json.loads(l) for l in open(HERE / 'bc5cdr_test_win.jsonl', encoding='utf-8')]
    gold = {(d['id'], a, b) for l in open(HERE / 'bc5cdr_test_vi_wseg.jsonl', encoding='utf-8')
            for d in [json.loads(l)] for a, b in d['cid']}
    D = [json.loads(l) for l in open(RUNS / f'{tag}_test_preds{"_last" if last else ""}.jsonl', encoding='utf-8')]
    assert len(D) == len(W), (len(D), len(W))
    orc, e2e = set(), set()
    for w, d in zip(W, D):
        assert d['words'] == w['vi_sentence_str'].split()
        ms = {(e['vi_start_token_idx'], e['vi_end_token_idx'], e['label']): meshes(e['mesh']) for e in w['entities']}
        for src, out in (('oracle_rels', orc), ('pred_rels', e2e)):
            for a, b, y in d[src]:
                for m1 in ms.get(tuple(a), []):
                    for m2 in ms.get(tuple(b), []):
                        out.add((w['doc'], m1, m2))
    res = json.load(open(RUNS / f'{tag}_results.json'))['test_last' if last else 'test']
    fo, po, ro = f1(orc, gold); fe, pe, re_ = f1(e2e, gold)
    return {'ner_f1': res['ner_f1'], 'cid_gold_f1': fo, 'cid_gold_p': po, 'cid_gold_r': ro,
            'cid_e2e_f1': fe, 'cid_e2e_p': pe, 'cid_e2e_r': re_, 'mention_gold_f1': res['oracle_re_f1'], 'mention_e2e_f1': res['e2e_f1']}


def main():
    last = '--last' in sys.argv
    for tag in [x for x in sys.argv[1:] if x != '--last']:
        m = score(tag, last)
        print(f'{tag}{(' [last epoch]' if last else '')}: NER {m['ner_f1']:.2f} | concept-level CID, gold entities F1 {m['cid_gold_f1']:.2f} (P {m['cid_gold_p']:.1f} R {m['cid_gold_r']:.1f}) | end-to-end F1 {m['cid_e2e_f1']:.2f} (P {m['cid_e2e_p']:.1f} R {m['cid_e2e_r']:.1f}) | mention level: gold {m['mention_gold_f1']:.2f} E2E {m['mention_e2e_f1']:.2f}')


if __name__ == '__main__':
    main()
