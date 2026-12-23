"""Word segmentation utility. Maps character offsets to word indices after VnCoreNLP word segmentation, used in the
build stage of the translation scripts.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json
from pathlib import Path

import py_vncorenlp

N2C2_DIR = Path(PROJECT_ROOT, 'experiments/n2c2')


def wseg_tokenize_full(segmenter, sentence_str):
    result = segmenter.word_segment(sentence_str)
    if not result:
        return sentence_str.split()
    return ' '.join(result).split()


def char_offsets_of_tokens(tokens, strip_underscore=False):
    offsets = []
    pos = 0
    for tok in tokens:
        length = len(tok.replace('_', '')) if strip_underscore else len(tok)
        offsets.append((pos, pos + length))
        pos += length
    return offsets


def build_char_to_token_index(char_offsets):
    def lookup(char_pos):
        for idx, (start, end) in enumerate(char_offsets):
            if start <= char_pos < end:
                return idx
        return len(char_offsets) - 1
    return lookup


def remap_entity_charwise(entity, orig_char_offsets, wseg_char_offsets):
    s = entity['vi_start_token_idx']
    e = entity['vi_end_token_idx']

    char_start = orig_char_offsets[s][0]
    char_end_incl = orig_char_offsets[e][1] - 1

    wseg_lookup = build_char_to_token_index(wseg_char_offsets)
    wseg_s = wseg_lookup(char_start)
    wseg_e = wseg_lookup(char_end_incl)
    if wseg_e < wseg_s:
        wseg_e = wseg_s

    ent = dict(entity)
    ent['vi_start_token_idx'] = wseg_s
    ent['vi_end_token_idx'] = wseg_e
    return ent


def process_file(in_path, out_path, segmenter):
    n_records = 0
    with open(in_path, encoding='utf-8') as fin, open(out_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            rec = json.loads(line)
            tokens = rec['vi_sentence_str'].split()
            entities = rec.get('entities', [])

            orig_char_offsets = char_offsets_of_tokens(tokens)
            wseg_tokens = wseg_tokenize_full(segmenter, rec['vi_sentence_str'])
            wseg_char_offsets = char_offsets_of_tokens(wseg_tokens, strip_underscore=True)

            new_entities = []
            for ent in entities:
                s = ent.get('vi_start_token_idx', 0)
                e = ent.get('vi_end_token_idx', 0)
                if s >= len(tokens) or e >= len(tokens):
                    new_entities.append(ent)
                    continue
                new_ent = remap_entity_charwise(ent, orig_char_offsets, wseg_char_offsets)
                new_s, new_e = new_ent['vi_start_token_idx'], new_ent['vi_end_token_idx']
                new_ent['vi_term'] = ' '.join(wseg_tokens[new_s:new_e + 1])
                new_entities.append(new_ent)

            new_rec = {
                'vi_sentence_str': ' '.join(wseg_tokens),
                'entities': new_entities,
            }
            if 'relations' in rec:
                new_rec['relations'] = rec['relations']
            fout.write(json.dumps(new_rec, ensure_ascii=False) + '\n')
            n_records += 1

    print(f'  {in_path.name} -> {out_path.name}: {n_records} records')


def main():
    print('Loading VnCoreNLP (wseg only)...')
    segmenter = py_vncorenlp.VnCoreNLP(
        save_dir=f'{PROJECT_ROOT}/resources/vncorenlp',
        annotators=['wseg'],
    )
    print('Ready.\n')

    for split in ['train', 'test']:
        in_path = N2C2_DIR / f'n2c2_2010_{split}_vi_fixed.jsonl'
        out_path = N2C2_DIR / f'n2c2_2010_{split}_vi_fixed_wseg.jsonl'
        if not in_path.exists():
            print(f'  SKIP (not found): {in_path}')
            continue
        print(f'Processing {split}...')
        process_file(in_path, out_path, segmenter)

    print('\nDone.')


if __name__ == '__main__':
    main()
