# Translated data

Five English datasets are translated into Vietnamese with Qwen3.8-27B using the same procedure.

1. **prep** inserts tags around each entity in the English text and splits it into translation units (sentences, segments or documents).
2. **gen** translates in batches (JSON input, one item per unit) and keeps the tags around the translation of each entity. A translation is accepted only when the tag set is complete and validly nested.
3. **retry** retranslates the failed units one by one.
4. **verify** lets the model rate each translation for faithfulness, correct tag placement around each entity and natural medical Vietnamese.
5. **build** removes the tags, segments words with VnCoreNLP and maps entities to word indices. Units with entity boundaries that do not coincide with word boundaries are removed.

| Directory | Original files placed under `$PROJECT_ROOT/experiments/...` | Translation unit | Output used by `joint/` |
|---|---|---|---|
| `n2c2_2018/` | `n2c2_2018/raw/{training_20180910,test}/*.{txt,ann}` | segments of about 600 characters covering whole documents | `n2c2_2018_full_{train,test}_vi_wseg.jsonl` |
| `bc5cdr/` | `bc5cdr/CDR_Data/CDR.Corpus.v010516/*.PubTator.txt` | document | `bc5cdr_{train,dev,test}_win.jsonl` (sentence windows, `make_windows.py`) |
| `ade/` | `ade/ade_drug_ade_relation_en.jsonl` (ADE corpus v2, drug–adverse effect relations) | sentence | `ade_vi_wseg.jsonl` |
| `ncbi_disease/` | `ncbi_disease/raw/NCBI{train,develop,test}set_corpus.txt` | segments of 1–3 sentences | `ncbi_{train,dev,test}_vi_wseg.jsonl` |
| `ddi/` | `ddi/raw/DDICorpus/{Train,Test}/...` (DDI 2013 XML) | sentence | `ddi_{train,test}_vi_wseg.jsonl` |

`common/build_fixed_wseg.py` contains the character-to-word mapping used in the build stage. `n2c2_2018/trivial_baselines.py` computes two non-learned baselines for RE with gold entities. `bc5cdr/eval_cid.py` scores CID at the concept level.

**Run.** Requires a vLLM server at `http://localhost:8003`.

```bash
PROJECT_ROOT=/path/to/root bash run_translation.sh n2c2_2018    # or bc5cdr | ade | ncbi_disease | ddi
```
