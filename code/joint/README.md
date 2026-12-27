# Joint NER–RE model

| Script | Purpose |
|---|---|
| `joint_ner_re.py` | Span-based joint model with a shared PhoBERT encoder and two KG channels, node embeddings in the span representation (identity channel) and a vector of direct relation families in the pair representation (relational channel). |
| `run_joint_arms.py` | Run several KG arms × seeds of one schema, in parallel when GPU memory allows. |

## Data schemas (`--schema`)

| Schema | Data | Entities | Relations |
|---|---|---|---|
| `n2c2` | Vietnamese n2c2 2010 | Problem, Treatment, Test | 8 labels, PIP in both directions |
| `n2c2_2018_full` | n2c2 2018, segments covering whole documents | Drug, Reason, ADE | Reason-Drug, ADE-Drug |
| `bc5cdr` | BC5CDR, sentence windows | Chemical, Disease | CID (concept-level evaluation with `datasets/bc5cdr/eval_cid.py`) |
| `ade` | ADE corpus, 10-fold cross-validation | Drug, AE | ADE |
| `ncbi` | NCBI-disease | Disease | -- (NER only) |
| `ddi` | DDI 2013 | drug, brand, group, drug_n | advise, effect, mechanism, int (undirected) |

## KG arms

| Arm | Options |
|---|---|
| `nokg` | -- |
| `kg` | `--kg --kg_snap <graph> --kg_emb <combined embeddings>` (both channels) |
| `kgemb` | as `kg`, plus `--kg_parts emb` (identity channel only) |
| `kgfam` | as `kg`, plus `--kg_parts fam` (relational channel only) |
| `idflag`, `idsemtype`, `idrandnode`, `idtext`, `idcomplex` | as `kgemb`, with the node vector replaced by a variant from `kg_embedding/build_joint_identity_npz.py` (identity channel ablation) |

## Run

```bash
PROJECT_ROOT=/path/to/root GPUS=0 bash configs/paper_runs.sh
```

Each run writes to `$PROJECT_ROOT/experiments/n2c2/joint/runs/` the files `<tag>_results.json` (`test` for the checkpoint selected on the development set, `test_last` for the last epoch), `<tag>_test_preds.jsonl` and `<tag>_test_preds_last.jsonl` (per-unit predictions with predicted entities and relations, relations predicted on gold entities, and gold).
