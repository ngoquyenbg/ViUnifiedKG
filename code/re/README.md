# Relation extraction

| Script | Purpose |
|---|---|
| `train_vi_bert_path_gnn_attnpool.py` | Supervised RE with gold entities on Vietnamese n2c2 2010 with KG mechanisms: Path-GNN, direct relation types, clinical relation families, hard/soft matched node embeddings, knowledge sentences, deep injection. |
| `train_vi_bert_wseg.py` | R-BERT baseline. |
| `dump_re_preds.py` | Write per-pair predictions from trained checkpoints. |
| `re_llm_qwen_kg.py`, `re_llm_qwen_placebo.py`, `re_llm_qwen_multi.py` | Zero-shot RE with Qwen3.8-27B under the conditions no KG / identity / identity + relations, the placebo control (n2c2 2010), and the same design on n2c2 2018, BC5CDR and DDI. |
| `compare_llm.py`, `hybrid_dev.py`, `hybrid_multi.py` | Bootstrap comparison of the LLM conditions and the hybrid models (supervised model + LLM on low-confidence pairs, threshold selected on the development set). |

**Data.** `$PROJECT_ROOT/experiments/n2c2/n2c2_2010_{train,test}_vi_fixed_nogloss_wseg.jsonl` with the corresponding English files, the graph `UnifiedKG/ViUnifiedKG/` and its embeddings in `emb_uofam/`. The development set is 10% of the training sentences (split by sentence).

**Run.** `configs/paper_runs.sh` contains the exact command of every supervised RE configuration (15 configurations × seeds 42, 7, 123), and `configs/llm_runs.sh` the LLM experiments (needs a vLLM server):

```bash
PROJECT_ROOT=/path/to/root GPU=0 bash configs/paper_runs.sh
python dump_re_preds.py <tag> ...          # per-pair predictions, used by the hybrid models and analysis/
bash configs/llm_runs.sh
```

Results: `$PROJECT_ROOT/experiments/n2c2/re/checkpoints_vi/<tag>_results.json` and `<tag>_test_preds.jsonl`.
