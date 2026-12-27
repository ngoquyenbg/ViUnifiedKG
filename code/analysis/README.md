# Analyses

The scripts read saved results of `ner/`, `re/`, `joint/` and `el/`. They do not train models or call large language models.

| Script | Analysis |
|---|---|
| `kg_stats.py` | Statistics of the graph (properties and edge sources) |
| `diag_kg.py` | Proportion of related and unrelated pairs with a direct KG edge, relation families and gold labels, proportion of gold entities matching a graph term |
| `eq4_table.py` | Joint model without and with the KG on all datasets, and the identity / relational channel ablation, with paired bootstrap over documents |
| `identity_ablation_table.py` | Identity channel of the joint model with different node vectors, with paired bootstrap over documents |
| `joint_dose.py` | NER and end-to-end RE of the joint model by graph match status |
| `re_error_ceiling.py` | Upper bound from the errors of the baseline RE model |
| `llm_controls.py` | Placebo control and dose-response of the LLM (n2c2 2010), EL with candidate names only |
| `hybrid_same_threshold.py` | Hybrid model at the same threshold, decomposition of the hybrid gain |
| `llm_ddi_errors.py` | Errors of the LLM on DDI |
| `el_string_match.py` | String-matching baseline for EL on ViMedNER |

Results of single-task NER and RE are in the `*_results.json` files written by `ner/train_span.py` and `re/train_vi_bert_path_gnn_attnpool.py` (test precision, recall and F1 for each run).

**Run.** `PROJECT_ROOT=... bash run_all.sh`. Outputs are written to `$PROJECT_ROOT/outputs/`.
