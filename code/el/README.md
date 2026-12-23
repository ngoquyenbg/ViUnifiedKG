# Entity linking

| Script | Setting |
|---|---|
| `../analysis/el_string_match.py` | String matching on ViMedNER |
| `eval_el_kg_llm_rerank_videf.py` | ViMedNER: bi-encoder f_φ, and f_φ + LLM reranking with candidate descriptions from the graph |
| `eval_el_translated.py` | BC5CDR and NCBI-disease (translated): string matching, f_φ, f_φ + LLM |
| `eval_el_namesonly.py` | Control: f_φ + LLM with candidate names only (ViMedNER) |
| `build_mesh2cui.py` | MeSH -> CUI mapping from MRCONSO, the gold standard of BC5CDR and NCBI-disease |

**Data.** The test set `$PROJECT_ROOT/experiments/vimedner/EL_test.jsonl` (Vietnamese mentions with gold CUIs), the translated BC5CDR and NCBI-disease test sets, the graph `UnifiedKG/ViUnifiedKG/`, the bi-encoder `models/phobert_kgi_warmstart_contrastive/`, and UMLS definitions and semantic types `resources/umls_cui2def.pkl`, `resources/umls_cui2sty.pkl`.

The reranking step calls Qwen3.8-27B through vLLM at `http://localhost:8003`, with 4 mentions per call and greedy decoding. Outputs are written to `$PROJECT_ROOT/experiments/el/`.

**Run.** `PROJECT_ROOT=... GPU=0 bash configs/paper_runs.sh`
