# Graph embeddings

| Script | Purpose |
|---|---|
| `build_kg_emb.py` | Train node embeddings: `complex` (ComplEx, N3 regularisation), `rgcn`, `rgcn2` (two-layer R-GCN on XLM-R node features, `rgcn2` adds a learned vector per node). Only the `--rel_top` most frequent relation types are kept. Evaluation by filtered MRR/Hits@k on fixed valid/test sets. |
| `combine_emb.py` | Combine R-GCN and ComplEx (each block normalised) according to `configs/selection.json`. |
| `whiten_emb.py` | PCA whitening (variant used by the deep injection mechanism of RE). |
| `build_soft_kg_termvecs.py` | Term vectors for KGF soft matching. |
| `build_identity_npz.py` | Node embedding variants with identity knowledge only (random vector per concept, per semantic type). |
| `build_joint_identity_npz.py` | Node vector variants for the identity channel of the joint model (match flag, random per semantic type, random per concept, text features, ComplEx). |

**Input.** The graph `UnifiedKG/ViUnifiedKG/` (`nodes.jsonl`, `edges.jsonl`) and the text feature index of the nodes `UnifiedKG/ViUnifiedKG/kg_cui_index_xlmrbase_terms.npz`.

**Output.** `.../emb_uofam/rgcn2_d256_s{42,7,123}.npz`, `complex_d512_s42.npz`, `combo_rgcn2_d256+complex_d512_s42.npz` (used by the joint model), the whitened variants and `soft_kg_termvecs_contrastive.npz`. Each `.npz` file contains `terms`, `matrix`, `node_emb` and `node_ids`. The `.json` file with the same name records the configuration and evaluation metrics.

**Run.** `PROJECT_ROOT=... bash configs/commands.sh`
