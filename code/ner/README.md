# Named entity recognition

| Script | Purpose |
|---|---|
| `train_span.py` | Train/evaluate span-enumeration NER (biaffine) on PhoBERT. |
| `model_span.py`, `span_kg_fusion.py` | Model and span-level KG evidence module. |
| `data.py`, `config.py` | Data loading, KG features (exact matching, soft matching, cross-fitting), paths and labels of each dataset. |
| `train.py`, `model.py`, `umls_dependency.py`, `vi_similarity.py`, `build_kg_text.py`, `patch_env.py` | Auxiliary components reused by `train_span.py`. |
| `build_kgi_pretrain_data.py`, `build_contrastive_pairs.py`, `kgi_pretrain.py` | Data and pre-training of the term encoder f_φ. |
| `scheduler.py`, `make_plan.py`, `configs/paper_plan.template.json` | Scheduling of all NER runs. |

## Configurations

| Configuration | Options |
|---|---|
| Baseline | no KG |
| KGF | `--kg_emb <rgcn2_d256_s42.npz> --d_kg 32 --soft_kg_termvecs <soft_kg_termvecs_contrastive.npz> --kg_crossfit 5 --soft_kg_min_score 0.7` |
| KGF with random vectors per concept / per semantic type / ComplEx (node embedding table) | as KGF, with `--kg_emb` set to `emb_identity_ablation/rand_node_d256_seed0_c.npz`, `emb_identity_ablation/semtype_d256_seed1_c.npz` or `emb_uofam/complex_d512_s42.npz` (built by `kg_embedding/build_identity_npz.py` and `kg_embedding/configs/commands.sh`) |
| KGF with ComplEx / combined embeddings (n2c2 2010, no cross-fitting) | as KGF, with `--kg_emb` set to `complex_d512_s42.npz` / `combo_rgcn2_d256+complex_d512_s42.npz` and without `--kg_crossfit` |

`--soft_kg_min_score θ`: in soft matching, a word whose cosine similarity to the nearest term is below θ receives no KG node, like an unmatched word. We use θ = 0.7, selected on the training and development sets by maximising the mean Youden index over ViMedNER, ViMQ and En-ViMedNER.

All runs use `--o_weight 0.2 --dropout 0.5 --epochs 60 --patience 8` and the three seeds 7, 42, 88. `scheduler.py` always adds `--no_umls`. The full list of 54 runs (18 configurations × 3 seeds) is in `configs/paper_plan.template.json`.

```bash
export PROJECT_ROOT=/path/to/root
python make_plan.py > plan.json
python scheduler.py --plan plan.json --state state.json
```

The result of each run is written to `$PROJECT_ROOT/experiments/transition_ner/checkpoints_span/<tag>_results.json`. These files contain the test precision, recall and F1 of each run.

## Term encoder f_φ

`models/phobert_kgi_warmstart_contrastive` is the term encoder f_φ used for soft matching. It is trained in two stages from `vinai/phobert-base`: (1) MLM + triple classification for 15 epochs, (2) starting from the stage 1 model, an added contrastive objective on synonym pairs for 3 epochs.

```bash
KG=$PROJECT_ROOT/UnifiedKG/ViUnifiedKG
python build_kgi_pretrain_data.py --kg $KG --n_triples 300000 --out_dir $PROJECT_ROOT/outputs/kgi_data
python build_contrastive_pairs.py --kg $KG --n_pairs 200000 --out_dir $PROJECT_ROOT/outputs/kgi_data
python kgi_pretrain.py --data_dir $PROJECT_ROOT/outputs/kgi_data --out_dir $PROJECT_ROOT/models/phobert_kgi_15ep --epochs 15
python kgi_pretrain.py --base $PROJECT_ROOT/models/phobert_kgi_15ep --data_dir $PROJECT_ROOT/outputs/kgi_data \
    --contrastive_pairs $PROJECT_ROOT/outputs/kgi_data/contrastive_pairs.jsonl \
    --out_dir $PROJECT_ROOT/models/phobert_kgi_warmstart_contrastive --epochs 3
```

The MLM corpus contains only sentences of the training and development sets. `build_kgi_pretrain_data.py` must be run from the `ner/` directory because it uses `config.py`.

## Soft-matching threshold

`dump_soft.py` stores the soft matches of the training, development and test sets with their scores, and `choose_tau.py` selects τ on the training and development sets only, by maximising the mean Youden index over ViMedNER, ViMQ and En-ViMedNER.

```bash
mkdir -p $PROJECT_ROOT/outputs/soft_threshold
for d in vimedner_corrected vimq envimedner; do python dump_soft.py --ds $d --gpu 0; done
python choose_tau.py
```
