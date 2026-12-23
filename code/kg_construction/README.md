# Construction of ViUnifiedKG

Code of the main stages of graph construction. Scripts are grouped by stage below. The number in the name of each script in `unified/` gives the order in which the scripts are run. Each script has a docstring describing its input, output and usage.

## Stage 1: data collection

| Script | Purpose |
|---|---|
| `wikipedia/collect_wikipedia.sh` (`config.py`, `wiki_downloader.py`, `wiki_filter.py`, `wiki_parser.py`) | Download the Vietnamese Wikipedia dump, select about 7,400 medical articles and parse them into sections |
| `wikipedia/glm_extract.py` (`prompts/extraction_prompt.txt`) | Extraction of entities and relation triples from each section with GLM-5.2, with the English section as bilingual context |
| `vietmedkg/build_vietmedkg_paper_schema.py` | Conversion of the VietMedKG disease table into nodes and edges, one node per column value |
| `vietmedkg/extract_prevention_entities.py` | Extraction of the entities of the free-text prevention column with GLM-5.2 |
| `vietmedkg/translate_terms_glm.py` | English terms for the VietMedKG nodes (queries for UMLS linking) |

The section units of the Wikipedia articles paired with the English articles (`$PROJECT_ROOT/ViMedKGWiki/wikipedia_sections/sections.jsonl`) and the Wikidata records (`data/triples/triples_raw_wikidata.jsonl`) are provided in `sources/` of the release asset `ViUnifiedKG-open.zip` instead of the scripts that downloaded them, so the collection can start from these files.

## Stage 2: linking entities to UMLS

| Script | Purpose |
|---|---|
| `wikipedia/entity_linking.py` | Linking procedure adapted from NSSC: MeSH code mapping, UMLS search, string similarity filter (0.80), closed-set disambiguation with GLM-5.2, query reformulation. Run with `--source wikidata --no-llm` for Wikidata entities |
| `wikipedia/flatten_link_triples.py` | Flattening of the Wikipedia triples and linking of their entities |
| `vietmedkg/link_vietmedkg_cui.py` | Linking of the VietMedKG nodes |

## Stage 3: merging and quality control

| Script | Purpose |
|---|---|
| `unified/step01_vietmedkg_schema.py`, `unified/step02_vietmedkg_linked.py` | VietMedKG graph with prevention entities and CUIs, disease nodes with the same CUI merged |
| `unified/step03_merge_sources.py` (`build_unified_graph.py`, `wikipedia/build_graph.py`) | Merging of the three sources by CUI, with the CUI of each term chosen by voting over sources |
| `unified/step06_entity_types.py` | Entity types of Wikidata nodes set from the UMLS semantic type of their CUI |
| `unified/step07_select_links.py`, `unified/step08_verify_links.py`, `unified/step09_verify_links_overlap.py`, `unified/step10_apply_link_corrections.py` | Selection of suspicious links, assessment and replacement proposals by GLM-5.2, and acceptance of a replacement only when its UMLS name matches the concept |

## Stage 4: expansion through UMLS

| Script | Purpose |
|---|---|
| `unified/step04_umls_expansion.py` | One-hop expansion through MRREL, restricted to seven vocabularies |
| `unified/step05_translate_new_nodes.py`, `unified/step11_apply_translations.py` | Translation of the UMLS preferred names of the new concepts into Vietnamese with GLM-5.2 |
| `unified/step12_ner_enrichment.py` | Entities of the NER training sets added as terms or nodes |
| `unified/step13_densification.py` | Densification: MRREL relations between nodes already in the graph |
| `unified/step14_build_mrrel_lookup.py`, `unified/step15_relation_normalisation.py` (`relation_mapping_decisions.py`) | Relation normalisation: MRREL statements of every UMLS edge read with their direction, mapped to the 32 schema labels and merged |

## Quality assessment

`validation/run_validation.sh <graph dir> <work dir>` exports the graph to N-Triples (`export_nt.py`), validates it against the 27 SHACL shapes in `validation/shapes/UnifiedKG.ttl` with Trav-SHACL (`run_travshacl.py`, cross-checked by `ref_check.py`), mines rules with AMIE 3 (`amie2vanilla.py`) and validates the graph extended with the rule predictions (`vanilla_driver.py`, PCA confidence threshold 0.75).

## Requirements and paths

- Relation normalisation reads the MRREL lookup built by `python unified/step14_build_mrrel_lookup.py $PROJECT_ROOT/UnifiedKG/ViUnifiedKG_before_relmap $PROJECT_ROOT/UMLS/downloads/MRREL.RRF $PROJECT_ROOT/outputs/relmap/lookup.jsonl.gz`.
- All paths are relative to `PROJECT_ROOT`. Intermediate graphs are written under `$PROJECT_ROOT/UnifiedKG/build/` (`full/`, `dedup/cui_only/`, `dedup/umls_expanded/`, `dedup/ner_enriched/`). The input of relation normalisation is `UnifiedKG/ViUnifiedKG_before_relmap/` and its output is the graph `UnifiedKG/ViUnifiedKG/` used by the experiments.
- UMLS: a UMLS licence and the files `MRCONSO.RRF`, `MRREL.RRF` and `MRSTY.RRF` under `$PROJECT_ROOT/UMLS/downloads/`. `entity_linking.py` uses the UMLS Terminology Services API with the key in `UMLS_API_KEY`.
- VietMedKG: the translated disease table from the VietMedKG repository (HySonLab/VietMedKG) under `$PROJECT_ROOT/VietMedKG/`.
- GLM-5.2: the scripts with `--key-file` read the API key from a file, the others read `LLM_API_KEY` (and `LLM_API_URL`).
- `prompts/extraction_prompt.txt` is read from `$PROJECT_ROOT/ViMedKGWiki/prompts/`.
- VANILLA: a clone of the VANILLA repository in `VANILLA_DIR`, Trav-SHACL and AMIE 3 (`AMIE_JAR`).
- Python packages in addition to `requirements.txt`: `rdflib` (validation only).
