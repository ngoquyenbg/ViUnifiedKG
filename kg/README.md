# ViUnifiedKG, open subset

> **On GitHub:** the graph files described below are not stored in the repository. Download `ViUnifiedKG-open.zip` from the Releases page of this repository.

Open subset of ViUnifiedKG, a bilingual Vietnamese–English biomedical knowledge graph.

## Content

The subset contains the part of the graph that comes from open sources (Vietnamese Wikipedia, Wikidata, VietMedKG). It contains no UMLS content.

| | Count |
|---|---|
| Nodes | 79,796 |
| Edges | 280,044 |
| Relation labels | 25 |

- A node is included if it comes from at least one open source.
- A Vietnamese or English term is included only if it appears in the open source data in `sources/`.
- An edge is included if it comes from an open source and both of its nodes are included.
- UMLS CUIs are given only as identifiers, without UMLS names, definitions or semantic types.

Content derived from UMLS (concepts added through UMLS, their names and Vietnamese translations, and UMLS relations) accounts for about 77% of the nodes and 91% of the edges of the full graph. It can be rebuilt by UMLS licensees with the code in `code/kg_construction/`.

## Files

| File | Content |
|---|---|
| `kg/nodes.jsonl`, `kg/edges.jsonl` | Nodes and edges, one JSON object per line (see `SCHEMA.md`) |
| `kg/nodes.tsv`, `kg/edges.tsv` | Main fields of nodes and edges in tab-separated form (multiple values separated by `|`) |
| `kg/kg.ttl` | The graph in RDF Turtle |
| `kg/stats.json` | Counts by relation label and entity type |
| `sources/wikipedia_sections.jsonl` | Sections of the Vietnamese Wikipedia medical articles with the corresponding English section |
| `sources/wikipedia_triples.jsonl` | Entities and relation triples extracted from these sections with GLM-5.2 |
| `sources/wikidata_records.jsonl` | Wikidata entities and relations collected with SPARQL |

## Licence

CC BY-SA 4.0, because the Wikipedia-derived content (sections, extracted triples, node terms) is licensed under CC BY-SA 4.0. Wikidata content is CC0. VietMedKG content is redistributed under the terms of its repository (MIT).

## Citation

`TODO`
