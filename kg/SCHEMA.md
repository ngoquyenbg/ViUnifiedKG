# Schema of the ViUnifiedKG open subset

## Nodes (`kg/nodes.jsonl`)

| Field | Content |
|---|---|
| `id` | Node identifier. `cui:<CUI>` for nodes linked to UMLS, `qid:<QID>` for Wikidata entities without a CUI, `vi:<term>` for other nodes |
| `cui` | UMLS concept identifier, or null |
| `entity_types` | Entity types of the schema (Disease, Finding, Drug, DiagnosticTest, TherapeuticProcedure, Anatomy, Pathogen, Food, Dish) |
| `vi_terms`, `en_terms` | Vietnamese and English terms of the node |
| `text_en` | Main English name, or null |
| `sources` | Open sources of the node (`wikipedia`, `wikidata`, `vietmedkg`) |
| `qids`, `mesh_ids`, `icd10_codes` | Identifiers from Wikidata |
| `definitions_en_wikidata`, `definitions_vi_wikidata` | Wikidata descriptions |
| `description`, `cause`, `disease_symptom`, `check_method`, `cure_method`, `drug_common`, `nutrition_do_eat`, `disease_prevention`, … | Text attributes of VietMedKG disease nodes |

## Edges (`kg/edges.jsonl`)

| Field | Content |
|---|---|
| `id` | Edge identifier |
| `subject_id`, `object_id` | Node identifiers |
| `relation` | Relation label |
| `sources` | Open sources of the edge |
| `article_title` | Title of the Wikipedia article the edge was extracted from, or null |

## Relation labels

| Label | Edges | Label | Edges |
|---|---|---|---|
| has_finding | 53,774 | is_a | 5,691 |
| treated_by_drug | 36,083 | prevention_mentions_food | 5,540 |
| associated_with | 27,686 | alleviates | 5,529 |
| diagnosed_by | 23,676 | has_diagnostic_marker | 5,374 |
| treated_by_procedure | 18,996 | caused_by | 4,536 |
| dietary_recommendation | 16,318 | prevention_mentions_drug | 4,373 |
| dietary_avoidance | 15,156 | prevention_mentions_procedure | 3,207 |
| affects | 13,081 | dish_recommendation | 3,041 |
| part_of | 9,660 | prevention_mentions_test | 1,944 |
| prevention_mentions_disease | 8,669 | prevention_mentions_pathogen | 1,171 |
| prevention_mentions_anatomy | 8,647 | contraindicated_for | 403 |
| prevention_mentions_finding | 7,289 | prevention_mentions_dish | 190 |
| | | prevention_mentions | 10 |

Each label has a fixed direction. For example, `treated_by_drug` goes from a disease to a drug, and `is_a` from the narrower to the broader concept.

## RDF (`kg/kg.ttl`)

Node IRIs are `http://unifiedkg.org/<id>`. Entity types are classes `kg:<type>`, terms are `rdfs:label` with language tags `vi` and `en`, `kg:cui` gives the CUI, `kg:wikidata` links to the Wikidata entity, and each edge is a triple with predicate `kg:<relation>` (`kg:` = `http://unifiedkg.org/schema/`).
