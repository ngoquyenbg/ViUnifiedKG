# ViUnifiedKG: evaluation data, predictions and results

Evaluation data and model predictions used with ViUnifiedKG.

## Files

| Directory | Content |
|---|---|
| `corrected/vimedner/` | ViMedNER with corrected labels (`train`, `dev`, `test`), and `el_test.jsonl`, the entity linking test set (ViMedNER test mentions with gold UMLS CUIs) |
| `corrected/vimq/` | ViMQ with corrected labels (`train`, `dev`, `test`) |
| `translated/bc5cdr/` | Vietnamese translation of BC5CDR, as windows of consecutive sentences with chemical and disease mentions, MeSH codes and concept-level CID relations |
| `translated/ncbi_disease/` | Vietnamese translation of NCBI-disease, as segments with disease mentions and MeSH/OMIM codes |
| `predictions/joint/` | Test-set predictions of the joint NER–RE model on BC5CDR and NCBI-disease, without (`nokg`) and with (`kg`) the KG, seeds 7, 42, 123, last epoch |
| `predictions/el/` | Entity linking predictions (candidate CUIs, prediction, gold) on ViMedNER, on ViMedNER with candidate names only, and on BC5CDR and NCBI-disease |

All text is word-segmented with VnCoreNLP (syllables of a word joined by `_`). Entity spans are given as word indices.

## Original datasets

ViMQ (Huy et al., 2021), ViMedNER (Duong et al., 2024), BC5CDR (Li et al., 2016) and NCBI-disease (Doğan et al., 2014) belong to their authors. Please cite the original publications when using these files. The BC5CDR and NCBI-disease translations were produced with Qwen3.8-27B.

## Not included

n2c2 2010, n2c2 2018 (MIMIC-III), DDI and the ADE corpus translations, En-ViMedNER and VietMed-NER, for licence reasons. The MeSH-to-CUI mapping used for entity linking on BC5CDR and NCBI-disease comes from the UMLS MRCONSO table (rows with SAB = MSH) and is not redistributed.

## Licence

CC BY 4.0 for the files produced in this work, subject to the terms of the original datasets.
