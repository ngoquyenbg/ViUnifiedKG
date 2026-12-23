# ViUnifiedKG

ViUnifiedKG is a bilingual Vietnamese–English biomedical knowledge graph built from Vietnamese Wikipedia, Wikidata and VietMedKG, with concepts linked to UMLS identifiers (CUIs).

This repository provides the open part of the graph, the code to build the graph and to use it for Vietnamese medical information extraction (named entity recognition, relation extraction, entity linking), and the evaluation data that can be redistributed.

## Contents

| Path | Content |
|---|---|
| [`code/`](code/) | Code for graph construction, graph embeddings, NER, RE, entity linking, data translation and analyses |
| [`data/`](data/) | Evaluation data and model predictions |
| [`kg/`](kg/) | Description and schema of the open graph |

Each directory has its own README with details.

## Knowledge graph

The graph files are attached to the [Releases](../../releases) page as `ViUnifiedKG-open.zip`. The open graph contains only content from open sources. UMLS CUIs are included as identifiers only.

## Getting started

```bash
pip install -r code/requirements.txt
export PROJECT_ROOT=/path/to/data_and_models
```

Requirements, environment variables and the order of the steps are described in [`code/README.md`](code/README.md). API keys are not included and are read from environment variables.

## Not included

Resources under third-party licences are not redistributed, in particular content derived from UMLS, the n2c2 datasets and their translations, and trained model weights. Users with the corresponding licences can obtain the original resources and regenerate the rest with the code in `code/`.

## Licence

Code under the MIT licence ([`LICENSE`](LICENSE)). Data and graph files are under the licences stated in [`data/README.md`](data/README.md) and [`kg/README.md`](kg/README.md), subject to the terms of the original sources.

## Contact

Ha My Linh, hamylinh@hus.edu.vn
