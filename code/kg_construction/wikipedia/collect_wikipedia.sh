#!/bin/bash
# Stage 1, Vietnamese Wikipedia: download the dump, select medical articles and parse them into sections.
# Requires PROJECT_ROOT. Section units paired with English articles are then built and sent to glm_extract.py.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY -c "from config import WIKI_DUMP_URL, WIKI_DUMP_FILE; from wiki_downloader import download; download(WIKI_DUMP_URL, WIKI_DUMP_FILE)"
$PY -c "from config import WIKI_DUMP_FILE, FILTERED_DIR, BATCH_SIZE; from wiki_filter import filter_dump; print(filter_dump(WIKI_DUMP_FILE, FILTERED_DIR, batch_size=BATCH_SIZE))"
$PY -c "from config import FILTERED_DIR, PARSED_DIR, BATCH_SIZE; from wiki_parser import parse_all; print(parse_all(FILTERED_DIR, PARSED_DIR, batch_size=BATCH_SIZE))"
