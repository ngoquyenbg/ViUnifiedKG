"""Select medical articles from the Wikipedia dump by category keywords and minimum length, written in batches
to config.FILTERED_DIR.
"""
import bz2
import json
import re
from pathlib import Path
from typing import Generator

import mwxml
from tqdm import tqdm

from config import MEDICAL_CATEGORIES, STUB_MIN_CHARS, WIKI_DUMP_FILE, FILTERED_DIR, BATCH_SIZE


def _clean_wikitext_quick(text: str) -> str:
    text = re.sub(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\{\{[^}]+\}\}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def is_medical_article(categories: list[str], text: str) -> bool:
    if len(text) < STUB_MIN_CHARS:
        return False
    return any(
        any(kw in cat.lower() for kw in MEDICAL_CATEGORIES)
        for cat in categories
    )


def _extract_categories(wikitext: str) -> list[str]:
    pattern = re.compile(
        r"\[\[(?:Thể loại|Category):([^\]|]+)", re.IGNORECASE
    )
    return [m.group(1).strip() for m in pattern.finditer(wikitext)]


def iter_articles(dump_path: Path) -> Generator[dict, None, None]:
    dump = mwxml.Dump.from_file(bz2.open(str(dump_path), "rb"))
    for page in dump:
        if page.namespace != 0:
            continue
        for revision in page:
            wikitext = revision.text or ""
            categories = _extract_categories(wikitext)
            yield {
                "page_id": page.id,
                "title": page.title,
                "wikitext": wikitext,
                "categories": categories,
            }
            break


def filter_dump(dump_path: Path, output_dir: Path, batch_size: int = BATCH_SIZE) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    batch_idx = 0
    batch_count = 0
    fout = None
    try:
        for article in tqdm(iter_articles(dump_path), desc="Filtering"):
            clean_text = _clean_wikitext_quick(article["wikitext"])
            if is_medical_article(article["categories"], clean_text):
                if fout is None or batch_count >= batch_size:
                    if fout is not None:
                        fout.close()
                    out_path = output_dir / f"filtered_{batch_idx:03d}.jsonl"
                    fout = open(out_path, "w", encoding="utf-8")
                    batch_idx += 1
                    batch_count = 0
                fout.write(json.dumps(article, ensure_ascii=False) + "\n")
                count += 1
                batch_count += 1
    finally:
        if fout is not None:
            fout.close()
    return count


if __name__ == "__main__":
    n = filter_dump(WIKI_DUMP_FILE, FILTERED_DIR)
    print(f"Filtered {n} medical articles → {FILTERED_DIR}")
