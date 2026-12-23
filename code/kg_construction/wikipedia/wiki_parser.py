"""Parse the selected articles into introduction, sections and infobox, written in batches to config.PARSED_DIR."""
import json
import re
from pathlib import Path

import mwparserfromhell
from tqdm import tqdm

from config import BATCH_SIZE


def _clean_text(wikicode) -> str:
    text = wikicode.strip_code(normalize=True, collapse=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_infobox(wikicode) -> dict | None:
    templates = wikicode.filter_templates()
    for t in templates:
        name = t.name.strip().lower()
        if "infobox" in name or "hộp thông tin" in name or "infobox y" in name:
            fields = {}
            for param in t.params:
                key = param.name.strip().lower().replace(" ", "_")
                val = _clean_text(param.value).strip()
                if val and val not in ("?", "-", ""):
                    fields[key] = val
            return {"template": t.name.strip(), "fields": fields}
    return None


def _parse_sections(wikicode) -> list[dict]:
    sections = []
    current_title = None
    current_parts = []

    for node in wikicode.nodes:
        if isinstance(node, mwparserfromhell.nodes.heading.Heading):
            if current_title is not None:
                text = _clean_text(
                    mwparserfromhell.parse("".join(str(p) for p in current_parts))
                )
                if text.strip():
                    sections.append({"title": current_title, "text": text.strip()})
            current_title = _clean_text(node.title).strip()
            current_parts = []
        else:
            current_parts.append(node)

    if current_title and current_parts:
        text = _clean_text(
            mwparserfromhell.parse("".join(str(p) for p in current_parts))
        )
        if text.strip():
            sections.append({"title": current_title, "text": text.strip()})

    return sections


def parse_article(record: dict) -> dict:
    wikitext = record.get("wikitext", "")
    wikicode = mwparserfromhell.parse(wikitext)

    infobox = _parse_infobox(wikicode)
    sections = _parse_sections(wikicode)

    intro_parts = []
    for node in wikicode.nodes:
        if isinstance(node, mwparserfromhell.nodes.heading.Heading):
            break
        intro_parts.append(node)
    intro = _clean_text(
        mwparserfromhell.parse("".join(str(p) for p in intro_parts))
    )

    return {
        "page_id": record["page_id"],
        "title": record["title"],
        "categories": record.get("categories", []),
        "infobox": infobox,
        "intro": intro,
        "sections": sections,
    }


def parse_all(input_dir: Path, output_dir: Path, batch_size: int = BATCH_SIZE) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    batch_idx = 0
    batch_count = 0
    fout = None
    input_files = sorted(input_dir.glob("filtered_*.jsonl"))
    try:
        for input_path in input_files:
            with open(input_path, encoding="utf-8") as fin:
                for line in tqdm(fin, desc=f"Parsing {input_path.name}"):
                    record = json.loads(line)
                    parsed = parse_article(record)
                    if fout is None or batch_count >= batch_size:
                        if fout is not None:
                            fout.close()
                        out_path = output_dir / f"parsed_{batch_idx:03d}.jsonl"
                        fout = open(out_path, "w", encoding="utf-8")
                        batch_idx += 1
                        batch_count = 0
                    fout.write(json.dumps(parsed, ensure_ascii=False) + "\n")
                    count += 1
                    batch_count += 1
    finally:
        if fout is not None:
            fout.close()
    return count


if __name__ == "__main__":
    from config import FILTERED_DIR, PARSED_DIR
    n = parse_all(FILTERED_DIR, PARSED_DIR)
    print(f"Parsed {n} articles → {PARSED_DIR}")
