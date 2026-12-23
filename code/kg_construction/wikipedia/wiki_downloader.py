"""Download the Vietnamese Wikipedia dump (config.WIKI_DUMP_URL)."""
import requests
from pathlib import Path
from tqdm import tqdm


def is_downloaded(dest: Path) -> bool:
    return dest.exists() and dest.stat().st_size > 0


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_downloaded(dest):
        print(f"[downloader] Already exists: {dest}")
        return dest

    print(f"[downloader] Downloading {url} → {dest}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    return dest


if __name__ == "__main__":
    from config import WIKI_DUMP_URL, WIKI_DUMP_FILE
    download(WIKI_DUMP_URL, WIKI_DUMP_FILE)
    print(f"Done: {WIKI_DUMP_FILE.stat().st_size / 1e6:.1f} MB")
