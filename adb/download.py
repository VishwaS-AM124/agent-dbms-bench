"""Download BIRD Mini-Dev: questions (Hugging Face, 2026 revision) and the 11 SQLite databases.

    python -m adb.download            # ~800 MB zip, extracted to DATA_DIR/bird/sqlite
    python -m adb.download --questions-only

The databases come from the official BIRD Mini-Dev package; only the .sqlite files and the
database_description CSVs are extracted. The zip is deleted afterwards unless --keep-zip.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .config import Paths, Settings

QUESTIONS_URL = "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl"
DATABASES_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"

SQLITE_RE = re.compile(r"(?:^|/)dev_databases/([^/]+)/\1\.sqlite$")
DESC_RE = re.compile(r"(?:^|/)dev_databases/([^/]+)/database_description/([^/]+\.csv)$")


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "agent-dbms-bench"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:  # server ignored the range: start over
            have = 0
        total = have + int(r.headers.get("Content-Length") or 0)
        with open(part, "ab" if have else "wb") as f:
            done, last = have, -1
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                pct = int(100 * done / total) if total else 0
                if pct != last and pct % 5 == 0:
                    print(f"  {dest.name}: {pct}% ({done / 1e6:.0f} MB)", flush=True)
                    last = pct
    part.replace(dest)


def extract(zip_path: Path, paths: Paths) -> list[str]:
    dbs = set()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            if "__MACOSX" in name or info.is_dir():
                continue
            if m := SQLITE_RE.search(name):
                db = m.group(1)
                target = paths.sqlite(db)
            elif m := DESC_RE.search(name):
                db = m.group(1)
                target = paths.descriptions(db) / m.group(2)
            else:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            dbs.add(db)
    return sorted(dbs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions-only", action="store_true")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()
    paths = Paths(Settings.from_env().data_dir)
    print(f"DATA_DIR = {paths.root}")
    print("Downloading questions ...")
    fetch(QUESTIONS_URL, paths.questions)
    if args.questions_only:
        return
    zip_path = paths.bird / "minidev.zip"
    if not zip_path.exists():
        print("Downloading databases (~800 MB) ...")
        fetch(DATABASES_URL, zip_path)
    print("Extracting ...")
    dbs = extract(zip_path, paths)
    print(f"Extracted {len(dbs)} databases: {', '.join(dbs)}")
    if not dbs:
        sys.exit("No databases found in the zip; the archive layout may have changed.")
    if not args.keep_zip:
        zip_path.unlink()


if __name__ == "__main__":
    main()
