"""Create a lightweight ZIP bundle ready to upload to Google Drive for Colab Pro.

Packages ONLY source code, configs, tests, notebook, the cleaned corpus, human
dev/test splits, and local BM25 baseline outputs (excludes .venv, caches, PDFs,
and checkpoints) so uploading to Google Drive takes just a few seconds.

Usage:
    python scripts/package_for_colab.py --output NLP_Darija_Colab_Bundle.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

INCLUDE_FILES = [
    "pyproject.toml",
    "requirements.txt",
    "requirements-gpu.txt",
    "README.md",
    "configs/default.yaml",
    "configs/sources.yaml",
    "notebooks/colab_pro_runner.ipynb",
    "data/processed/articles.jsonl",
    "data/raw/collection_audit.json",
    "data/queries/dev_human.jsonl",
    "data/queries/test_human.jsonl",
]

INCLUDE_DIRS = [
    "src",
    "scripts",
    "tests",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bundle project files cleanly for Google Colab Pro.")
    parser.add_argument("--output", default="NLP_Darija_Colab_Bundle.zip", help="Output ZIP filename.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(".").resolve()
    out_zip = root / args.output

    added: list[str] = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            path = root / rel
            if path.exists():
                zf.write(path, arcname=rel)
                added.append(rel)

        # Include local BM25 dev result JSONs so Colab can compare dense models against them directly.
        for res_file in sorted((root / "results").glob("bm25_*_dev.json")):
            rel = res_file.relative_to(root).as_posix()
            zf.write(res_file, arcname=rel)
            added.append(rel)

        for folder in INCLUDE_DIRS:
            for file_path in sorted((root / folder).rglob("*")):
                if not file_path.is_file():
                    continue
                if "__pycache__" in file_path.parts or file_path.suffix in {".pyc", ".pyo"}:
                    continue
                rel = file_path.relative_to(root).as_posix()
                zf.write(file_path, arcname=rel)
                added.append(rel)

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Created Colab bundle -> {out_zip.name} ({len(added)} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
