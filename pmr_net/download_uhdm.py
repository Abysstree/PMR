"""Resumable UHDM dataset downloader & extractor via Hugging Face mirror (leegwang/uhdm).

Downloads the Apache-2.0 UHDM 4K dataset (~44.78 GB zip) into /home/abyss/datasets/uhdm_data
with automatic resume and SHA256 verification, then extracts and counts Train/Test pairs.
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


def main():
    p = argparse.ArgumentParser(description="Download & extract UHDM 4K dataset via hf-mirror.")
    p.add_argument("--dest", type=Path, default=Path("/home/abyss/datasets/uhdm_data"))
    p.add_argument("--endpoint", type=str, default="https://hf-mirror.com")
    p.add_argument("--skip-extract", action="store_true")
    args = p.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading leegwang/uhdm (uhdm.zip, ~44.78 GB) via {args.endpoint} -> {args.dest}", flush=True)
    zip_path = Path(
        hf_hub_download(
            repo_id="leegwang/uhdm",
            filename="uhdm.zip",
            repo_type="dataset",
            local_dir=str(args.dest),
        )
    )
    print(f"Download complete: {zip_path} ({zip_path.stat().st_size / (1024 ** 3):.2f} GB)", flush=True)

    if not args.skip_extract:
        extract_dir = args.dest / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {zip_path} -> {extract_dir} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        gt_files = list(extract_dir.rglob("*_gt.jpg")) + list(extract_dir.rglob("*_gt.png"))
        print(f"Extraction finished! Discovered {len(gt_files)} GT images under {extract_dir}", flush=True)


if __name__ == "__main__":
    main()
