"""Resumable UHDM 4K dataset downloader & extractor via hf-mirror direct HTTP stream.

Uses direct `curl -C - -L` (bypassing hf-xet token 429 rate limits on hf-mirror) with
automatic retries and resume, then extracts uhdm.zip and counts Train/Test pairs.
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

UHDM_URL = "https://hf-mirror.com/datasets/leegwang/uhdm/resolve/main/uhdm.zip"
EXPECTED_SIZE = 48081935938


def main():
    p = argparse.ArgumentParser(description="Download & extract UHDM 4K dataset via hf-mirror.")
    p.add_argument("--dest", type=Path, default=Path("/home/abyss/datasets/uhdm_data"))
    p.add_argument("--url", type=str, default=UHDM_URL)
    p.add_argument("--skip-extract", action="store_true")
    args = p.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    zip_path = args.dest / "uhdm.zip"

    # Loop with resume (-C -) so even if S3 signed URL expires after 1 hour, it seamlessly continues!
    for attempt in range(1, 15):
        cur = zip_path.stat().st_size if zip_path.exists() else 0
        if cur >= EXPECTED_SIZE:
            print(f"Already downloaded: {zip_path} ({cur / (1024 ** 3):.2f} GB)", flush=True)
            break
        print(
            f"[Attempt {attempt}] Downloading uhdm.zip ({cur / (1024 ** 3):.2f} / {EXPECTED_SIZE / (1024 ** 3):.2f} GB) -> {zip_path}",
            flush=True,
        )
        cmd = [
            "curl",
            "-L",
            "-C", "-",
            "--retry", "5",
            "--retry-delay", "5",
            "--connect-timeout", "20",
            "--speed-time", "30",
            "--speed-limit", "10240",
            "-o", str(zip_path),
            args.url,
        ]
        rc = subprocess.run(cmd).returncode
        cur = zip_path.stat().st_size if zip_path.exists() else 0
        if rc == 0 and cur >= EXPECTED_SIZE:
            break
        print(f"curl exited with rc={rc} at {cur / (1024 ** 3):.2f} GB; retrying with resume...", flush=True)

    final_sz = zip_path.stat().st_size if zip_path.exists() else 0
    if final_sz < EXPECTED_SIZE:
        raise RuntimeError(f"Incomplete download: {final_sz} / {EXPECTED_SIZE} bytes")
    print(f"Download verified: {zip_path} ({final_sz / (1024 ** 3):.2f} GB)", flush=True)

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
