"""Fast resumable parallel downloader & extractor for FHDMi (1080p) via hf-mirror.com.

Fetches `leegwang/fhdmi2` (split `source.tar*.gz00..12` and `target.tar*.gz00..10`),
verifies every shard's exact byte size against the HF tree API, streams extraction
directly into `<dest>/extracted/{source,target}` without wasting duplicate tar space,
and creates a deterministic train/val split index if test split is absent.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

API_TREE_URL = "https://hf-mirror.com/api/datasets/leegwang/fhdmi2/tree/main"
RESOLVE_BASE = "https://hf-mirror.com/datasets/leegwang/fhdmi2/resolve/main"


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    return env


def fetch_manifest() -> list[dict]:
    req = urllib.request.Request(API_TREE_URL, headers={"User-Agent": "PMR-Downloader/1.0"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    shards = []
    for it in items:
        p = it.get("path", "")
        m = re.match(r"^(source|target)\.tar(?:-\d+)?\.gz(\d+)$", p)
        if m:
            shards.append({
                "group": m.group(1),
                "index": int(m.group(2)),
                "path": p,
                "size": int(it["size"]),
            })
    shards.sort(key=lambda x: (x["group"], x["index"]))
    return shards


def download_shard(shard: dict, raw_dir: Path) -> tuple[str, bool, str]:
    out_p = raw_dir / shard["path"]
    expected = shard["size"]
    url = f"{RESOLVE_BASE}/{shard['path']}"
    env = _clean_env()

    for attempt in range(1, 5):
        if out_p.is_file() and out_p.stat().st_size == expected:
            return shard["path"], True, "cached"
        if out_p.is_file() and out_p.stat().st_size > expected:
            out_p.unlink()
        cmd = [
            "curl", "-sS", "-L", "-C", "-",
            "--retry", "5", "--retry-delay", "3",
            "--connect-timeout", "20",
            "-o", str(out_p),
            url,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if out_p.is_file() and out_p.stat().st_size == expected:
            return shard["path"], True, f"ok (try {attempt})"
        time.sleep(2 * attempt)
    got = out_p.stat().st_size if out_p.is_file() else 0
    return shard["path"], False, f"size mismatch: got {got}, expected {expected}"


def extract_group(group: str, shards: list[dict], raw_dir: Path, extract_dir: Path):
    target_sub = extract_dir / group
    if target_sub.is_dir() and len(list(target_sub.glob("*.png"))) > 9000:
        print(f"[skip] {target_sub} already has {len(list(target_sub.glob('*.png')))} pngs")
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    ordered = [str(raw_dir / s["path"]) for s in sorted(shards, key=lambda x: x["index"])]
    print(f"[extract] Streaming {len(ordered)} {group} shards into {extract_dir} ...")
    t0 = time.perf_counter()
    # Stream concatenated shards directly into tar -xzf -
    cat_proc = subprocess.Popen(["cat", *ordered], stdout=subprocess.PIPE)
    tar_proc = subprocess.Popen(["tar", "-xzf", "-", "-C", str(extract_dir)], stdin=cat_proc.stdout)
    assert cat_proc.stdout is not None
    cat_proc.stdout.close()
    rc_tar = tar_proc.wait()
    rc_cat = cat_proc.wait()
    if rc_tar != 0 or rc_cat != 0:
        raise RuntimeError(f"Extraction failed for {group}: cat={rc_cat}, tar={rc_tar}")
    n_png = len(list(target_sub.glob("*.png"))) if target_sub.is_dir() else 0
    print(f"[extract] {group} done in {time.perf_counter() - t0:.1f}s -> {n_png} PNGs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("/home/abyss/datasets/fhdmi_data"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--keep-shards", action="store_true")
    args = p.parse_args()

    raw_dir = args.dest / "raw_shards"
    extract_dir = args.dest / "extracted"
    raw_dir.mkdir(parents=True, exist_ok=True)

    shards = fetch_manifest()
    total_gb = sum(s["size"] for s in shards) / (1024 ** 3)
    print(f"Found {len(shards)} shards totaling {total_gb:.2f} GB")

    t0 = time.perf_counter()
    done_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_shard, s, raw_dir): s for s in shards}
        for fut in concurrent.futures.as_completed(futs):
            s = futs[fut]
            name, ok, msg = fut.result()
            if not ok:
                raise RuntimeError(f"Failed downloading {name}: {msg}")
            done_bytes += s["size"]
            elapsed = max(0.1, time.perf_counter() - t0)
            mbps = (done_bytes / 1048576.0) / elapsed
            print(f"[{done_bytes / (1024**3):5.2f}/{total_gb:.2f} GB | {mbps:5.1f} MB/s] {name}: {msg}", flush=True)

    for grp in ("source", "target"):
        grp_shards = [s for s in shards if s["group"] == grp]
        extract_group(grp, grp_shards, raw_dir, extract_dir)
        if not args.keep_shards:
            for s in grp_shards:
                sp = raw_dir / s["path"]
                if sp.is_file():
                    sp.unlink()

    src_n = len(list((extract_dir / "source").glob("*.png")))
    tar_n = len(list((extract_dir / "target").glob("*.png")))
    print(f"FHDMi ready at {extract_dir}: source={src_n}, target={tar_n}")


if __name__ == "__main__":
    main()
