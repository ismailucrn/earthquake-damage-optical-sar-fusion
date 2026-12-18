"""Download only the Turkey 2023 tiles of BRIGHT (Hugging Face mirror or Zenodo).

Default mode reads each zip's central directory over HTTP range requests
(``remotezip``) and pulls only the members whose name contains the Turkey
prefix: 1,114 tiles, about 5.9 GB uncompressed instead of 13.2 GB of zips. ``--full`` streams the whole zip to
disk first and then extracts the Turkey members (use this on Kaggle/Colab
if range requests fail).

Output layout (what prepare_cache.py expects):
    <out>/pre-event/turkey-earthquake_XXXXXXXX_pre_disaster.tif
    <out>/post-event/turkey-earthquake_XXXXXXXX_post_disaster.tif
    <out>/target/turkey-earthquake_XXXXXXXX_building_damage.tif

Run on the Mac or on Kaggle/Colab; the cloud Claude sandbox cannot reach Zenodo or HF.
    python scripts/download_bright_turkey.py --out data/raw --list-only
    python scripts/download_bright_turkey.py --out data/raw
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

HF_REVISION = "46f202d9520cb0844a6ca4679d016d0d27a6d58c"  # pinned to the commit used for the reported runs, see README
SOURCES = {
    # Hugging Face mirror of the same zips; supports range requests and is the default
    # because Zenodo answers 403 ("unusual traffic") to Kaggle and some home networks.
    "hf": "https://huggingface.co/datasets/Kullervo/BRIGHT/resolve/{revision}/{name}",
    "zenodo": "https://zenodo.org/records/14619797/files/{name}?download=1",
}
ZIPS = {"pre-event": "pre-event.zip", "post-event": "post-event.zip", "target": "target.zip"}
PREFIX = "turkey-earthquake"


def _turkey_members(names: list[str], prefix: str) -> list[str]:
    return [n for n in names if not n.endswith("/") and Path(n).name.startswith(prefix)]


def _extract(zf: zipfile.ZipFile, members: list[str], dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    done = 0
    for i, m in enumerate(members, 1):
        target = dest / Path(m).name  # flatten any folder inside the zip
        if target.exists() and target.stat().st_size == zf.getinfo(m).file_size:
            done += 1
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        with zf.open(m) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        tmp.rename(target)
        done += 1
        if i % 50 == 0 or i == len(members):
            print(f"  {i}/{len(members)}", flush=True)
    return done


def remote_mode(kind: str, url: str, out: Path, prefix: str, list_only: bool) -> None:
    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("pip install remotezip  (or use --full)")
    with RemoteZip(url) as zf:
        names = zf.namelist()
        members = _turkey_members(names, prefix)
        size = sum(zf.getinfo(m).file_size for m in members) / 1e9
        print(f"{kind}: {len(members)} of {len(names)} members match '{prefix}' ({size:.2f} GB)")
        if not members:
            sample = [n for n in names if not n.endswith("/")][:5]
            print(f"  no match; first names in zip: {sample}")
            return
        print(f"  example: {members[0]}")
        if not list_only:
            _extract(zf, members, out / kind)


def full_mode(kind: str, url: str, out: Path, prefix: str, keep_zip: bool) -> None:
    zpath = out / "_zips" / ZIPS[kind]
    zpath.parent.mkdir(parents=True, exist_ok=True)
    if not zpath.exists():
        print(f"{kind}: downloading full zip to {zpath}")
        tmp = zpath.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=8 << 20)
        tmp.rename(zpath)
    with zipfile.ZipFile(zpath) as zf:
        members = _turkey_members(zf.namelist(), prefix)
        print(f"{kind}: extracting {len(members)} members")
        _extract(zf, members, out / kind)
    if not keep_zip:
        zpath.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--prefix", default=PREFIX)
    ap.add_argument("--only", choices=list(ZIPS), nargs="*", help="subset of archives (default: all)")
    ap.add_argument("--source", choices=list(SOURCES), default="hf", help="download mirror (default: hf)")
    ap.add_argument("--revision", default=HF_REVISION,
                    help="Hugging Face dataset revision (commit hash) for reproducibility; 'main' for the latest")
    ap.add_argument("--list-only", action="store_true", help="print member counts and sizes, download nothing")
    ap.add_argument("--full", action="store_true", help="download whole zips instead of range requests")
    ap.add_argument("--keep-zip", action="store_true", help="with --full, keep the zip after extraction")
    args = ap.parse_args()

    out = Path(args.out)
    # target first: it is tiny and confirms the prefix before the big downloads
    for kind in ["target", "post-event", "pre-event"]:
        if args.only and kind not in args.only:
            continue
        url = SOURCES[args.source].format(name=ZIPS[kind], revision=args.revision)
        if args.full:
            full_mode(kind, url, out, args.prefix, args.keep_zip)
        else:
            remote_mode(kind, url, out, args.prefix, args.list_only)


if __name__ == "__main__":
    main()
