"""Download and extract machine types from the DCASE 2025 Task 2 development dataset (Zenodo).

Source: https://zenodo.org/records/15097779 (DOI 10.5281/zenodo.15097779), licence CC BY-NC-SA 4.0
(non-commercial use with attribution; fine for a personal project, cite the dataset).

Each archive is checked against its published MD5, then extracted into its own folder
data/raw/<machine>/, with a path check so nothing can be written outside that folder.

Usage:
    python scripts/download_dcase.py fan valve bearing
    python scripts/download_dcase.py --list
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = "https://zenodo.org/api/records/15097779/files/{name}/content"
# file -> (size in bytes, md5), from the Zenodo record API (checked 2026-11-26)
FILES = {
    "fan": ("dev_fan.zip", 356.0, "61b6aae6d5ebb8cb937faa86741fbf47"),
    "valve": ("dev_valve.zip", 261.7, "5640c0dc03982107ef354fe9480c9a83"),
    "bearing": ("dev_bearing.zip", 273.6, "b3a13693b69b477ce814db8b40783955"),
    "slider": ("dev_slider.zip", 300.6, "6c1f2d2ef0bc1a960db5938adb8425d1"),
    "gearbox": ("dev_gearbox.zip", 336.6, "9542948d980fd575426f60f2a41060b8"),
    "ToyCar": ("dev_ToyCar.zip", 452.3, "16bd2069065281ea7ac0e96894f8592c"),
    "ToyTrain": ("dev_ToyTrain.zip", 381.3, "c2524ff503bc1631ca308dc840bc5010"),
}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def safe_extract(zip_path: Path, out_dir: Path) -> int:
    """Extract only .wav/.csv files, refusing any member that would land outside out_dir."""
    out_dir = out_dir.resolve()
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            if m.is_dir() or not m.filename.lower().endswith((".wav", ".csv")):
                continue
            target = (out_dir / m.filename).resolve()
            if out_dir not in target.parents:
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="*", help=f"any of: {', '.join(FILES)}")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.machines:
        for k, (name, mb, _) in FILES.items():
            print(f"{k:9s} {name:18s} {mb:6.1f} MB")
        return
    unknown = [m for m in args.machines if m not in FILES]
    if unknown:
        sys.exit(f"unknown machine type(s): {unknown}")
    zips, raw = ROOT / "data" / "zips", ROOT / "data" / "raw"
    zips.mkdir(parents=True, exist_ok=True)
    for m in args.machines:
        name, mb, md5 = FILES[m]
        zp = zips / name
        if zp.exists() and md5sum(zp) == md5:
            print(f"{name}: already downloaded")
        else:
            print(f"{name}: downloading ({mb} MB)")
            download(RECORD.format(name=name), zp)
            got = md5sum(zp)
            if got != md5:
                zp.unlink()
                sys.exit(f"{name}: MD5 mismatch ({got} != {md5}); file deleted")
        out = raw / m
        if out.exists() and any(out.rglob("*.wav")):
            print(f"{name}: already extracted to {out}")
            continue
        n = safe_extract(zp, out)
        print(f"{name}: extracted {n} files to {out}")


if __name__ == "__main__":
    main()
