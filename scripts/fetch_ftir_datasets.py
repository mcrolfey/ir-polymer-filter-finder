"""Download open FTIR polymer datasets (uncalibrated: no sample thickness -> ranking-only entries).

    python -I scripts/fetch_ftir_datasets.py [--only NAME ...]

Each dataset goes into its own folder under data/raw/ (git-ignored). Archives are extracted
with path-traversal checks; nothing inside them is executed.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS = {
    # name: (folder, [(url, filename, md5 or None)], licence, citation)
    "ftir_plastics": ("ftir_plastics", [
        ("https://zenodo.org/records/10736650/files/FTIR-PLASTIC.zip?download=1", "FTIR-PLASTIC.zip",
         "0dfb93a43e9858aba927cb90e1b6abe2")],
        "CC-BY-4.0", "FTIR-Plastics dataset, Zenodo doi:10.5281/zenodo.10736650 (Data in Brief, 2024)"),
    "kozloski_dryad": ("kozloski_dryad", [
        ("https://datadryad.org/api/v2/files/3668805/download", "Test_spectra_library.zip", None),
        ("https://datadryad.org/api/v2/files/3668811/download", "README.md", None),
        ("https://datadryad.org/api/v2/files/3668806/download", "Biofouled_spectra_library.zip", None)],
        "CC0-1.0 (Dryad)", "Kozloski et al. 2024, uFTIR test spectra, Dryad doi:10.5061/dryad.f1vhhmh59"),
    "penso": ("penso_ftir", [
        ("https://zenodo.org/records/19355069/files/MariaPenso/FTIR_Spectra-v1.0.zip?download=1",
         "FTIR_Spectra-v1.0.zip", "5c12f53779985bfd711fdd3d111b86a5")],
        "CC-BY-4.0", "M. Penso, FTIR_Spectra v1.0, Zenodo doi:10.5281/zenodo.19355069"),
}


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "ir-filter-fetch/0.1"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(zpath: Path, out: Path) -> int:
    out = out.resolve()
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            target = (out / m.filename).resolve()
            if not str(target).startswith(str(out)):
                raise RuntimeError(f"Unsafe path in archive: {m.filename}")
            if m.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(DATASETS))
    names = ap.parse_args().only or list(DATASETS)
    for name in names:
        folder, files, licence, cite = DATASETS[name]
        d = RAW / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / "SOURCE.txt").write_text(f"{cite}\nLicence: {licence}\n", encoding="utf-8")
        for url, fname, md5 in files:
            dest = d / fname
            if not dest.exists() and name in ("kozloski_dryad", "kozloski_biofouled"):
                print(f"skip {name}/{fname}: Dryad needs a browser download (bot check); save it to {d}")
                continue
            if not dest.exists():
                print(f"downloading {name}/{fname} ...", flush=True)
                _download(url, dest)
            if md5 and _md5(dest) != md5:
                print(f"FAIL {fname}: md5 mismatch", file=sys.stderr)
                return 1
            print(f"ok   {name}/{fname} ({dest.stat().st_size / 1e6:.1f} MB)")
            if fname.endswith(".zip"):
                out = d / "extracted"
                if not out.exists():
                    print(f"     extracted {_safe_extract(dest, out)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
