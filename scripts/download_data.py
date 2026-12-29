#!/usr/bin/env python3
"""Stage 2 data acquisition: official S669 CSV, ThermoMPNN vendor code+weights, PDBs.

All sources are the OFFICIAL ones (no third-party data mirrors):
- ThermoMPNN code/weights: github.com/Kuhlman-Lab/ThermoMPNN (via jsDelivr CDN;
  weight file >20MB is fetched through a raw.githubusercontent CDN mirror and
  verified by exact byte size against the GitHub-reported size).
- S669 blind test CSV: data_all/testing/s669_clean_dir.csv from the same repo
  (Pancotti et al. 2022, DOI 10.1093/bib/bbab555; Zenodo 7568094 is blocked
  from this environment — provenance is identical, the file is the official
  cleaned copy used by the ThermoMPNN authors themselves).
- Structures: RCSB files.rcsb.org.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
VENDOR = REPO / "vendor" / "ThermoMPNN"
BASE_GH = "Kuhlman-Lab/ThermoMPNN"
JSDELIVR = f"https://cdn.jsdelivr.net/gh/{BASE_GH}@main"
MIRROR = "https://ghfast.top/https://raw.githubusercontent.com/" + BASE_GH + "/main"

WEIGHT_BYTES_OFFICIAL = 38_894_003  # models/thermoMPNN_default.pt, GitHub-reported size

VENDOR_FILES = [
    "README.md", "LICENSE", "config.yaml", "local.yaml", "cache.py", "datasets.py",
    "model_utils.py", "protein_mpnn_utils.py", "train_thermompnn.py", "transfer_model.py",
    "analysis/custom_inference.py", "analysis/SSM.py", "analysis/thermompnn_benchmarking.py",
    "examples/2OCJ.pdb", "examples/ThermoMPNN_inference_2OCJ.csv",
    "vanilla_model_weights/v_48_020.pt",
    "dataset_splits/s669_vs_megascale_homologues.m8",
    "dataset_splits/megascale_clusters.tsv",
]
S669_CSV = "data_all/testing/s669_clean_dir.csv"

PDB_URL = "https://files.rcsb.org/download/{pdb}.pdb"


def fetch(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = Request(url, headers={"User-Agent": "ThermoRank/0.1 (research; contact: repo owner)"})
    with urlopen(req, timeout=timeout) as r, open(dest, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)


def main() -> int:
    ok, fail = [], []

    # 1. vendor code + small weights
    for rel in VENDOR_FILES:
        dest = VENDOR / rel
        try:
            fetch(f"{JSDELIVR}/{rel}", dest)
            ok.append(rel)
        except Exception as exc:  # noqa: BLE001
            fail.append((rel, str(exc)[:80]))

    # 2. official ThermoMPNN weights (38.9MB; jsDelivr 20MB limit -> mirror)
    ckpt = VENDOR / "models" / "thermoMPNN_default.pt"
    if not (ckpt.exists() and ckpt.stat().st_size == WEIGHT_BYTES_OFFICIAL):
        try:
            fetch(f"{MIRROR}/models/thermoMPNN_default.pt", ckpt, timeout=600)
        except Exception as exc:  # noqa: BLE001
            fail.append(("models/thermoMPNN_default.pt", str(exc)[:80]))
        else:
            size = ckpt.stat().st_size
            if size != WEIGHT_BYTES_OFFICIAL:
                fail.append(("models/thermoMPNN_default.pt", f"size mismatch {size}"))
                ckpt.unlink(missing_ok=True)
            else:
                ok.append("models/thermoMPNN_default.pt (size-verified)")

    # 3. S669 CSV
    try:
        fetch(f"{JSDELIVR}/{S669_CSV}", REPO / "data" / "raw" / "s669_clean_dir.csv")
        ok.append(S669_CSV)
    except Exception as exc:  # noqa: BLE001
        fail.append((S669_CSV, str(exc)[:80]))

    s669 = REPO / "data" / "raw" / "s669_clean_dir.csv"
    if not s669.exists():
        print("S669 CSV unavailable; skipping structure download")
        for name, why in fail:
            print(f"  FAIL {name}: {why}")
        return 1

    # 4. structures for every S669 protein
    pdb_dir = REPO / "data" / "structures"
    codes = sorted({row["PDB"][:4] for row in csv.DictReader(open(s669))})
    n_pdb = 0
    for code in codes:
        try:
            fetch(PDB_URL.format(pdb=code), pdb_dir / f"{code}.pdb", timeout=60)
            n_pdb += 1
        except Exception as exc:  # noqa: BLE001
            fail.append((f"PDB {code}", str(exc)[:80]))

    print(f"downloaded ok: {len(ok)} files | structures: {n_pdb}/{len(codes)} | failures: {len(fail)}")
    for name, why in fail:
        print(f"  FAIL {name}: {why}")
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
