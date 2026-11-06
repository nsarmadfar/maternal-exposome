#!/usr/bin/env python
"""Download the HELIX exposome data challenge 2021 files and save them as TSV.

The data are 1,301 mother-child pairs from six European birth cohorts
(HELIX project), shared by ISGlobal for the 2021 Exposome Data Challenge.
They are partially simulated for privacy: some values are real and some
were imputed, and it is not possible to know which. The data are not
redistributed here; this script fetches them from the ISGlobal repository.

Usage: python scripts/05_fetch_helix.py <out_dir>
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import pyreadr

# The RData file is stored with Git LFS, so it is served from the media URL.
URL = ("https://media.githubusercontent.com/media/isglobal-brge/brge_data_large/master/"
       "data/ExposomeDataChallenge2021/exposome.RData")
SHA256 = "5643e2ceecb7d2a495addc2b48205c25607f0a33b5c02cfc189464ce8e3e2726"


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "exposome.RData"
    if not path.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"checksum does not match ({digest}); the file may have changed upstream")
    for name, table in pyreadr.read_r(str(path)).items():
        table.to_csv(out / f"{name}.tsv", sep="\t", index=name == "codebook")
        print(f"{name}: {table.shape[0]} rows, {table.shape[1]} columns")


if __name__ == "__main__":
    main(sys.argv[1])
