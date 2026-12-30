"""Download the scans listed in downloads.csv from The Cancer Imaging Archive."""

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from spare_mri.config import load_config

URL = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="


def series_folder(root, row):
    return Path(root) / row.patient / row.visit / row.scan / row.uid


def download_series(root, row):
    folder = series_folder(root, row)
    if folder.exists():
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Work in a temporary folder so an interrupted download is never mistaken for a finished one.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / "series.zip"
        with urllib.request.urlopen(URL + row.uid, timeout=120) as response, archive.open("wb") as file:
            shutil.copyfileobj(response, file)
        images = Path(tmp) / "images"
        with zipfile.ZipFile(archive) as z:
            z.extractall(images, [n for n in z.namelist() if n.endswith(".dcm")])
        count = len(list(images.glob("*.dcm")))
        if count != row.images:
            raise OSError(f"{row.uid}: expected {row.images} images, got {count}")
        images.rename(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", help="one patient, for example ACRIN-6698-107700")
    group.add_argument("--all", action="store_true", help="every patient in the list")
    args = parser.parse_args()

    paths = load_config()["paths"]
    rows = pd.read_csv(paths["processed"] / "downloads.csv")
    if args.patient:
        rows = rows[rows["patient"].eq(args.patient)]
        if rows.empty:
            parser.error(f"{args.patient} is not in downloads.csv")

    root = paths["raw"] / "acrin6698"
    root.mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} series, {rows['bytes'].sum() / 1e9:.2f} GB")
    with ThreadPoolExecutor(4) as pool:
        jobs = {row.uid: pool.submit(download_series, root, row) for row in rows.itertuples()}
    failed = {uid: job.exception() for uid, job in jobs.items() if job.exception()}
    for uid, error in failed.items():
        print(f"FAILED {uid}: {error}")
    print(f"{len(jobs) - len(failed)} of {len(jobs)} series ready")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
