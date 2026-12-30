"""Download the scans listed in downloads.csv from the NCI Imaging Data Commons."""

import argparse
import tempfile
from pathlib import Path

import pandas as pd
from idc_index import IDCClient

from spare_mri.config import load_config


def series_folder(root, row):
    return Path(root) / row.patient / row.visit / row.scan / row.uid


def download_patient(client, root, rows):
    """Download the missing series of one patient and return the incomplete ones."""
    missing = [row for row in rows.itertuples() if not series_folder(root, row).exists()]
    if not missing:
        return []
    failed = []
    # Work in a temporary folder so an interrupted download is never mistaken for a finished one.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        client.download_from_selection(
            downloadDir=tmp,
            seriesInstanceUID=[row.uid for row in missing],
            dirTemplate="%SeriesInstanceUID",
            show_progress_bar=False,
        )
        for row in missing:
            source = Path(tmp) / row.uid
            if len(list(source.glob("*.dcm"))) != row.images:
                failed.append(row.uid)
                continue
            target = series_folder(root, row)
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    return failed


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

    paths["scans"].mkdir(parents=True, exist_ok=True)
    print(f"{len(rows)} series, {rows['bytes'].sum() / 1e9:.1f} GB, saving to {paths['scans']}", flush=True)
    client = IDCClient()
    failed = []
    patients = rows.groupby("patient")
    for i, (patient, group) in enumerate(patients, 1):
        try:
            failed += download_patient(client, paths["scans"], group)
        except Exception as error:
            print(f"{patient} failed: {error}", flush=True)
            failed += [r.uid for r in group.itertuples() if not series_folder(paths["scans"], r).exists()]
        print(f"{i}/{len(patients)} {patient}", flush=True)
    print(f"{len(rows) - len(failed)} of {len(rows)} series ready")
    for uid in failed:
        print(f"FAILED {uid}")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
