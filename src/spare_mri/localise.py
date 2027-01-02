"""Train nnU-Net to find the tumour from DWI, ADC and T2-weighted scans, without contrast."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd
import SimpleITK as sitk

from spare_mri.config import load_config
from spare_mri.preprocess import ADC_MAX, fit_adc, load_visit

DATASET = "Dataset001_BreastTumour"
CONFIGURATION = "3d_fullres"


def export_visit(item, scans, folder):
    """Save the whole scan, not the tumour crop, so the model has to search for the tumour."""
    (patient, visit), rows = item
    dwi, t2, mask, t2_shift, _ = load_visit(rows, scans)
    channels = [dwi[800], sitk.Clamp(fit_adc(dwi), sitk.sitkFloat32, 0, ADC_MAX), sitk.Resample(t2, mask, t2_shift)]
    case = f"{patient}_{visit}"
    # nnU-Net ignores the stored orientation, so every scan is turned the same way.
    for i, channel in enumerate(channels):
        sitk.WriteImage(sitk.DICOMOrient(channel, "LPS"), folder / "imagesTr" / f"{case}_{i:04}.nii.gz")
    sitk.WriteImage(sitk.DICOMOrient(mask, "LPS"), folder / "labelsTr" / f"{case}.nii.gz")


def make_splits(folds, visits):
    """Return nnU-Net splits that keep both visits of a patient in the same fold."""
    cases = {f: [f"{p}_{v}" for p in folds.index[folds == f] for v in visits] for f in sorted(folds.unique())}
    return [{"train": [c for g in cases if g != f for c in cases[g]], "val": cases[f]} for f in cases]


def run(command, root, *args):
    folders = {f"nnUNet_{name}": str(root / name) for name in ("raw", "preprocessed", "results")}
    subprocess.run([f"{sys.prefix}/Scripts/{command}", *args], env=os.environ | folders, check=True)


def prepare(cfg):
    paths = cfg["paths"]
    folder = paths["nnunet"] / "raw" / DATASET
    for name in ("imagesTr", "labelsTr"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    visits = list(pd.read_csv(paths["processed"] / "downloads.csv").groupby(["patient", "visit"]))
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(partial(export_visit, scans=paths["scans"], folder=folder), visits))

    info = {
        "channel_names": {"0": "DWI", "1": "noNorm", "2": "T2W"},
        "labels": {"background": 0, "tumour": 1},
        "numTraining": len(visits),
        "file_ending": ".nii.gz",
    }
    (folder / "dataset.json").write_text(json.dumps(info, indent=2))
    run("nnUNetv2_plan_and_preprocess", paths["nnunet"], "-d", "1", "-c", CONFIGURATION, "--verify_dataset_integrity")
    folds = pd.read_csv(paths["processed"] / "splits.csv", index_col="patient")["fold"]
    splits = make_splits(folds, cfg["visits"])
    (paths["nnunet"] / "preprocessed" / DATASET / "splits_final.json").write_text(json.dumps(splits))


def train(cfg, folds, trainer):
    """Train each fold in turn. Finished folds are skipped and a stopped fold continues from its last checkpoint."""
    root = cfg["paths"]["nnunet"]
    for fold in folds:
        done = root / "results" / DATASET / f"{trainer}__nnUNetPlans__{CONFIGURATION}" / f"fold_{fold}" / "validation" / "summary.json"
        if not done.exists():
            run("nnUNetv2_train", root, "1", CONFIGURATION, str(fold), "-tr", trainer, "--c")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "train"])
    parser.add_argument("--folds", type=int, nargs="+", help="all folds if left out")
    parser.add_argument("--trainer", default="nnUNetTrainer_100epochs")
    args = parser.parse_args()
    cfg = load_config()
    if args.step == "prepare":
        prepare(cfg)
    else:
        train(cfg, args.folds or range(cfg["folds"]), args.trainer)


if __name__ == "__main__":
    main()
