"""Train nnU-Net to find the tumour from DWI, ADC and T2-weighted scans, without contrast."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from spare_mri.config import load_config
from spare_mri.preprocess import ADC_MAX, fit_adc, load_visit
from spare_mri.repeat import icc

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
    folders["nnUNet_extTrainer"] = str(Path(__file__).parent / "trainers")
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


def outlines(root, trainer, fold):
    """Return the folder with the outlines of the patients this fold did not train on."""
    return root / "results" / DATASET / f"{trainer}__nnUNetPlans__{CONFIGURATION}" / f"fold_{fold}" / "validation"


def train(cfg, folds, trainer):
    """Train each fold in turn. Finished folds are skipped and a stopped fold continues from its last checkpoint."""
    root = cfg["paths"]["nnunet"]
    for fold in folds:
        if not (outlines(root, trainer, fold) / "summary.json").exists():
            run("nnUNetv2_train", root, "1", CONFIGURATION, str(fold), "-tr", trainer, "--c")


def measure(outline, mask, adc, voxel_ml):
    """Compare an outline with the ACRIN mask. ADC is missing if the outline is empty."""
    overlap = (outline & mask).sum()
    spots = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(outline.astype(np.uint8)), True))
    return {
        "dice": 2 * overlap / (outline.sum() + mask.sum()),
        "found": overlap > 0,
        "covered": overlap / mask.sum(),
        "false_spots": spots.max() - len(np.unique(spots[outline & mask])),
        "volume": outline.sum() * voxel_ml,
        "volume_mask": mask.sum() * voxel_ml,
        "adc": adc[outline].mean() if outline.any() else np.nan,
        "adc_mask": adc[mask].mean(),
    }


def measure_case(path, raw):
    scans = [sitk.ReadImage(p) for p in (path, raw / "labelsTr" / path.name, raw / "imagesTr" / path.name.replace(".nii", "_0001.nii"))]
    outline, mask, adc = (sitk.GetArrayFromImage(s) for s in scans)
    patient, visit = path.name.removesuffix(".nii.gz").rsplit("_", 1)
    return {"patient": patient, "visit": visit, **measure(outline > 0, mask > 0, adc, np.prod(scans[1].GetSpacing()) / 1000)}


def score(cfg, folds, trainer):
    paths = cfg["paths"]
    files = [f for fold in folds for f in sorted(outlines(paths["nnunet"], trainer, fold).glob("*.nii.gz"))]
    with ProcessPoolExecutor(8) as pool:
        table = pd.DataFrame(pool.map(partial(measure_case, raw=paths["nnunet"] / "raw" / DATASET), files))
    table.to_csv(paths["outputs"] / f"outlines_{trainer}.csv", index=False)

    by_patient = table.groupby("patient")["dice"].agg(["sum", "size"]).to_numpy()
    picks = np.random.default_rng(cfg["seed"]).integers(len(by_patient), size=(cfg["bootstrap_samples"], len(by_patient)))
    totals = by_patient[picks].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    print(f"{len(table)} visits from {len(by_patient)} patients")
    print(f"Dice: mean {table['dice'].mean():.3f} (95% interval {low:.3f} to {high:.3f}), median {table['dice'].median():.3f}")
    print(f"Tumours found: {table['found'].sum()}, empty outlines: {table['adc'].isna().sum()}, visits with false spots: {(table['false_spots'] > 0).sum()}")
    for name in ("adc", "volume"):
        pairs = table[[name, f"{name}_mask"]].dropna().to_numpy()
        print(f"ICC of {name} with the mask: {icc(pairs):.3f} ({len(pairs)} visits)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "train", "score"])
    parser.add_argument("--folds", type=int, nargs="+", help="all folds if left out")
    parser.add_argument("--trainer", default="nnUNetTrainer_100epochs")
    args = parser.parse_args()
    cfg = load_config()
    if args.step == "prepare":
        prepare(cfg)
    else:
        {"train": train, "score": score}[args.step](cfg, args.folds or range(cfg["folds"]), args.trainer)


if __name__ == "__main__":
    main()
