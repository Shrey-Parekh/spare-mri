"""Compare preprocessing settings on the visits where the DWI was scanned twice.

Rule, set before seeing any result: a setting replaces the current one only if it raises the mean ICC
and the 99% interval of the gain is above zero. pCR results are not used.

The first scale cut off the brightest part of most tumours, so it has to be replaced. Of the three uncut
scales, the one with the highest mean DWI ICC is used. This was also set before seeing their results.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import SimpleITK as sitk

from spare_mri.config import load_config
from spare_mri.download import series_folder
from spare_mri.preprocess import ADC_MAX, crop_grid, fit_adc, mask_on, read_dwi, read_images, rescale, sort_slices

FIRST = {"scale": "crop", "cut": True, "pixels": 128, "motion": "none"}
SETTINGS = {
    "first version": FIRST,
    "scale on whole volume": FIRST | {"scale": "volume"},
    "scale on body": FIRST | {"scale": "body"},
    "96 pixels (1 mm)": FIRST | {"pixels": 96},
    "64 pixels (1.5 mm)": FIRST | {"pixels": 64},
    "48 pixels (2 mm)": FIRST | {"pixels": 48},
    "motion corrected": FIRST | {"motion": "checked"},
    "scale on crop, uncut": FIRST | {"cut": False},
    "scale on whole volume, uncut": FIRST | {"scale": "volume", "cut": False},
    "scale on body, uncut": FIRST | {"scale": "body", "cut": False},
}
MAX_SHIFT_MM = 5


def resample(volume, grid, method=sitk.sitkLinear):
    return sitk.GetArrayFromImage(sitk.Resample(volume, grid, sitk.TranslationTransform(3), method))


def fit_error(dwi, grid):
    """Return the mean squared error of the ADC fit inside the crop."""
    b = np.array(list(dwi)) / 1000
    signal = np.log(np.maximum([resample(v, grid) for v in dwi.values()], 1)).reshape(len(b), -1)
    return np.polyfit(b, signal, 1, full=True)[1].mean()


def correct_motion(dwi, grid):
    """Shift each b-value in-plane to match b=800. Keep a shift only if it is small and improves the ADC fit."""
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(32)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=1, minStep=0.02, numberOfIterations=100)
    method.SetOptimizerWeights([1, 1, 0])
    fixed = sitk.Resample(dwi[800], grid)
    out = dict(dwi)
    for b in [b for b in dwi if b != 800]:
        method.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
        shift = method.Execute(fixed, dwi[b])
        moved = out | {b: sitk.Resample(dwi[b], dwi[b], shift, sitk.sitkLinear, 0.0, sitk.sitkFloat32, True)}
        if np.linalg.norm(shift.TransformPoint((0, 0, 0))) <= MAX_SHIFT_MM and fit_error(moved, grid) < fit_error(out, grid):
            out = moved
    return out


def describe(image, tumour, step):
    """Return tumour mean, spread, low and high values, and mean in-plane gradient per mm."""
    values = image[tumour]
    slope = np.hypot(*np.gradient(image, step, axis=(1, 2)))[tumour].mean()
    return {"mean": values.mean(), "sd": values.std(), "p10": np.percentile(values, 10), "p90": np.percentile(values, 90), "gradient": slope}


def measure_scan(rows, scans, size_mm):
    folders = {r.scan: series_folder(scans, r) for r in rows.itertuples()}
    dwi = read_dwi(folders["DWI"])
    mask = mask_on(dwi[0], sort_slices(read_images(folders["MASK"])))
    volume = sitk.GetArrayViewFromImage(dwi[800])
    body = sitk.GetArrayViewFromImage(sitk.OtsuThreshold(dwi[0], 0, 1)) > 0
    adc = {"none": fit_adc(dwi), "checked": fit_adc(correct_motion(dwi, crop_grid(mask, size_mm, FIRST["pixels"])))}

    records = []
    for name, s in SETTINGS.items():
        grid = crop_grid(mask, size_mm, s["pixels"])
        tumour = resample(mask, grid, sitk.sitkNearestNeighbor) > 0
        b800 = resample(dwi[800], grid)
        region = {"crop": b800, "volume": volume, "body": volume[body]}[s["scale"]]
        bright = rescale(b800, region)
        images = {"DWI": np.minimum(bright, 1) if s["cut"] else bright, "ADC": np.clip(resample(adc[s["motion"]], grid), 0, ADC_MAX)}
        for channel, image in images.items():
            for feature, value in describe(image, tumour, size_mm / s["pixels"]).items():
                records.append({"setting": name, "feature": f"{channel} {feature}", "value": value})
    return records


def measure_pair(item, scans, size_mm):
    (patient, visit), rows = item
    return [
        {"patient": patient, "visit": visit, "repeat": repeat, **r}
        for repeat, group in rows.groupby("repeat")
        for r in measure_scan(group, scans, size_mm)
    ]


def icc(x):
    """One-way ICC of an array of (pair, repeat, ...)."""
    within = ((x[:, 0] - x[:, 1]) ** 2 / 2).mean(axis=0)
    between = 2 * x.mean(axis=1).var(axis=0, ddof=1)
    return (between - within) / (between + within)


def compare(table, samples, seed):
    """Return the mean ICC of each setting and its gain over the first version, resampling patients."""
    wide = table.pivot(index=["patient", "visit"], columns=["repeat", "setting", "feature"], values="value")
    features = list(table["feature"].unique())
    x = np.stack([[wide[r][s][features].to_numpy() for s in SETTINGS] for r in sorted(table["repeat"].unique())])
    x = x.transpose(2, 0, 1, 3)  # pair, repeat, setting, feature
    if np.isnan(x).any():
        raise ValueError("A measurement is missing")

    groups = list(pd.Series(range(len(wide))).groupby(wide.index.get_level_values("patient")).indices.values())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        picked = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        mean = icc(x[picked]).mean(axis=1)
        draws.append(mean - mean[0])
    scores = icc(x)
    low, high = np.percentile(draws, [0.5, 99.5], axis=0)
    gain = scores.mean(axis=1) - scores[0].mean()
    summary = pd.DataFrame({"mean ICC": scores.mean(axis=1), "gain": gain, "low": low, "high": high}, index=list(SETTINGS))
    return summary, pd.DataFrame(scores.T, index=features, columns=list(SETTINGS))


def main():
    cfg = load_config()
    paths = cfg["paths"]
    rows = pd.read_csv(paths["processed"] / "downloads.csv")
    rows = rows.assign(repeat=rows["description"].str.extract(r"TrT(\d)")[0]).dropna(subset="repeat")
    work = partial(measure_pair, scans=paths["scans"], size_mm=cfg["crop"]["size_mm"])
    with ProcessPoolExecutor(12) as pool:
        table = pd.DataFrame([r for rs in pool.map(work, list(rows.groupby(["patient", "visit"]))) for r in rs])
    table.to_csv(paths["outputs"] / "repeat_measures.csv", index=False)

    summary, by_feature = compare(table, cfg["bootstrap_samples"], cfg["seed"])
    by_feature.to_csv(paths["outputs"] / "repeat_icc.csv")
    adc = table.query("setting == 'first version' and feature == 'ADC mean'").pivot(index=["patient", "visit"], columns="repeat", values="value")
    wcv = np.sqrt((adc.var(axis=1) / adc.mean(axis=1) ** 2).mean())
    print(f"{len(adc)} repeat pairs from {adc.index.get_level_values('patient').nunique()} patients, ADC mean wCV {wcv:.1%}\n")
    summary["DWI ICC"] = by_feature.filter(like="DWI", axis=0).mean()
    summary.to_csv(paths["outputs"] / "repeat_summary.csv")
    print(summary.round(3).to_string(), "\n")
    print(by_feature.round(2).to_string())


if __name__ == "__main__":
    main()
