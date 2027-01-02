"""Cut matching DWI, ADC and T2-weighted crops around the tumour and measure its ADC and volume."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk

from spare_mri.config import load_config
from spare_mri.download import series_folder

ADC_MAX = 3.0  # 10^-3 mm2/s, about the value of free water at body temperature
# Several processes run at once, so each one gets a small share of the processor.
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)


def read_images(folder):
    return [pydicom.dcmread(path) for path in folder.glob("*.dcm")]


def sort_slices(images):
    """Return one image per slice position, from feet to head. A repeated scan replaces the first one."""
    images = sorted(images, key=lambda i: int(i.get("AcquisitionNumber") or 0))
    slices = {round(float(i.ImagePositionPatient[2]), 1): i for i in images}
    return [slices[z] for z in sorted(slices)]


def read_dwi(folder):
    """Return the DWI as one volume per b-value."""
    images = read_images(folder)
    b_values = sorted({float(i.DiffusionBValue) for i in images})
    return {b: to_volume(sort_slices([i for i in images if float(i.DiffusionBValue) == b])) for b in b_values}


def to_volume(slices):
    first, last = slices[0], slices[-1]
    pixels = np.stack([s.pixel_array * float(s.get("RescaleSlope", 1)) + float(s.get("RescaleIntercept", 0)) for s in slices])
    start, end = (np.array(s.ImagePositionPatient, float) for s in (first, last))
    row, column = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(row, column)
    volume = sitk.GetImageFromArray(pixels.astype(np.float32))
    volume.SetOrigin(start.tolist())
    volume.SetSpacing([float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), float(normal @ (end - start)) / (len(slices) - 1)])
    volume.SetDirection(np.column_stack([row, column, normal]).ravel().tolist())
    return volume


def mask_on(volume, slices):
    """Place the mask, which only holds the tumour slices, into the full volume."""
    pixels = np.zeros(volume.GetSize()[::-1], np.uint8)
    for s in slices:
        x, y, z = volume.TransformPhysicalPointToContinuousIndex([float(v) for v in s.ImagePositionPatient])
        if max(abs(x), abs(y), abs(z - round(z))) > 0.1:
            raise ValueError("The mask does not line up with the ADC map")
        pixels[round(z)] = s.pixel_array > 0
    mask = sitk.GetImageFromArray(pixels)
    mask.CopyInformation(volume)
    return mask


def fit_adc(dwi):
    """Fit ADC (10^-3 mm2/s) to all b-values. The supplied ADC maps have large blank areas in some patients."""
    b = np.array(list(dwi)) / 1000
    signal = np.log(np.maximum([sitk.GetArrayViewFromImage(v) for v in dwi.values()], 1))
    weights = (b.mean() - b) / ((b - b.mean()) ** 2).sum()
    adc = sitk.GetImageFromArray(np.tensordot(weights, signal, axes=1).astype(np.float32))
    adc.CopyInformation(dwi[0])
    return adc


def rescale(crop, region):
    """Map the 1st to 99th percentile of a region to 0-1, because DWI and T2 units differ between scanners.

    Brighter values stay above 1, because a tumour is often the brightest part of the scan.
    """
    low, high = np.percentile(region, [1, 99])
    return np.maximum((crop - low) / (high - low), 0)


def crop_grid(mask, size_mm, pixels):
    """Return an empty image around the tumour with the same axes for every hospital."""
    corners = np.array([mask.TransformIndexToPhysicalPoint(i[::-1]) for i in np.argwhere(sitk.GetArrayViewFromImage(mask)).tolist()])
    low, high = corners.min(axis=0), corners.max(axis=0)
    gap, step = mask.GetSpacing()[2], size_mm / pixels
    grid = sitk.Image(pixels, pixels, round((high[2] - low[2]) / gap) + 1, sitk.sitkFloat32)
    grid.SetSpacing([step, step, gap])
    left, front = (low + high)[:2] / 2 - step * (pixels - 1) / 2
    grid.SetOrigin([left, front, low[2]])
    return grid


def choose_dwi(sets, t2_frame):
    """Pick the DWI set taken in the same position as the T2-weighted scan, or the first set.

    Some visits have a second set, taken after the patient was repositioned.
    """
    return next((s for s in sets if s["MASK"][0].FrameOfReferenceUID == t2_frame), sets[0])


def align(moving, fixed):
    """Return the shift that best matches two scans, trying several start heights and keeping the best."""
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(50)
    method.SetMetricSamplingStrategy(method.REGULAR)
    method.SetMetricSamplingPercentage(0.2, seed=42)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=4, minStep=0.05, numberOfIterations=200)
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([4, 2, 0])
    results = []
    for height in (-60, -30, 0, 30, 60):
        method.SetInitialTransform(sitk.TranslationTransform(3, (0, 0, height)), inPlace=False)
        shift = method.Execute(fixed, moving)
        results.append((method.GetMetricValue(), shift))
    return min(results, key=lambda r: r[0])[1]


def load_visit(rows, scans):
    """Return the DWI, T2-weighted scan, tumour mask, T2 shift and whether the second DWI set was used."""
    rows = rows.assign(folder=[series_folder(scans, r) for r in rows.itertuples()])
    t2_slices = sort_slices(read_images(rows.loc[rows["scan"].eq("T2W"), "folder"].item()))
    dwi_rows = rows[rows["scan"].isin(["DWI", "MASK"])]
    sets = [group.set_index("scan")["folder"].to_dict() for _, group in dwi_rows.groupby(dwi_rows["description"].str.contains("TrT1"))]
    for s in sets:
        s["MASK"] = sort_slices(read_images(s["MASK"]))
    chosen = choose_dwi(sets, t2_slices[0].FrameOfReferenceUID)

    dwi, t2 = read_dwi(chosen["DWI"]), to_volume(t2_slices)
    same_position = chosen["MASK"][0].FrameOfReferenceUID == t2_slices[0].FrameOfReferenceUID
    t2_shift = sitk.TranslationTransform(3) if same_position else align(t2, dwi[0])
    return dwi, t2, mask_on(dwi[0], chosen["MASK"]), t2_shift, chosen is not sets[0]


def process_visit(rows, scans, size_mm, pixels):
    dwi, t2, mask, t2_shift, second_dwi = load_visit(rows, scans)
    adc = fit_adc(dwi)
    grid = crop_grid(mask, size_mm, pixels)

    def crop(volume, shift=sitk.TranslationTransform(3), method=sitk.sitkLinear):
        return sitk.GetArrayFromImage(sitk.Resample(volume, grid, shift, method))

    # Channels: DWI at b=800, ADC, T2-weighted.
    b800, t2w = crop(dwi[800]), crop(t2, t2_shift)
    image = np.stack([rescale(b800, sitk.GetArrayViewFromImage(dwi[800])), np.clip(crop(adc), 0, ADC_MAX), rescale(t2w, t2w)], axis=1)

    tumour = sitk.GetArrayViewFromImage(mask) > 0
    measures = {
        "adc": sitk.GetArrayViewFromImage(adc)[tumour].mean(),
        "volume_ml": tumour.sum() * np.prod(mask.GetSpacing()) / 1000,
        "in_crop": covered(grid, mask, tumour),
        "in_t2": covered(t2, mask, tumour, t2_shift),
        "second_dwi": second_dwi,
        "t2_shift_mm": np.linalg.norm(t2_shift.TransformPoint((0, 0, 0))),
    }
    return image.astype(np.float32), crop(mask, method=sitk.sitkNearestNeighbor), measures


def covered(volume, mask, tumour, shift=sitk.TranslationTransform(3)):
    """Return the share of the tumour that lies inside a volume."""
    inside = sitk.Resample(volume * 0 + 1, mask, shift, sitk.sitkNearestNeighbor)
    return sitk.GetArrayViewFromImage(inside)[tumour].mean()


def process_patient(rows, scans, folder, size_mm, pixels):
    """Save image (slice, channel, y, x) and mask (slice, y, x) for each visit in one file."""
    arrays, records = {}, []
    for visit, group in rows.groupby("visit"):
        arrays[visit], arrays[f"{visit}_mask"], measures = process_visit(group, scans, size_mm, pixels)
        records.append({"patient": rows["patient"].iloc[0], "visit": visit, "slices": len(arrays[visit]), **measures})
    np.savez_compressed(folder / f"{rows['patient'].iloc[0]}.npz", **arrays)
    return records


def main():
    cfg = load_config()
    paths = cfg["paths"]
    folder = paths["processed"] / "crops"
    folder.mkdir(exist_ok=True)
    downloads = pd.read_csv(paths["processed"] / "downloads.csv")
    work = partial(process_patient, scans=paths["scans"], folder=folder, **cfg["crop"])
    with ProcessPoolExecutor(8) as pool:
        records = [r for rs in pool.map(work, [g for _, g in downloads.groupby("patient")]) for r in rs]
    table = pd.DataFrame(records)
    table.to_csv(paths["processed"] / "tumours.csv", index=False)
    print(f"{table['patient'].nunique()} patients saved to {folder}")
    print(table.groupby("visit")[["slices", "adc", "volume_ml"]].median().round(2).to_string())
    print(f"Tumour partly outside the crop: {(table['in_crop'] < 1).sum()} visits")
    print(f"Tumour partly outside the T2-weighted scan: {(table['in_t2'] < 1).sum()} visits")
    print(f"Second DWI set used: {table['second_dwi'].sum()} visits")
    print(f"T2-weighted scan shifted to match the DWI: {(table['t2_shift_mm'] > 0).sum()} visits")


if __name__ == "__main__":
    main()
