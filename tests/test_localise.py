import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from spare_mri import localise
from spare_mri.localise import export_visit, make_splits, measure
from spare_mri.preprocess import mask_on, to_volume
from test_preprocess import make_slices, tumour_pixels


def test_both_visits_stay_in_one_fold():
    folds = pd.Series([0, 1, 2, 0, 1, 2], [f"P{i}" for i in range(6)])
    splits = make_splits(folds, ["V0", "V1"])
    assert len(splits) == 3
    for s in splits:
        train, val = ({c.split("_")[0] for c in s[k]} for k in ("train", "val"))
        assert not train & val
        assert len(s["train"]) + len(s["val"]) == 12
    assert sorted(c for s in splits for c in s["val"]) == sorted(f"P{i}_V{v}" for i in range(6) for v in (0, 1))


@pytest.mark.parametrize("turned", [False, True])
def test_export_keeps_mask_on_the_tumour(tmp_path, monkeypatch, turned):
    pixels = tumour_pixels()[:, ::-1, ::-1] if turned else tumour_pixels()
    signal = {b: to_volume(make_slices(pixels * 900 + 100, turned)) for b in (0, 100, 600, 800)}
    mask = mask_on(signal[0], make_slices(pixels, turned))
    monkeypatch.setattr(localise, "load_visit", lambda *_: (signal, signal[0], mask, sitk.TranslationTransform(3), False))
    for name in ("imagesTr", "labelsTr"):
        (tmp_path / name).mkdir()
    export_visit((("P", "V0"), None), None, tmp_path)

    label = sitk.GetArrayFromImage(sitk.ReadImage(tmp_path / "labelsTr" / "P_V0.nii.gz"))
    np.testing.assert_array_equal(label, tumour_pixels())
    for i, tumour_value in ((0, 1000), (1, 0), (2, 1000)):
        image = sitk.GetArrayFromImage(sitk.ReadImage(tmp_path / "imagesTr" / f"P_V0_{i:04}.nii.gz"))
        np.testing.assert_allclose(image[label > 0], tumour_value, atol=1e-3)


def test_measure():
    mask, outline = np.zeros((2, 3, 8, 8), bool)
    mask[1, 2:4, 2:4] = True
    outline[1, 2:4, 3:5] = True  # half on the tumour
    outline[1, 7, 7] = True  # a separate false spot
    adc = np.where(mask, 1.0, 2.0)
    m = measure(outline, mask, adc, 0.5)
    assert (m["found"], m["covered"], m["false_spots"]) == (True, 0.5, 1)
    assert m["dice"] == pytest.approx(4 / 9)
    assert (m["volume"], m["volume_mask"], m["adc"], m["adc_mask"]) == (2.5, 2, 1.6, 1)

    empty = measure(mask & False, mask, adc, 0.5)
    assert (empty["dice"], empty["found"], empty["false_spots"]) == (0, False, 0)
    assert np.isnan(empty["adc"])
