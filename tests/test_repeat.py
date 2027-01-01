import numpy as np
import pytest
import SimpleITK as sitk

from spare_mri.repeat import correct_motion, icc


def test_icc_limits():
    rng = np.random.default_rng(0)
    patient, noise = rng.normal(size=(20000, 1)), rng.normal(size=(20000, 2))
    assert icc(np.repeat(patient, 2, axis=1)) == pytest.approx(1)
    assert icc(patient + noise) == pytest.approx(0.5, abs=0.02)
    assert icc(noise) == pytest.approx(0, abs=0.02)


def blob(x, strength):
    grid = np.stack(np.meshgrid(np.arange(6), np.arange(64), np.arange(64), indexing="ij"))
    distance = ((grid[1] - 32) / 8) ** 2 + ((grid[2] - x) / 12) ** 2
    volume = sitk.GetImageFromArray((1000 * strength * (0.1 + np.exp(-distance))).astype(np.float32))
    volume.SetSpacing([1, 1, 4])
    return volume


def test_motion_is_corrected_only_when_it_helps():
    still = {b: blob(32, np.exp(-b / 1000)) for b in (0, 100, 600, 800)}
    moved = still | {0: blob(35, 1)}
    grid = still[800]
    fixed = sitk.GetArrayFromImage(correct_motion(moved, grid)[0])[:, 16:48, 16:48]
    target = sitk.GetArrayFromImage(still[0])[:, 16:48, 16:48]
    before = sitk.GetArrayFromImage(moved[0])[:, 16:48, 16:48]
    assert np.abs(fixed - target).mean() < 0.1 * np.abs(before - target).mean()

    far = still | {0: blob(42, 1)}
    assert correct_motion(far, grid)[0] is far[0]
