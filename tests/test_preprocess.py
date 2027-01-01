import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset

from spare_mri.preprocess import align, choose_dwi, crop_grid, fit_adc, mask_on, rescale, sort_slices, to_volume


def make_slices(pixels, turned=False, **tags):
    """Slices of 2 mm pixels, 4 mm apart, centred on the same place whether or not the image is turned by 180 degrees."""
    sign = -1 if turned else 1
    slices = []
    for k, page in enumerate(pixels):
        s = Dataset()
        corner = -sign * (page.shape[0] - 1)
        s.ImagePositionPatient = [corner, corner, 4 * k]
        s.ImageOrientationPatient = [sign, 0, 0, 0, sign, 0]
        s.PixelSpacing = [2, 2]
        for name, value in tags.items():
            setattr(s, name, value)
        slices.append(FakeSlice(s, page))
    return slices


class FakeSlice:
    def __init__(self, tags, pixels):
        self.tags, self.pixel_array = tags, pixels

    def __getattr__(self, name):
        return getattr(self.tags, name)

    def get(self, name, default=None):
        return self.tags.get(name, default)


def tumour_pixels():
    pixels = np.zeros((6, 40, 40), np.uint16)
    pixels[2:4, 8:12, 24:30] = 1
    return pixels


def test_scale_and_voxel_position():
    volume = to_volume(make_slices(tumour_pixels() * 1000, RescaleSlope=0.001))
    assert volume.GetSpacing() == (2, 2, 4)
    assert volume.GetPixel(24, 8, 2) == pytest.approx(1)
    assert volume.TransformIndexToPhysicalPoint((24, 8, 2)) == (-39 + 48, -39 + 16, 8)


def test_partial_mask_lands_on_the_right_slices():
    pixels = tumour_pixels()
    volume = to_volume(make_slices(pixels))
    mask = mask_on(volume, make_slices(pixels)[2:4])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(mask), pixels)


def test_mask_from_another_grid_is_rejected():
    slices = make_slices(tumour_pixels())
    slices[2].tags.ImagePositionPatient = [0, 0, 8]
    with pytest.raises(ValueError):
        mask_on(to_volume(make_slices(tumour_pixels())), slices[2:3])


def test_crop_is_centred_and_ignores_image_orientation():
    crops = []
    for turned in (False, True):
        pixels = tumour_pixels()
        if turned:
            pixels = pixels[:, ::-1, ::-1]
        volume = to_volume(make_slices(pixels, turned))
        mask = mask_on(volume, make_slices(pixels, turned))
        grid = crop_grid(mask, size_mm=32, pixels=16)
        crops.append(sitk.GetArrayFromImage(sitk.Resample(mask, grid, sitk.Transform(), sitk.sitkNearestNeighbor)))
    np.testing.assert_array_equal(*crops)
    assert crops[0].shape == (2, 16, 16)
    assert crops[0].sum() == tumour_pixels().sum()
    assert crops[0][0, 6:10, 5:11].all()


def test_adc_fit_recovers_the_true_value():
    signal = {b: np.full((6, 40, 40), 1000 * np.exp(-b * 1.2e-3)) for b in (0, 100, 600, 800)}
    adc = fit_adc({b: to_volume(make_slices(pixels)) for b, pixels in signal.items()})
    np.testing.assert_allclose(sitk.GetArrayFromImage(adc), 1.2, rtol=1e-4)


def test_rescale_ignores_scanner_units():
    crop = np.random.default_rng(0).normal(50, 5, (3, 16, 16))
    out = rescale(crop, crop)
    np.testing.assert_allclose(rescale(crop * 7 + 100, crop * 7 + 100), out)
    assert out.min() == 0


def test_rescale_keeps_bright_detail():
    crop = np.arange(1000.0)
    out = rescale(crop, crop)
    assert np.all(np.diff(out[-20:]) > 0)


def test_repeated_slice_replaces_the_first_one():
    first, second = (make_slices(np.full((2, 4, 4), v), AcquisitionNumber=v) for v in (1, 2))
    assert [s.pixel_array[0, 0] for s in sort_slices(second + first)] == [2, 2]


def test_dwi_set_in_the_t2_position_is_chosen():
    sets = [{"MASK": make_slices(tumour_pixels(), FrameOfReferenceUID=uid)} for uid in ("1.1", "1.2")]
    assert choose_dwi(sets, "1.2") is sets[1]
    assert choose_dwi(sets, "1.3") is sets[0]


def test_align_finds_a_known_shift():
    z, y, x = np.mgrid[:20, :40, :40]
    pixels = 1000 * np.exp(-(((z - 9) / 3) ** 2 + ((y - 18) / 6) ** 2 + ((x - 22) / 9) ** 2))
    fixed = to_volume(make_slices(pixels))
    moving = to_volume(make_slices(pixels))
    moving.SetOrigin(np.add(moving.GetOrigin(), (3, -2, 12)).tolist())
    np.testing.assert_allclose(align(moving, fixed).TransformPoint((0, 0, 0)), (3, -2, 12), atol=0.5)
