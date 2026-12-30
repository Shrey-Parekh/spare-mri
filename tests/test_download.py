import io
import zipfile
from types import SimpleNamespace

import pytest

from spare_mri import download


@pytest.fixture
def server(monkeypatch):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            z.writestr("LICENSE", "")
            z.writestr("1.dcm", "a")
            z.writestr("2.dcm", "b")
        data.seek(0)
        return data

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    return calls


def make_row(images):
    return SimpleNamespace(patient="P1", visit="V0", scan="ADC", uid="1.2.3", images=images)


def test_finished_series_is_not_downloaded_again(server, tmp_path):
    row = make_row(images=2)
    download.download_series(tmp_path, row)
    download.download_series(tmp_path, row)
    assert len(list((tmp_path / "P1/V0/ADC/1.2.3").glob("*.dcm"))) == 2
    assert len(server) == 1


def test_incomplete_series_is_not_kept(server, tmp_path):
    with pytest.raises(OSError, match="expected 3 images, got 2"):
        download.download_series(tmp_path, make_row(images=3))
    assert not (tmp_path / "P1/V0/ADC/1.2.3").exists()
