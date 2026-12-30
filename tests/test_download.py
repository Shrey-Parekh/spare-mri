from pathlib import Path

import pandas as pd

from spare_mri.download import download_patient


class FakeClient:
    def __init__(self):
        self.requested = []

    def download_from_selection(self, downloadDir, seriesInstanceUID, **_):
        self.requested.append(seriesInstanceUID)
        for uid in seriesInstanceUID:
            folder = Path(downloadDir) / uid
            folder.mkdir()
            (folder / "1.dcm").touch()
            (folder / "2.dcm").touch()


def make_rows(**images):
    return pd.DataFrame(
        [{"patient": "P1", "visit": "V0", "scan": "ADC", "uid": uid, "images": n} for uid, n in images.items()]
    )


def test_finished_series_is_not_downloaded_again(tmp_path):
    client = FakeClient()
    assert download_patient(client, tmp_path, make_rows(a=2)) == []
    assert download_patient(client, tmp_path, make_rows(a=2, b=2)) == []
    assert client.requested == [["a"], ["b"]]


def test_incomplete_series_is_reported_and_not_kept(tmp_path):
    assert download_patient(FakeClient(), tmp_path, make_rows(good=2, short=3)) == ["short"]
    assert [p.name for p in (tmp_path / "P1/V0/ADC").iterdir()] == ["good"]
