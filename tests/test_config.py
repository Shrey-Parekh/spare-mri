import pytest
import yaml

from spare_mri.config import ROOT, load_config


def write_changed(tmp_path, change):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    change(cfg)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_project_config_loads():
    cfg = load_config()
    assert cfg["paths"]["raw"].is_absolute()


def test_contrast_image_in_contrast_free_inputs_is_rejected(tmp_path):
    path = write_changed(tmp_path, lambda c: c["inputs"]["contrast_free"].append("DCE"))
    with pytest.raises(ValueError, match="DCE"):
        load_config(path)


def test_limit_given_as_percent_is_rejected(tmp_path):
    path = write_changed(tmp_path, lambda c: c.update(false_alert_limit=10))
    with pytest.raises(ValueError, match="false_alert_limit"):
        load_config(path)
