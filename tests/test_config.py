from pathlib import Path

import pytest

from leadscoring.config import ConfigError, from_dict, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")))
def test_shipped_configs_are_valid(path):
    cfg = load_config(path)
    assert cfg.name and cfg.target.column


def test_target_shorthand_and_positive_scalar():
    cfg = from_dict({"name": "x", "target": {"column": "y", "positive": "yes"}})
    assert cfg.target.positive == ["yes"]
    assert from_dict({"name": "x", "target": "y"}).target.column == "y"


@pytest.mark.parametrize("bad, msg", [
    ({"target": "y"}, "name"),
    ({"name": "x"}, "target"),
    ({"name": "x", "target": "y", "typo": 1}, "Clés inconnues"),
    ({"name": "x", "target": "y", "split": {"method": "magic"}}, "split.method"),
    ({"name": "x", "target": "y", "calibration": "platt"}, "calibration"),
    ({"name": "x", "target": "y", "deploy_model": "svm"}, "deploy_model"),
])
def test_invalid_configs_are_rejected(bad, msg):
    with pytest.raises(ConfigError, match=msg):
        from_dict(bad)
