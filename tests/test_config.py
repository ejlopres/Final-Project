"""Tests for code/config.py: defaults, overrides and validation of the settings."""
import pytest

import rules
from config import DEFAULT_CONFIG_PATH, DEFAULTS, ConfigError, deep_merge, load_config


def test_shipped_rules_file_loads_and_matches_defaults():
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config == DEFAULTS


def test_missing_default_file_falls_back_to_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr("config.DEFAULT_CONFIG_PATH", tmp_path / "nope.yaml")
    assert load_config() == DEFAULTS


def test_explicit_missing_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_partial_file_overrides_only_what_it_sets(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("aging_core:\n  age: 35\n")
    config = load_config(path)
    assert config["aging_core"]["age"] == 35
    assert config["aging_core"]["top_n"] == DEFAULTS["aging_core"]["top_n"]
    assert config["min_pa"] == DEFAULTS["min_pa"]


def test_deep_merge_does_not_change_its_inputs():
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"b": 9}})
    assert merged == {"a": {"b": 9, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}


@pytest.mark.parametrize("text, message", [
    ("min_pa: -5\n", "min_pa"),
    ("weak_position:\n  quantile: 1.5\n", "quantile"),
    ("aging_core:\n  age: old\n", "must be a number"),
    ("rating_decline:\n  hitter_ratings: [speed]\n", "unknown ratings"),
    ("rating_decline:\n  pitcher_ratings: []\n", "non-empty"),
])
def test_invalid_values_are_rejected(tmp_path, text, message):
    path = tmp_path / "rules.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_unparseable_yaml_is_an_error(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("min_pa: [unclosed\n")
    with pytest.raises(ConfigError, match="Could not parse"):
        load_config(path)


# ------------------------------------------------------------ future and tiers
def test_defaults_include_future_and_concern_levels():
    config = load_config()
    assert config["future"]["dollars_per_war"] == 10_000_000
    assert set(config["concern_tiers"]) == set(rules.RULE_ORDER)


def test_unknown_concern_level_is_rejected(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("concern_tiers:\n  Aging core: Urgent\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="concern_tiers"):
        load_config(path)


def test_future_settings_must_be_numbers(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("future:\n  prospect_min_potential: high\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="future.prospect_min_potential"):
        load_config(path)


def test_rotation_needs_at_least_one_starter(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("future:\n  rotation_size: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="rotation_size"):
        load_config(path)
