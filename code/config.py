"""Load and validate the report settings (thresholds) from config/rules.yaml.

Every threshold the rules use lives in the YAML file, so a user can change the report
without touching code. Anything missing from the file falls back to DEFAULTS.
"""
import copy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "rules.yaml"

# Ratings the pipeline knows how to read from the export (the part after
# "batting_ratings_overall_" / "pitching_ratings_overall_" in the column name).
HITTER_RATINGS = ("contact", "gap", "power", "eye", "strikeouts", "babip")
PITCHER_RATINGS = ("stuff", "movement", "control", "hra", "pbabip")

DEFAULTS = {
    "min_pa": 200,
    "min_ip": 50,
    "top_n": 10,
    "aging_core": {"top_n": 5, "age": 33},
    "production_drop": {"war": 2.0, "ops": 0.120, "era": 1.5},
    "rating_decline": {
        "drop": 1,
        "top_n": 10,
        "hitter_ratings": ["contact", "gap", "power", "eye", "strikeouts"],
        "pitcher_ratings": ["stuff", "movement", "control", "hra"],
    },
    "weak_position": {"quantile": 0.25, "max_war": 1.5},
    "pitching_gap": {"margin": 0.50, "starter_share": 0.5},
    "expiring_star": {"top_n": 5, "min_war": 4.0, "years": 1},
}


class ConfigError(Exception):
    """Raised when the settings file is missing, unreadable or has invalid values."""


def deep_merge(base, override):
    """Return a copy of `base` with the values from `override` laid over it, level by level."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _require_number(config, path, minimum=0.0, maximum=None):
    """Check that the value at a dotted path (like 'aging_core.age') is a number in range."""
    value = config
    for part in path.split("."):
        value = value[part]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{path}' must be a number, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        limit = f">= {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ConfigError(f"'{path}' must be {limit}, got {value}")


def _require_ratings(config, path, allowed):
    """Check that a list of rating names is not empty and only uses ratings we can read."""
    value = config["rating_decline"][path]
    if not isinstance(value, list) or not value:
        raise ConfigError(f"'rating_decline.{path}' must be a non-empty list")
    unknown = [name for name in value if name not in allowed]
    if unknown:
        raise ConfigError(f"'rating_decline.{path}' has unknown ratings {unknown}; choose from {list(allowed)}")


def validate_config(config):
    """Raise ConfigError if any setting is missing its type or is out of range."""
    try:
        for path in ["min_pa", "min_ip", "top_n", "aging_core.top_n", "aging_core.age", "production_drop.war",
                     "production_drop.ops", "production_drop.era", "rating_decline.drop", "rating_decline.top_n",
                     "weak_position.max_war", "pitching_gap.margin", "expiring_star.top_n", "expiring_star.min_war",
                     "expiring_star.years"]:
            _require_number(config, path)
        _require_number(config, "weak_position.quantile", 0.0, 1.0)
        _require_number(config, "pitching_gap.starter_share", 0.0, 1.0)
    except (KeyError, TypeError) as error:
        raise ConfigError(f"A setting is missing or has the wrong shape: {error}") from error
    _require_ratings(config, "hitter_ratings", HITTER_RATINGS)
    _require_ratings(config, "pitcher_ratings", PITCHER_RATINGS)


def load_config(path=None):
    """Read the YAML settings file, lay it over DEFAULTS, validate it, and return a dict.

    A missing file at the default location is fine (defaults are used). A path the
    caller asked for explicitly must exist.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    user_values = {}
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as handle:
                user_values = yaml.safe_load(handle) or {}
        except yaml.YAMLError as error:
            raise ConfigError(f"Could not parse {config_path}: {error}") from error
        if not isinstance(user_values, dict):
            raise ConfigError(f"{config_path} must contain a mapping of settings")
    elif path:
        raise ConfigError(f"Settings file not found: {config_path}")
    config = deep_merge(DEFAULTS, user_values)
    validate_config(config)
    return config
