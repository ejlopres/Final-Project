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
    # The starting concern level the dashboard gives each rule's flags (the user can change any of them).
    "concern_tiers": {
        "Aging core": "Medium", "Production drop": "High", "Rating decline": "Low",
        "Weak position": "Medium", "Pitching gap": "High", "Expiring star": "High",
    },
    # The Future tab: prospects, contract value and suggested moves.
    "future": {
        "dollars_per_war": 10_000_000,
        "prospect_max_age": 24,
        "prospect_min_potential": 7,
        "prospect_min_gap": 1,
        "ready_rating": 5,
        "blocker_age": 31,
        "rotation_size": 5,
        "bullpen_size": 8,
        "needs": 3,
        "suggestions": 3,
        "trade_min_war": 2.0,
        "fa_min_rating": 5,
        "offload_overpay": 5_000_000,
    },
}

TIERS = ["High", "Medium", "Low", "Dismissed"]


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


def _require_ratings(config, section, path, allowed):
    """Check that a list of rating names is not empty and only uses ratings we can read."""
    value = config[section][path]
    if not isinstance(value, list) or not value:
        raise ConfigError(f"'{section}.{path}' must be a non-empty list")
    unknown = [name for name in value if name not in allowed]
    if unknown:
        raise ConfigError(f"'{section}.{path}' has unknown ratings {unknown}; choose from {list(allowed)}")


def _require_tiers(config):
    """Check that every rule's starting concern level is one of TIERS."""
    tiers = config["concern_tiers"]
    if not isinstance(tiers, dict):
        raise ConfigError("'concern_tiers' must map rule names to a level")
    for rule, tier in tiers.items():
        if tier not in TIERS:
            raise ConfigError(f"'concern_tiers.{rule}' must be one of {TIERS}, got {tier!r}")


def validate_config(config):
    """Raise ConfigError if any setting is missing its type or is out of range."""
    try:
        for path in ["min_pa", "min_ip", "top_n", "aging_core.top_n", "aging_core.age", "production_drop.war",
                     "production_drop.ops", "production_drop.era", "rating_decline.drop", "rating_decline.top_n",
                     "weak_position.max_war", "pitching_gap.margin", "expiring_star.top_n", "expiring_star.min_war",
                     "expiring_star.years", "future.dollars_per_war", "future.prospect_max_age",
                     "future.prospect_min_potential", "future.prospect_min_gap", "future.ready_rating",
                     "future.blocker_age",
                     "future.needs", "future.suggestions", "future.trade_min_war",
                     "future.fa_min_rating", "future.offload_overpay"]:
            _require_number(config, path)
        _require_number(config, "future.rotation_size", 1)
        _require_number(config, "future.bullpen_size", 1)
        _require_number(config, "weak_position.quantile", 0.0, 1.0)
        _require_number(config, "pitching_gap.starter_share", 0.0, 1.0)
    except (KeyError, TypeError) as error:
        raise ConfigError(f"A setting is missing or has the wrong shape: {error}") from error
    _require_ratings(config, "rating_decline", "hitter_ratings", HITTER_RATINGS)
    _require_ratings(config, "rating_decline", "pitcher_ratings", PITCHER_RATINGS)
    _require_tiers(config)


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
