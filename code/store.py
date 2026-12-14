"""Save the report tables to disk and load them back.

Each season's report goes in its own folder, output/season_YYYY/. Every table is written
twice: as Parquet (typed and fast, used by the dashboard) and as CSV (easy to open in
Excel or any other tool).
"""
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SEASON_DIR = re.compile(r"^season_(\d{4})$")
METADATA_FILE = "metadata.json"
TIERS_FILE = "concern_tiers.csv"   # the concern levels the user set in the dashboard
TABLE_NAMES = ["team_summary", "top_performers", "year_over_year", "rating_changes", "position_war",
               "pitching_roles", "flags", "player_seasons", "depth_chart", "roster_change", "player_value",
               "prospects", "team_needs", "moves", "league_rules"]


class StoreError(Exception):
    """Raised when report files cannot be written or read."""


def season_folder(out_dir, season):
    """The folder holding one season's report files."""
    return Path(out_dir) / f"season_{season}"


def save_tables(tables, out_dir, season, source=None, config=None):
    """Write every table as Parquet and CSV, plus a small metadata file. Returns the season folder."""
    folder = season_folder(out_dir, season)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_parquet(folder / f"{name}.parquet", index=False)
            frame.to_csv(folder / f"{name}.csv", index=False)
        metadata = {
            "season": season,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": str(source) if source else None,
            "tables": {name: len(frame) for name, frame in tables.items()},
            "config": config,
        }
        (folder / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    except ImportError as error:
        raise StoreError("Saving Parquet files needs the pyarrow package (pip install pyarrow)") from error
    except OSError as error:
        raise StoreError(f"Could not write the report to {folder}: {error}") from error
    logger.info("Saved %s tables to %s", len(tables), folder)
    return folder


def list_saved_seasons(out_dir):
    """Seasons that have a saved report in out_dir, oldest first."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    seasons = []
    for child in out_dir.iterdir():
        match = SEASON_DIR.match(child.name)
        if match and (child / "flags.parquet").is_file():
            seasons.append(int(match.group(1)))
    return sorted(seasons)


def load_tables(out_dir, season):
    """Read a saved season back into a dict of DataFrames."""
    folder = season_folder(out_dir, season)
    if not folder.is_dir():
        raise StoreError(f"No saved report for season {season} in {out_dir}. Run the pipeline first: "
                         "python code/project.py")
    tables = {}
    for name in TABLE_NAMES:
        path = folder / f"{name}.parquet"
        try:
            tables[name] = pd.read_parquet(path)
        except FileNotFoundError as error:
            raise StoreError(f"The saved report is incomplete: {path} is missing. Run the pipeline again.") from error
        except (OSError, ValueError) as error:
            raise StoreError(f"Could not read {path}: {error}") from error
    return tables


def load_metadata(out_dir, season):
    """Read the metadata saved with a season's report."""
    path = season_folder(out_dir, season) / METADATA_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise StoreError(f"Could not read {path}: {error}") from error


def concern_key(abbr, rule, name, detail):
    """A stable id for one flag, used to remember the concern level the user gave it."""
    return f"{abbr}|{rule}|{name}|{detail}"


def load_tiers(out_dir, season):
    """The concern levels the user saved for a season, as {flag key: level}. Empty if none yet."""
    path = season_folder(out_dir, season) / TIERS_FILE
    if not path.is_file():
        return {}
    try:
        saved = pd.read_csv(path, dtype=str).dropna()
    except (OSError, ValueError, pd.errors.EmptyDataError):
        logger.warning("Could not read %s; starting from the default concern levels", path)
        return {}
    return dict(zip(saved["key"], saved["tier"]))


def save_tiers(out_dir, season, tiers):
    """Save {flag key: level} for a season, keeping levels already saved for other flags.

    The file sits next to the report, so re-running the pipeline keeps it (a flag whose
    wording changes simply goes back to its default level).
    """
    merged = {**load_tiers(out_dir, season), **tiers}
    path = season_folder(out_dir, season) / TIERS_FILE
    try:
        pd.DataFrame({"key": list(merged), "tier": list(merged.values())}).to_csv(path, index=False)
    except OSError as error:
        raise StoreError(f"Could not save concern levels to {path}: {error}") from error
    return path
