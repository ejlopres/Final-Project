"""Find, validate and archive OOTP CSV exports.

OOTP writes its CSV dump to <league>.lg/import_export/csv. This module locates that
folder, checks the files we need are there with the columns we need, and copies one
season's files into an archive folder (data/archive/season_YYYY) so earlier seasons'
rating snapshots are still available next year.
"""
import logging
import re
import shutil
from pathlib import Path

import pandas as pd

from config import HITTER_RATINGS, PITCHER_RATINGS

logger = logging.getLogger(__name__)

SEASON_DIR = re.compile(r"^season_(\d{4})$")
CONTRACT_YEARS = 15   # OOTP stores a contract's salaries in columns salary0 ... salary14

# The files the pipeline needs, and the columns it reads from each one.
REQUIRED_COLUMNS = {
    "players.csv": ["player_id", "team_id", "league_id", "position", "role", "first_name", "last_name", "age",
                    "date_of_birth", "organization_id", "free_agent", "retired"],
    "teams.csv": ["team_id", "name", "abbr", "nickname", "league_id", "sub_league_id", "division_id", "level",
                  "allstar_team"],
    "players_career_batting_stats.csv": ["player_id", "year", "team_id", "level_id", "split_id", "g", "pa", "ab",
                                         "h", "d", "t", "hr", "bb", "hp", "sf", "war"],
    "players_career_pitching_stats.csv": ["player_id", "year", "team_id", "level_id", "split_id", "outs", "er", "g",
                                          "gs", "s", "war"],
    # Games played at each fielding position, so we know where every hitter actually played.
    "players_career_fielding_stats.csv": ["player_id", "year", "team_id", "level_id", "split_id", "position", "g",
                                          "gs", "ip"],
    "players_batting.csv": ["player_id"] + [f"batting_ratings_overall_{name}" for name in HITTER_RATINGS],
    "players_pitching.csv": ["player_id"] + [f"pitching_ratings_overall_{name}" for name in PITCHER_RATINGS],
    # OOTP's own overall ("oa_rating") and potential ("pot_rating") scores, on the 1-10 scale.
    "players_value.csv": ["player_id", "oa_rating", "pot_rating"],
    "players_contract.csv": (["player_id", "team_id", "is_major", "season_year", "years"]
                             + [f"salary{index}" for index in range(CONTRACT_YEARS)]),
    # Major league service time, which decides when a player can leave in free agency.
    "players_roster_status.csv": ["player_id", "mlb_service_years"],
    "team_history_record.csv": ["team_id", "year", "league_id", "sub_league_id", "division_id", "g", "w", "l", "pos",
                                "pct"],
    # League rules: how many service years until arbitration and free agency, season length.
    "leagues.csv": ["league_id", "rules_fa_minimum_years", "rules_salary_arbitration_minimum_years",
                    "rules_schedule_games_per_team", "rules_minimum_salary"],
}


class ExportError(Exception):
    """Raised when an OOTP export is missing, incomplete or unreadable."""


def find_export_folder(path):
    """Return the folder that holds the exported CSVs, given the folder the user pointed at.

    Accepts the csv folder itself, its parent (import_export), or the league folder (*.lg).
    """
    base = Path(path).expanduser()
    for candidate in (base, base / "csv", base / "import_export" / "csv"):
        if (candidate / "players.csv").is_file():
            return candidate
    raise ExportError(
        f"No OOTP export found at {base}. Look for players.csv in the league's import_export/csv folder "
        "(in OOTP: Game Settings > Database > Database Tools > Export data to CSV files)."
    )


def find_default_export():
    """Look in the usual Windows locations for the most recently exported OOTP league.

    Raises ExportError if nothing is found, so the caller can ask for an explicit path.
    """
    documents = [Path.home() / "Documents", Path.home() / "OneDrive" / "Documents"]
    pattern = "Out of the Park Developments/OOTP Baseball */saved_games/*.lg/import_export/csv/players.csv"
    found = [match for folder in documents for match in folder.glob(pattern)]
    if not found:
        raise ExportError("Could not find an OOTP export automatically. Pass the folder with --source.")
    newest = max(found, key=lambda match: match.stat().st_mtime)
    return newest.parent


def validate_export(folder):
    """Check every required file exists and has the required columns.

    All problems are collected and reported together, so the user can fix them in one go.
    """
    folder = Path(folder)
    problems = []
    for filename, columns in REQUIRED_COLUMNS.items():
        file_path = folder / filename
        if not file_path.is_file():
            problems.append(f"missing file: {filename}")
            continue
        try:
            header = pd.read_csv(file_path, nrows=0).columns
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            problems.append(f"{filename} could not be read ({error})")
            continue
        absent = [column for column in columns if column not in header]
        if absent:
            problems.append(f"{filename} is missing columns: {', '.join(absent)}")
    if problems:
        raise ExportError(f"The export in {folder} is not usable:\n  - " + "\n  - ".join(problems))


def detect_season(folder):
    """Return the season (year) of an export: the latest year in its standings history."""
    standings = load_table(folder, "team_history_record.csv")
    if standings.empty:
        raise ExportError(f"team_history_record.csv in {folder} has no rows, so the season cannot be detected")
    return int(standings["year"].max())


def archive_snapshot(folder, archive_dir, overwrite=False):
    """Copy one export's required files into archive_dir/season_YYYY.

    Returns (season, destination). An existing snapshot is kept unless overwrite is True.
    """
    folder = Path(folder)
    validate_export(folder)
    season = detect_season(folder)
    destination = Path(archive_dir) / f"season_{season}"
    if destination.exists() and not overwrite:
        logger.info("Season %s is already archived at %s; keeping it", season, destination)
        return season, destination
    destination.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_COLUMNS:
        shutil.copyfile(folder / filename, destination / filename)   # contents only, so a read-only source stays editable
    logger.info("Archived season %s to %s", season, destination)
    return season, destination


def list_snapshots(root):
    """Return {season: folder} for every season_YYYY folder under root, oldest first."""
    root = Path(root)
    if not root.is_dir():
        return {}
    found = {}
    for child in root.iterdir():
        match = SEASON_DIR.match(child.name)
        if match and child.is_dir():
            found[int(match.group(1))] = child
    return dict(sorted(found.items()))


def gather_snapshots(source, archive_dir):
    """Return {season: folder} for every season the report can use.

    `source` is either a folder of season_YYYY snapshots (like data/sample) or a single OOTP
    export. A single export is validated, copied into the archive, and the archive is
    returned, so seasons exported in earlier years are included too.
    """
    snapshots = list_snapshots(source)
    if snapshots:
        for season, folder in snapshots.items():
            try:
                validate_export(folder)
            except ExportError as error:
                raise ExportError(f"Snapshot for season {season} is not usable. {error}") from error
        return snapshots
    export_folder = find_export_folder(source)
    archive_snapshot(export_folder, archive_dir)
    return list_snapshots(archive_dir)


def load_table(folder, filename):
    """Read one export file into a DataFrame, keeping only the columns the pipeline uses."""
    if filename not in REQUIRED_COLUMNS:
        raise ExportError(f"{filename} is not one of the files this pipeline reads")
    file_path = Path(folder) / filename
    try:
        # Only empty cells are missing values. (pandas would also read the text "NA" as missing, and
        # North Apollo's abbreviation is NA.)
        return pd.read_csv(file_path, usecols=REQUIRED_COLUMNS[filename], low_memory=False,
                           keep_default_na=False, na_values=[""])
    except FileNotFoundError as error:
        raise ExportError(f"Missing file: {file_path}") from error
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ExportError(f"Could not read {file_path}: {error}") from error
    except ValueError as error:
        raise ExportError(f"{file_path} does not have the expected columns: {error}") from error
