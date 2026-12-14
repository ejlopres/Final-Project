"""Shrink full OOTP exports into the small sample league that is committed with the project.

A full MLB-style export is 20-35 MB per season. The pipeline reads only some columns of some
files (acquire.REQUIRED_COLUMNS), and for the career stats tables only the major league rows.
This script keeps just that, so each season is a few MB and the project is quick to clone.

Usage:  python code/make_sample.py <export folder> [<export folder> ...] --out data/sample
Each export folder must be one season's CSV folder; the season comes from the newest year in
its team_history_record.csv.
"""
import argparse
import logging
import sys
from pathlib import Path

import acquire

logger = logging.getLogger(__name__)

MAJOR_LEVEL = 1
CAREER_FILES = ("players_career_batting_stats.csv", "players_career_pitching_stats.csv",
                "players_career_fielding_stats.csv")


def slim_export(folder, out_dir):
    """Write the slimmed copy of one export into out_dir/season_YYYY and return the season.

    Only the needed columns are kept; career stats keep major league rows only, and retired
    players who never played in the majors are dropped from the player tables (a player who
    retired after this season is kept, because he still played in it).
    """
    folder = acquire.find_export_folder(folder)
    tables = {filename: acquire.load_table(folder, filename) for filename in acquire.REQUIRED_COLUMNS}
    season = int(tables["team_history_record.csv"]["year"].max())
    majors = {filename: table[table["level_id"] == MAJOR_LEVEL] for filename, table in tables.items()
              if filename in CAREER_FILES}
    played = set().union(*(set(table["player_id"]) for table in majors.values()))
    retired = set(tables["players.csv"].loc[tables["players.csv"]["retired"] == 1, "player_id"]) - played
    target = Path(out_dir) / f"season_{season}"
    target.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        if filename in CAREER_FILES:
            table = majors[filename]
        elif "player_id" in table.columns:
            table = table[~table["player_id"].isin(retired)]
        table.to_csv(target / filename, index=False)
    logger.info("Wrote the %s sample to %s", season, target)
    return season


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Shrink full OOTP exports into the committed sample league.")
    parser.add_argument("folders", nargs="+", help="one CSV export folder per season")
    parser.add_argument("--out", default="data/sample", help="where to write season_YYYY folders")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        for folder in args.folders:
            slim_export(folder, args.out)
    except acquire.ExportError as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
