"""Entry point: turn OOTP CSV exports into an end-of-season report.

Examples (run from the repository root):

    python code/project.py                                   # sample league, latest season
    python code/project.py --season all                      # a report for every sample season
    python code/project.py --source "<OOTP csv folder>"      # your own league's export
    python code/project.py --source auto                     # look for the newest OOTP export

Then view the result with:  streamlit run code/dashboard.py
"""
import argparse
import logging
import sys
from pathlib import Path

import acquire
import config as settings
import report
import store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "sample"
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "archive"
DEFAULT_OUTPUT = PROJECT_ROOT / "output"

logger = logging.getLogger("project")


def parse_args(argv=None):
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Build an end-of-season report from OOTP CSV exports.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                        help="a folder of season_YYYY exports, one OOTP csv export folder, or 'auto' "
                             "(default: the sample league)")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE),
                        help="where a single export is saved so later seasons can use its rating snapshot")
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT), help="folder for the report files")
    parser.add_argument("--config", default=None, help="settings file (default: config/rules.yaml)")
    parser.add_argument("--season", default=None, help="season to report on, or 'all' (default: the latest)")
    return parser.parse_args(argv)


def choose_seasons(snapshots, requested):
    """Turn the --season option into a list of seasons that have a snapshot."""
    if not snapshots:
        raise acquire.ExportError("No seasons were found in the source")
    if requested is None:
        return [max(snapshots)]
    if str(requested).lower() == "all":
        return sorted(snapshots)
    try:
        season = int(requested)
    except ValueError as error:
        raise ValueError(f"--season must be a year like 2028 or 'all', not {requested!r}") from error
    if season not in snapshots:
        raise ValueError(f"No snapshot for season {season}. Available seasons: {sorted(snapshots)}")
    return [season]


def run_pipeline(source, archive_dir, out_dir, config_path=None, season=None):
    """Acquire, clean, transform, apply the rules and save. Returns the folders that were written."""
    settings_dict = settings.load_config(config_path)
    source = acquire.find_default_export() if str(source).lower() == "auto" else Path(source)
    snapshots = acquire.gather_snapshots(source, archive_dir)
    written = []
    for chosen in choose_seasons(snapshots, season):
        tables = report.build_report(snapshots, chosen, settings_dict)
        folder = store.save_tables(tables, out_dir, chosen, source=source, config=settings_dict)
        flags = tables["flags"]
        logger.info("Season %s: %s flags across %s teams -> %s", chosen, len(flags), len(tables["team_summary"]),
                    folder)
        written.append(folder)
    return written


def main(argv=None):
    """Command-line wrapper: returns 0 on success and 1 with a plain message on a known problem."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    try:
        run_pipeline(args.source, args.archive, args.out, args.config, args.season)
    except (acquire.ExportError, settings.ConfigError, store.StoreError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    logger.info("Done. View the report with: streamlit run code/dashboard.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
