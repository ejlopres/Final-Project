"""End-to-end tests: run the whole pipeline (acquire -> clean -> transform -> rules -> save)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import project
import rules
import store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE = PROJECT_ROOT / "data" / "sample"


def run(out_dir, archive, **options):
    """Run the pipeline on the sample league (or another source) and return the folders written."""
    source = options.pop("source", SAMPLE)
    return project.run_pipeline(source, archive, out_dir, **options)


# ------------------------------------------------------------ the default run
def test_default_run_writes_the_latest_season(tmp_path):
    folders = run(tmp_path / "out", tmp_path / "archive")
    assert [folder.name for folder in folders] == ["season_2030"]
    tables = store.load_tables(tmp_path / "out", 2030)
    assert set(tables) == set(store.TABLE_NAMES)
    assert len(tables["team_summary"]) == 30
    assert len(tables["flags"]) == 317


def test_flag_counts_in_the_summary_add_up_to_the_flags(tmp_path):
    run(tmp_path / "out", tmp_path / "archive")
    tables = store.load_tables(tmp_path / "out", 2030)
    assert tables["team_summary"]["flag_count"].sum() == len(tables["flags"])
    assert set(tables["flags"]["rule"]) == set(rules.RULE_ORDER)


def test_running_twice_gives_identical_flags(tmp_path):
    run(tmp_path / "one", tmp_path / "archive")
    run(tmp_path / "two", tmp_path / "archive")
    first = (tmp_path / "one" / "season_2030" / "flags.csv").read_text()
    second = (tmp_path / "two" / "season_2030" / "flags.csv").read_text()
    assert first == second


def test_top_performers_and_improvers_are_filled_in(tmp_path):
    run(tmp_path / "out", tmp_path / "archive")
    tables = store.load_tables(tmp_path / "out", 2030)
    assert len(tables["top_performers"]) == 10
    assert tables["top_performers"].iloc[0]["name"] == "Ricky DiNucci"
    assert (tables["year_over_year"]["kind"] == "hitter").sum() == 290
    assert tables["rating_changes"]["name"].notna().all()


# ---------------------------------------------------------------- other seasons
def test_an_older_season_uses_its_own_snapshot_for_contracts(tmp_path):
    run(tmp_path / "out", tmp_path / "archive", season="2027")
    flags = store.load_tables(tmp_path / "out", 2027)["flags"]
    assert (flags["rule"] == rules.EXPIRING_STAR).sum() == 10      # 2030's contracts file gives only 5
    assert store.load_metadata(tmp_path / "out", 2027)["season"] == 2027


def test_all_seasons_builds_a_report_for_each_and_the_first_has_no_history_rules(tmp_path):
    folders = run(tmp_path / "out", tmp_path / "archive", season="all")
    assert [folder.name for folder in folders] == ["season_2026", "season_2027", "season_2028", "season_2029", "season_2030"]
    first = store.load_tables(tmp_path / "out", 2026)["flags"]
    assert not first["rule"].isin([rules.PRODUCTION_DROP, rules.RATING_DECLINE]).any()
    assert store.list_saved_seasons(tmp_path / "out") == [2026, 2027, 2028, 2029, 2030]


def test_unknown_season_is_rejected_with_the_available_ones(tmp_path):
    with pytest.raises(ValueError, match=r"\[2026, 2027, 2028, 2029, 2030\]"):
        run(tmp_path / "out", tmp_path / "archive", season="1999")


# ------------------------------------------------------ same-export and sources
def test_stats_for_both_years_come_from_the_latest_export_only(tmp_path):
    """Older snapshots' career-stat files must not matter: they were recalculated between exports."""
    copy = tmp_path / "sample_copy"
    shutil.copytree(SAMPLE, copy, copy_function=shutil.copyfile)
    for season in (2026, 2027, 2028, 2029):
        for name in ("players_career_batting_stats.csv", "players_career_pitching_stats.csv",
                     "players_career_fielding_stats.csv"):
            path = copy / f"season_{season}" / name
            path.write_text(path.read_text().splitlines()[0] + "\n")        # keep only the header
    run(tmp_path / "normal", tmp_path / "a1")
    run(tmp_path / "blanked", tmp_path / "a2", source=copy)
    normal = (tmp_path / "normal" / "season_2030" / "flags.csv").read_text()
    blanked = (tmp_path / "blanked" / "season_2030" / "flags.csv").read_text()
    assert normal == blanked


def test_a_single_export_is_archived_and_reported_without_rating_history(tmp_path):
    export = tmp_path / "export" / "csv"
    shutil.copytree(SAMPLE / "season_2030", export, copy_function=shutil.copyfile)
    folders = run(tmp_path / "out", tmp_path / "archive", source=export)
    assert (tmp_path / "archive" / "season_2030" / "players.csv").is_file()
    assert [folder.name for folder in folders] == ["season_2030"]
    tables = store.load_tables(tmp_path / "out", 2030)
    assert tables["rating_changes"].empty
    assert not (tables["flags"]["rule"] == rules.RATING_DECLINE).any()


def test_a_second_export_joins_the_archive_and_brings_back_rating_history(tmp_path):
    archive = tmp_path / "archive"
    shutil.copytree(SAMPLE / "season_2029", archive / "season_2029", copy_function=shutil.copyfile)
    export = tmp_path / "export"
    shutil.copytree(SAMPLE / "season_2030", export, copy_function=shutil.copyfile)
    run(tmp_path / "out", archive, source=export)
    assert (store.load_tables(tmp_path / "out", 2030)["rating_changes"]["previous_season"] == 2029).all()


def test_a_changed_settings_file_changes_the_report(tmp_path):
    settings = tmp_path / "rules.yaml"
    settings.write_text("expiring_star:\n  min_war: 100\n")
    run(tmp_path / "out", tmp_path / "archive", config_path=settings)
    flags = store.load_tables(tmp_path / "out", 2030)["flags"]
    assert not (flags["rule"] == rules.EXPIRING_STAR).any()
    assert store.load_metadata(tmp_path / "out", 2030)["config"]["expiring_star"]["min_war"] == 100


# --------------------------------------------------------------------- the CLI
def test_choose_seasons():
    snapshots = {2026: "a", 2027: "b", 2028: "c"}
    assert project.choose_seasons(snapshots, None) == [2028]
    assert project.choose_seasons(snapshots, "all") == [2026, 2027, 2028]
    assert project.choose_seasons(snapshots, "2027") == [2027]
    with pytest.raises(ValueError, match="year like 2028"):
        project.choose_seasons(snapshots, "abc")


def test_main_succeeds_on_the_sample(tmp_path, capsys):
    assert project.main(["--out", str(tmp_path / "out"), "--archive", str(tmp_path / "a")]) == 0
    assert (tmp_path / "out" / "season_2030" / "flags.csv").is_file()


@pytest.mark.parametrize("extra", [["--source", "{tmp}/missing"], ["--season", "abc"], ["--config", "{tmp}/nope.yaml"]])
def test_main_reports_known_problems_with_a_message_and_exit_code_1(tmp_path, capsys, extra):
    extra = [part.replace("{tmp}", str(tmp_path)) for part in extra]
    code = project.main(["--out", str(tmp_path / "out"), "--archive", str(tmp_path / "a"), *extra])
    assert code == 1
    assert capsys.readouterr().err.startswith("Error: ")


def test_the_script_runs_from_any_folder_as_a_command(tmp_path):
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "code" / "project.py"), "--out", str(tmp_path / "out"),
                             "--archive", str(tmp_path / "a")], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert pd.read_csv(tmp_path / "out" / "season_2030" / "team_summary.csv").shape[0] == 30


# ------------------------------------------------------- small samples and the sample tool
def test_improver_highlight_uses_everyone_who_played_in_both_seasons(tmp_path):
    """A player under the playing time minimum last year can still be a team's biggest improver."""
    run(tmp_path / "out", tmp_path / "archive")
    tables = store.load_tables(tmp_path / "out", 2030)
    roster = tables["roster_change"]
    regulars = set(tables["year_over_year"]["player_id"])
    small = roster[roster["small_sample"] & roster["war_change"].notna()]
    assert not small.empty and not set(small["player_id"]) <= regulars
    # The concern rules still use the strict regulars-only table.
    assert set(tables["year_over_year"]["player_id"]) < set(roster["player_id"])
    best = roster[roster["abbr"] == "BRO"].dropna(subset=["war_change"]).sort_values("war_change").iloc[-1]
    assert best["war_change"] >= tables["year_over_year"].query("abbr == 'BRO'")["war_change"].max()


def test_make_sample_keeps_only_what_the_pipeline_needs(tmp_path):
    import make_sample
    season = make_sample.slim_export(SAMPLE / "season_2030", tmp_path)
    folder = tmp_path / "season_2030"
    assert season == 2030 and folder.is_dir()
    career = pd.read_csv(folder / "players_career_fielding_stats.csv")
    assert (career["level_id"] == 1).all()                      # major league rows only
    assert set(pd.read_csv(folder / "leagues.csv").columns) >= {"rules_fa_minimum_years"}
    run(tmp_path / "out", tmp_path / "archive", source=tmp_path)    # the slimmed copy still runs
    assert (tmp_path / "out" / "season_2030" / "flags.csv").is_file()
