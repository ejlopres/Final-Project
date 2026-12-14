"""Tests for code/acquire.py: finding, validating, archiving and loading OOTP exports."""
import pytest

from acquire import (REQUIRED_COLUMNS, ExportError, archive_snapshot, detect_season, find_export_folder,
                     gather_snapshots, list_snapshots, load_table, validate_export)


def test_find_export_folder_accepts_csv_folder_itself(make_export, tmp_path):
    folder = make_export(tmp_path / "csv")
    assert find_export_folder(folder) == folder


def test_find_export_folder_looks_inside_league_folder(make_export, tmp_path):
    csv_folder = make_export(tmp_path / "My League.lg" / "import_export" / "csv")
    assert find_export_folder(tmp_path / "My League.lg") == csv_folder


def test_find_export_folder_reports_a_helpful_error(tmp_path):
    with pytest.raises(ExportError, match="No OOTP export found"):
        find_export_folder(tmp_path)


def test_valid_export_passes(make_export, tmp_path):
    validate_export(make_export(tmp_path / "ok"))


def test_validation_lists_every_problem(make_export, tmp_path):
    folder = make_export(tmp_path / "bad", skip=["teams.csv"], drop_columns={"players.csv": ["age"]})
    with pytest.raises(ExportError) as error:
        validate_export(folder)
    message = str(error.value)
    assert "missing file: teams.csv" in message
    assert "players.csv is missing columns: age" in message


def test_empty_file_is_reported_not_crashed(make_export, tmp_path):
    folder = make_export(tmp_path / "empty")
    (folder / "players.csv").write_text("")
    with pytest.raises(ExportError, match="could not be read"):
        validate_export(folder)


def test_detect_season_uses_latest_standings_year(make_export, tmp_path):
    assert detect_season(make_export(tmp_path / "e", season=2031)) == 2031


def test_archive_copies_required_files_into_season_folder(make_export, tmp_path):
    folder = make_export(tmp_path / "export", season=2029)
    season, destination = archive_snapshot(folder, tmp_path / "archive")
    assert season == 2029
    assert destination.name == "season_2029"
    assert sorted(path.name for path in destination.iterdir()) == sorted(REQUIRED_COLUMNS)


def test_archive_keeps_existing_snapshot_unless_overwrite(make_export, tmp_path):
    folder = make_export(tmp_path / "export", season=2029)
    _, destination = archive_snapshot(folder, tmp_path / "archive")
    (destination / "players.csv").write_text("player_id\n99\n")
    archive_snapshot(folder, tmp_path / "archive")
    assert (destination / "players.csv").read_text() == "player_id\n99\n"
    archive_snapshot(folder, tmp_path / "archive", overwrite=True)
    assert (destination / "players.csv").read_text() != "player_id\n99\n"


def test_archive_refuses_an_invalid_export(make_export, tmp_path):
    folder = make_export(tmp_path / "export", skip=["players.csv"])
    with pytest.raises(ExportError):
        archive_snapshot(folder, tmp_path / "archive")
    assert not (tmp_path / "archive").exists()


def test_list_snapshots_sorts_by_season_and_ignores_other_folders(tmp_path):
    for name in ["season_2028", "season_2026", "notes", "season_abc"]:
        (tmp_path / name).mkdir()
    assert list(list_snapshots(tmp_path)) == [2026, 2028]


def test_list_snapshots_of_missing_folder_is_empty(tmp_path):
    assert list_snapshots(tmp_path / "nope") == {}


def test_gather_snapshots_from_a_folder_of_seasons(make_export, tmp_path):
    make_export(tmp_path / "src" / "season_2027", season=2027)
    make_export(tmp_path / "src" / "season_2028", season=2028)
    assert list(gather_snapshots(tmp_path / "src", tmp_path / "archive")) == [2027, 2028]


def test_gather_snapshots_archives_a_single_export_and_keeps_old_seasons(make_export, tmp_path):
    archive = tmp_path / "archive"
    make_export(archive / "season_2027", season=2027)
    export = make_export(tmp_path / "export", season=2028)
    assert list(gather_snapshots(export, archive)) == [2027, 2028]


def test_gather_snapshots_names_the_bad_season(make_export, tmp_path):
    make_export(tmp_path / "src" / "season_2027", season=2027, skip=["teams.csv"])
    with pytest.raises(ExportError, match="season 2027"):
        gather_snapshots(tmp_path / "src", tmp_path / "archive")


def test_load_table_returns_only_required_columns(make_export, tmp_path):
    frame = load_table(make_export(tmp_path / "e"), "teams.csv")
    assert set(frame.columns) == set(REQUIRED_COLUMNS["teams.csv"])


def test_load_table_rejects_unknown_file_and_missing_file(tmp_path):
    with pytest.raises(ExportError, match="not one of the files"):
        load_table(tmp_path, "awards.csv")
    with pytest.raises(ExportError, match="Missing file"):
        load_table(tmp_path, "players.csv")


def test_sample_league_is_valid_for_every_season(sample_dir):
    snapshots = gather_snapshots(sample_dir, sample_dir / "unused_archive")
    assert list(snapshots) == [2026, 2027, 2028, 2029, 2030]
    assert [detect_season(folder) for folder in snapshots.values()] == [2026, 2027, 2028, 2029, 2030]
