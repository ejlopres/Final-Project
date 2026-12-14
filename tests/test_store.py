"""Tests for code/store.py: saving the report tables and loading them back."""
import json

import pandas as pd
import pytest

import rules
import store


def dummy_tables():
    return {name: pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}) for name in store.TABLE_NAMES}


def test_save_writes_parquet_csv_and_metadata_into_a_season_folder(tmp_path):
    folder = store.save_tables(dummy_tables(), tmp_path, 2028, source="somewhere", config={"min_pa": 200})
    assert folder == tmp_path / "season_2028"
    for name in store.TABLE_NAMES:
        assert (folder / f"{name}.parquet").is_file()
        assert (folder / f"{name}.csv").is_file()
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["season"] == 2028
    assert metadata["tables"]["flags"] == 2
    assert metadata["config"] == {"min_pa": 200}


def test_saved_tables_load_back_identically(tmp_path):
    tables = dummy_tables()
    store.save_tables(tables, tmp_path, 2028)
    loaded = store.load_tables(tmp_path, 2028)
    assert set(loaded) == set(tables)
    pd.testing.assert_frame_equal(loaded["flags"], tables["flags"], check_dtype=False)


def test_flags_with_blank_player_ids_survive_a_round_trip(tmp_path):
    tables = dummy_tables()
    flags = pd.DataFrame({"season": [2028, 2028], "team_id": [1, 1], "abbr": ["LA", "LA"],
                          "team": ["Los Angeles Condors"] * 2, "player_id": pd.array([5, pd.NA], dtype="Int64"),
                          "name": ["Ann", ""], "rule": ["Aging core", "Weak position"], "detail": ["a", "b"]})
    tables["flags"] = flags
    store.save_tables(tables, tmp_path, 2028)
    loaded = store.load_tables(tmp_path, 2028)["flags"]
    assert loaded["player_id"].isna().tolist() == [False, True]


def test_an_empty_flags_table_round_trips(tmp_path):
    tables = dummy_tables()
    tables["flags"] = rules.empty_flags().astype({"player_id": "Int64"})
    store.save_tables(tables, tmp_path, 2028)
    assert store.load_tables(tmp_path, 2028)["flags"].empty


def test_list_saved_seasons_is_sorted_and_ignores_incomplete_folders(tmp_path):
    store.save_tables(dummy_tables(), tmp_path, 2028)
    store.save_tables(dummy_tables(), tmp_path, 2026)
    (tmp_path / "season_2027").mkdir()
    (tmp_path / "notes").mkdir()
    assert store.list_saved_seasons(tmp_path) == [2026, 2028]


def test_list_saved_seasons_of_a_missing_folder_is_empty(tmp_path):
    assert store.list_saved_seasons(tmp_path / "nope") == []


def test_loading_a_season_that_was_never_saved_tells_the_user_what_to_do(tmp_path):
    with pytest.raises(store.StoreError, match="Run the pipeline first"):
        store.load_tables(tmp_path, 2028)


def test_loading_an_incomplete_report_names_the_missing_file(tmp_path):
    folder = store.save_tables(dummy_tables(), tmp_path, 2028)
    (folder / "flags.parquet").unlink()
    with pytest.raises(store.StoreError, match="flags.parquet"):
        store.load_tables(tmp_path, 2028)


def test_metadata_round_trip_and_missing_metadata(tmp_path):
    store.save_tables(dummy_tables(), tmp_path, 2028, source="src")
    assert store.load_metadata(tmp_path, 2028)["source"] == "src"
    with pytest.raises(store.StoreError):
        store.load_metadata(tmp_path, 1999)


def test_writing_to_an_unwritable_place_is_a_store_error(tmp_path):
    blocker = tmp_path / "file.txt"
    blocker.write_text("not a folder")
    with pytest.raises(store.StoreError, match="Could not write"):
        store.save_tables(dummy_tables(), blocker, 2028)


# ------------------------------------------------------------- concern levels
def test_concern_levels_round_trip_and_merge(tmp_path):
    store.season_folder(tmp_path, 2028).mkdir(parents=True)
    assert store.load_tiers(tmp_path, 2028) == {}
    first = store.concern_key("LA", "Expiring star", "Al Ace", "ends")
    second = store.concern_key("SJ", "Weak position", "", "SS: 0.1 WAR")
    store.save_tiers(tmp_path, 2028, {first: "Low"})
    store.save_tiers(tmp_path, 2028, {second: "High"})
    assert store.load_tiers(tmp_path, 2028) == {first: "Low", second: "High"}
    store.save_tiers(tmp_path, 2028, {first: "Dismissed"})
    assert store.load_tiers(tmp_path, 2028)[first] == "Dismissed"


def test_saving_levels_to_a_missing_folder_raises_store_error(tmp_path):
    with pytest.raises(store.StoreError):
        store.save_tiers(tmp_path / "nope", 2028, {"a": "High"})
