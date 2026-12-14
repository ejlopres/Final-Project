"""Tests for code/clean.py: filters, stint merging, rate stats, names, dates and contracts."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import clean
from acquire import load_table


def batting_row(**overrides):
    """A raw career-batting row (major league, full season) with sensible defaults."""
    row = {"player_id": 1, "year": 2028, "team_id": 1, "level_id": 1, "split_id": 1, "g": 150, "pa": 600,
           "ab": 500, "h": 150, "d": 30, "t": 5, "hr": 20, "bb": 60, "hp": 5, "sf": 5, "war": 4.0}
    row.update(overrides)
    return row


def pitching_row(**overrides):
    """A raw career-pitching row (major league, full season) with sensible defaults."""
    row = {"player_id": 1, "year": 2028, "team_id": 1, "level_id": 1, "split_id": 1, "outs": 540, "er": 60,
           "g": 30, "gs": 30, "s": 0, "war": 3.0}
    row.update(overrides)
    return row


# ---------------------------------------------------------------- safe_divide
def test_safe_divide_returns_nan_for_zero_denominator():
    result = clean.safe_divide(pd.Series([1, 2, 3]), pd.Series([2, 0, 4]))
    assert result[0] == 0.5
    assert np.isnan(result[1])
    assert result[2] == 0.75


# ------------------------------------------------------------------- batting
def test_ops_matches_hand_calculation():
    batting = clean.add_ops(pd.DataFrame([batting_row()]))
    # OBP = (150 + 60 + 5) / (500 + 60 + 5 + 5) = 215 / 570; SLG = (150 + 30 + 10 + 60) / 500 = 0.5
    assert batting.loc[0, "obp"] == pytest.approx(215 / 570)
    assert batting.loc[0, "slg"] == pytest.approx(0.5)
    assert batting.loc[0, "ops"] == pytest.approx(215 / 570 + 0.5)


def test_ops_is_nan_when_there_are_no_at_bats():
    batting = clean.add_ops(pd.DataFrame([batting_row(ab=0, h=0, d=0, t=0, hr=0, bb=0, hp=0, sf=0, pa=0)]))
    assert np.isnan(batting.loc[0, "ops"])


def test_clean_batting_keeps_only_major_league_full_season_rows():
    raw = pd.DataFrame([
        batting_row(player_id=1),
        batting_row(player_id=2, level_id=2),       # Triple A
        batting_row(player_id=3, split_id=2),       # a split, not the full season
        batting_row(player_id=4, level_id=10),      # all-star game
    ])
    assert list(clean.clean_batting(raw)["player_id"]) == [1]


def test_stints_are_summed_and_credited_to_the_team_with_most_plate_appearances():
    raw = pd.DataFrame([
        batting_row(team_id=3, pa=100, ab=90, h=20, d=0, t=0, hr=0, bb=8, hp=1, sf=1, war=0.5),
        batting_row(team_id=5, pa=400, ab=360, h=100, d=20, t=2, hr=15, bb=35, hp=3, sf=2, war=3.0),
    ])
    result = clean.clean_batting(raw)
    assert len(result) == 1
    assert result.loc[0, "team_id"] == 5
    assert result.loc[0, "pa"] == 500
    assert result.loc[0, "h"] == 120
    assert result.loc[0, "war"] == pytest.approx(3.5)


def test_ops_uses_summed_totals_not_an_average_of_stint_ops():
    raw = pd.DataFrame([
        batting_row(team_id=3, pa=10, ab=10, h=10, d=0, t=0, hr=0, bb=0, hp=0, sf=0),   # 10-for-10
        batting_row(team_id=5, pa=490, ab=490, h=0, d=0, t=0, hr=0, bb=0, hp=0, sf=0),  # 0-for-490
    ])
    # 10 hits in 500 AB is a .020 average and a .040 OPS, not the 2.000 / 2 = 1.000 that averaging the two stints' OPS would give
    assert clean.clean_batting(raw).loc[0, "ops"] == pytest.approx(0.04)


# ------------------------------------------------------------------ pitching
def test_era_and_innings_from_outs():
    pitching = clean.clean_pitching(pd.DataFrame([pitching_row()]))
    assert pitching.loc[0, "ip"] == pytest.approx(180)
    assert pitching.loc[0, "era"] == pytest.approx(3.0)   # 60 ER * 27 / 540 outs


def test_era_is_nan_with_no_outs():
    pitching = clean.clean_pitching(pd.DataFrame([pitching_row(outs=0, er=2)]))
    assert np.isnan(pitching.loc[0, "era"])


def test_starter_and_reliever_roles_follow_the_starter_share():
    raw = pd.DataFrame([
        pitching_row(player_id=1, g=30, gs=30),
        pitching_row(player_id=2, g=60, gs=0),
        pitching_row(player_id=3, g=20, gs=10),     # exactly half starts
        pitching_row(player_id=4, g=20, gs=9),
    ])
    roles = clean.clean_pitching(raw).set_index("player_id")["role"]
    assert roles.to_dict() == {1: "starter", 2: "reliever", 3: "starter", 4: "reliever"}
    stricter = clean.clean_pitching(raw, starter_share=0.8).set_index("player_id")["role"]
    assert stricter[3] == "reliever"


def test_pitcher_stints_are_merged():
    raw = pd.DataFrame([pitching_row(team_id=2, outs=90, er=10, g=10, gs=0),
                        pitching_row(team_id=4, outs=360, er=40, g=40, gs=0)])
    result = clean.clean_pitching(raw)
    assert len(result) == 1
    assert result.loc[0, "team_id"] == 4
    assert result.loc[0, "outs"] == 450
    assert result.loc[0, "era"] == pytest.approx(40 * 27 / 450 + 10 * 27 / 450)


# ------------------------------------------------------------------- players
def raw_players(**overrides):
    row = {"player_id": 7, "team_id": 2, "league_id": 200, "position": 6, "role": 0, "first_name": " Ann ",
           "last_name": "Lee", "age": 27, "date_of_birth": "2001-3-9", "organization_id": 2, "free_agent": 0,
           "retired": 0}
    row.update(overrides)
    return pd.DataFrame([row])


def test_player_name_is_joined_and_trimmed():
    assert clean.clean_players(raw_players()).loc[0, "name"] == "Ann Lee"


def test_birth_date_without_zero_padding_is_parsed():
    assert clean.clean_players(raw_players()).loc[0, "birth_date"] == pd.Timestamp("2001-03-09")


def test_bad_birth_date_becomes_missing_instead_of_crashing():
    assert pd.isna(clean.clean_players(raw_players(date_of_birth="not a date")).loc[0, "birth_date"])


def test_position_labels_and_unknown_code():
    players = pd.concat([raw_players(position=6), raw_players(position=99)], ignore_index=True)
    assert list(clean.clean_players(players)["pos_label"]) == ["SS", "?"]


def test_current_team_is_renamed_so_it_cannot_clash_with_stats_team():
    assert "current_team_id" in clean.clean_players(raw_players()).columns
    assert "team_id" not in clean.clean_players(raw_players()).columns


# --------------------------------------------------------------------- teams
def test_only_major_league_teams_are_kept_with_a_full_name():
    raw = pd.DataFrame({
        "team_id": [1, 9, 17], "name": ["Los Angeles", "Columbus", "Sub League 1"],
        "abbr": ["LA", "COL", "SL1"], "nickname": ["Condors", "Blasters", "All-Stars"],
        "league_id": [200, 201, 200], "sub_league_id": [0, 0, 0], "division_id": [1, 0, 0],
        "level": [1, 2, 1], "allstar_team": [0, 0, 1],
    })
    teams = clean.clean_teams(raw)
    assert list(teams["team_id"]) == [1]
    assert teams.loc[0, "team"] == "Los Angeles Condors"


# ----------------------------------------------------------------- contracts
def test_last_contract_year_and_exclusions():
    raw = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5], "team_id": [1, 1, 0, 9, 1], "is_major": [1, 1, 1, 0, 1],
        "season_year": [2028, 2027, 0, 2028, 2028], "years": [1, 3, 0, 2, 2],
    })
    contracts = clean.clean_contracts(raw).set_index("player_id")["last_year"]
    assert contracts.to_dict() == {1: 2028, 2: 2029, 5: 2029}


def test_player_with_two_contract_rows_keeps_the_latest_end_year():
    raw = pd.DataFrame({"player_id": [1, 1], "team_id": [1, 1], "is_major": [1, 1],
                        "season_year": [2026, 2028], "years": [1, 3]})
    assert clean.clean_contracts(raw).loc[0, "last_year"] == 2030


# ------------------------------------------------------------------- ratings
def test_rating_columns_are_shortened():
    raw = pd.DataFrame({"player_id": [1], "batting_ratings_overall_contact": [4],
                        "batting_ratings_overall_power": [6], "batting_ratings_overall_eye": [2]})
    result = clean.clean_hitter_ratings(raw, ["contact", "power"])
    assert list(result.columns) == ["player_id", "contact", "power"]
    assert result.loc[0, "power"] == 6


def test_pitcher_ratings_use_the_pitching_prefix():
    raw = pd.DataFrame({"player_id": [1], "pitching_ratings_overall_stuff": [7]})
    assert clean.clean_pitcher_ratings(raw, ["stuff"]).loc[0, "stuff"] == 7


# ----------------------------------------------------------------- standings
def test_standings_rename_division_finish():
    raw = pd.DataFrame({"team_id": [1], "year": [2028], "g": [162], "w": [100], "l": [62], "pos": [1],
                        "pct": [0.617]})
    assert "division_rank" in clean.clean_standings(raw).columns


# ------------------------------------------------- the real sample league
@pytest.fixture(scope="module")
def sample_2028():
    folder = Path(__file__).resolve().parent.parent / "data" / "sample" / "season_2028"
    return {name: load_table(folder, name) for name in
            ["players.csv", "teams.csv", "players_career_batting_stats.csv", "players_career_pitching_stats.csv",
             "players_contract.csv"]}


def test_sample_has_thirty_major_league_teams(sample_2028):
    teams = clean.clean_teams(sample_2028["teams.csv"])
    assert len(teams) == 30 and teams["abbr"].is_unique


def test_sample_batting_has_one_row_per_player_season(sample_2028):
    batting = clean.clean_batting(sample_2028["players_career_batting_stats.csv"])
    assert not batting.duplicated(["player_id", "year"]).any()
    assert sorted(batting["year"].unique()) == [2026, 2027, 2028]


def test_sample_best_2028_hitter_matches_the_step_2_experiment(sample_2028):
    batting = clean.clean_batting(sample_2028["players_career_batting_stats.csv"])
    qualified = batting[(batting["year"] == 2028) & (batting["pa"] >= 200)]
    best = qualified.sort_values("war", ascending=False).iloc[0]
    assert best["player_id"] == 2665
    assert best["war"] == pytest.approx(8.46, abs=0.01)
    assert best["ops"] == pytest.approx(0.928, abs=0.001)


def test_sample_pitching_has_sensible_values(sample_2028):
    pitching = clean.clean_pitching(sample_2028["players_career_pitching_stats.csv"])
    assert not pitching.duplicated(["player_id", "year"]).any()
    regulars = pitching[pitching["ip"] >= 50]
    assert regulars["era"].between(0, 15).all()
    assert set(pitching["role"]) == {"starter", "reliever"}


def test_sample_contracts_have_one_row_per_player(sample_2028):
    contracts = clean.clean_contracts(sample_2028["players_contract.csv"])
    assert contracts["player_id"].is_unique


def test_every_sample_player_has_a_name_and_birth_date(sample_2028):
    players = clean.clean_players(sample_2028["players.csv"])
    assert (players["name"].str.len() > 0).all()
    assert players["birth_date"].notna().all()


# ------------------------------------------------------- salaries, potential, levels
def raw_contract(**overrides):
    row = {"player_id": 1, "team_id": 1, "is_major": 1, "season_year": 2026, "years": 4,
           **{f"salary{index}": 0 for index in range(15)}}
    row.update({"salary0": 7_000_000, "salary1": 7_500_000, "salary2": 8_000_000, "salary3": 8_500_000})
    row.update(overrides)
    return pd.DataFrame([row])


def test_salary_is_the_column_for_the_requested_season():
    salaries = clean.clean_salaries(raw_contract(), 2028)
    assert salaries.loc[0, "salary"] == 8_000_000 and salaries.loc[0, "last_year"] == 2029


def test_no_salary_for_a_season_the_contract_does_not_cover():
    assert clean.clean_salaries(raw_contract(), 2030).empty
    assert clean.clean_salaries(raw_contract(season_year=2029), 2028).empty


def raw_fielding(**overrides):
    row = {"player_id": 1, "year": 2028, "team_id": 1, "level_id": 1, "split_id": 0, "position": 6, "g": 100,
           "gs": 90, "ip": 800.0}
    row.update(overrides)
    return row


def test_fielding_keeps_major_league_hitters_and_sums_stints():
    raw = pd.DataFrame([raw_fielding(g=60, gs=50, ip=400.0), raw_fielding(g=40, gs=40, ip=350.0),
                        raw_fielding(position=1), raw_fielding(level_id=3, player_id=2)])
    fielding = clean.clean_fielding(raw)
    assert len(fielding) == 1                      # the pitcher (position 1) and the minor leaguer are gone
    row = fielding.iloc[0]
    assert (row["g"], row["gs"], row["ip"], row["pos_label"]) == (100, 90, 750.0, "SS")


def test_service_value_and_league_rules_are_read_straight():
    service = clean.clean_service(pd.DataFrame({"player_id": [1, 1, 2], "mlb_service_years": [6, 6, 2]}))
    assert list(service["player_id"]) == [1, 2] and list(service["mlb_service_years"]) == [6, 2]
    value = clean.clean_value(pd.DataFrame({"player_id": [1, 2], "oa_rating": [5, 3], "pot_rating": [7, 4]}))
    assert value.loc[0, "pot_rating"] == 7
    leagues = pd.DataFrame({"league_id": [200, 201], "rules_fa_minimum_years": [6, 3],
                            "rules_salary_arbitration_minimum_years": [3, 1], "rules_schedule_games_per_team": [162, 140],
                            "rules_minimum_salary": [780000, 1]})
    assert clean.clean_league_rules(leagues, 200) == {"fa_years": 6, "arbitration_years": 3, "games": 162,
                                                      "minimum_salary": 780000}
    with pytest.raises(ValueError):
        clean.clean_league_rules(leagues, 999)


def test_pitchers_get_an_sp_or_rp_slot():
    players = pd.concat([raw_players(position=1, role=11), raw_players(player_id=8, position=1, role=13),
                         raw_players(player_id=9)], ignore_index=True)
    assert list(clean.clean_players(players)["slot"]) == ["SP", "RP", "SS"]


def test_team_levels_drop_all_star_teams(sample_2028):
    levels = clean.team_levels(sample_2028["teams.csv"])
    assert set(levels["level"]) == {1, 2, 3, 4, 5, 6} and len(levels) == 180


def test_sample_salaries_have_one_row_per_player(sample_2028):
    salaries = clean.clean_salaries(sample_2028["players_contract.csv"], 2028)
    assert salaries["player_id"].is_unique and (salaries["salary"] >= 0).all()
