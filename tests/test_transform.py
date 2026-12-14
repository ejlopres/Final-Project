"""Tests for code/transform.py: combining tables, year-over-year, pivots and rating changes."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import clean
import transform
from acquire import gather_snapshots, load_table
from config import load_config

CONFIG = {"min_pa": 200, "min_ip": 50}

TEAMS = pd.DataFrame({"team_id": [1, 2], "team": ["Los Angeles Condors", "San Jose Glory"], "abbr": ["LA", "SJ"]})
PLAYERS = pd.DataFrame({
    "player_id": [10, 11, 12, 20, 21],
    "name": ["Hal Hitter", "Ivy Infield", "Bob Bench", "Pat Pitcher", "Rae Reliever"],
    "age": [30, 24, 35, 28, 26],
    "pos_label": ["SS", "1B", "C", "P", "P"],
})


def hitters(rows):
    frame = pd.DataFrame(rows, columns=["player_id", "year", "team_id", "pa", "war", "ops"])
    return frame.assign(g=frame["pa"] // 4)      # about four plate appearances a game


def pitchers(rows):
    frame = pd.DataFrame(rows, columns=["player_id", "year", "team_id", "ip", "war", "era", "role"])
    games = np.where(frame["role"] == "starter", frame["ip"] // 6, frame["ip"]).astype(int)
    return frame.assign(g=games, gs=np.where(frame["role"] == "starter", games, 0))


def seasons_fixture():
    bat = hitters([
        (10, 2027, 1, 600, 5.0, 0.900), (10, 2028, 1, 620, 3.0, 0.800),
        (11, 2027, 2, 150, 1.0, 0.700), (11, 2028, 2, 650, 4.0, 0.850),   # 150 PA last year: not qualified
        (12, 2028, 1, 80, 0.5, 0.650),                                     # bench: not qualified
    ])
    pit = pitchers([
        (20, 2027, 1, 180.0, 4.0, 3.00, "starter"), (20, 2028, 1, 190.0, 2.0, 3.90, "starter"),
        (21, 2028, 2, 60.0, 1.0, 3.50, "reliever"),
    ])
    return transform.build_player_seasons(bat, pit, PLAYERS, TEAMS, CONFIG)


# ------------------------------------------------------------ player seasons
def test_player_seasons_stack_hitters_and_pitchers_with_names_and_teams():
    seasons = seasons_fixture()
    assert len(seasons) == 8
    assert set(seasons["kind"]) == {"hitter", "pitcher"}
    row = seasons[(seasons["player_id"] == 10) & (seasons["year"] == 2028)].iloc[0]
    assert (row["name"], row["abbr"], row["pos_label"]) == ("Hal Hitter", "LA", "SS")


def test_qualified_flag_uses_plate_appearances_and_innings():
    seasons = seasons_fixture().set_index(["player_id", "year"])["qualified"]
    assert seasons[(10, 2028)] and not seasons[(11, 2027)] and not seasons[(12, 2028)]
    assert seasons[(21, 2028)]          # 60 IP is above the 50 IP minimum


def test_stats_for_the_other_kind_are_missing_not_zero():
    seasons = seasons_fixture()
    assert seasons.loc[seasons["kind"] == "pitcher", "ops"].isna().all()
    assert seasons.loc[seasons["kind"] == "hitter", "era"].isna().all()


def test_rows_for_teams_outside_the_major_league_are_dropped():
    bat = hitters([(10, 2028, 1, 600, 3.0, 0.8), (11, 2028, 99, 600, 3.0, 0.8)])
    result = transform.build_player_seasons(bat, pitchers([]), PLAYERS, TEAMS, CONFIG)
    assert list(result["player_id"]) == [10]


def test_player_missing_from_the_players_table_gets_a_placeholder_name():
    bat = hitters([(777, 2028, 1, 600, 3.0, 0.8)])
    result = transform.build_player_seasons(bat, pitchers([]), PLAYERS, TEAMS, CONFIG)
    assert result.loc[0, "name"] == "Player 777"
    assert result.loc[0, "pos_label"] == "?"


# ------------------------------------------------------------------- rankings
def test_rank_within_team_orders_by_war():
    frame = pd.DataFrame({"team_id": [1, 1, 2], "war": [2.0, 5.0, 1.0]})
    assert list(transform.rank_within_team(frame)["team_rank"]) == [2, 1, 1]


def test_season_performers_ranks_only_qualified_players_of_that_season():
    performers = transform.season_performers(seasons_fixture(), 2028)
    la = performers[performers["team_id"] == 1].set_index("name")["team_rank"]
    assert la.to_dict() == {"Hal Hitter": 1, "Pat Pitcher": 2}
    assert "Bob Bench" not in performers["name"].values


def test_top_performers_limits_and_sorts_league_wide():
    top = transform.top_performers(seasons_fixture(), 2028, 2)
    assert list(top["name"]) == ["Ivy Infield", "Hal Hitter"]


# ---------------------------------------------------------------- year over year
def test_year_over_year_needs_a_qualified_season_in_both_years():
    yoy = transform.year_over_year(seasons_fixture(), 2028)
    assert set(yoy["name"]) == {"Hal Hitter", "Pat Pitcher"}     # Ivy had only 150 PA in 2027


def test_year_over_year_changes():
    yoy = transform.year_over_year(seasons_fixture(), 2028).set_index("name")
    assert yoy.loc["Hal Hitter", "war_change"] == pytest.approx(-2.0)
    assert yoy.loc["Hal Hitter", "ops_change"] == pytest.approx(-0.1)
    assert yoy.loc["Pat Pitcher", "era_change"] == pytest.approx(0.9)
    assert np.isnan(yoy.loc["Hal Hitter", "era_change"])


def test_year_over_year_does_not_mix_a_hitter_row_with_a_pitcher_row():
    bat = hitters([(10, 2027, 1, 600, 5.0, 0.9)])
    pit = pitchers([(10, 2028, 1, 100.0, 2.0, 3.5, "starter")])
    seasons = transform.build_player_seasons(bat, pit, PLAYERS, TEAMS, CONFIG)
    assert transform.year_over_year(seasons, 2028).empty


# ---------------------------------------------------------------- position WAR
def test_position_war_has_every_team_and_position_with_zeros_filled_in():
    result = transform.team_position_war(seasons_fixture(), TEAMS, 2028)
    assert len(result) == 2 * len(transform.FIELD_POSITIONS)      # no DH on the fixture teams, so no DH column
    cell = result.set_index(["team_id", "pos_label"])["war"]
    assert cell[(1, "SS")] == pytest.approx(3.0)
    assert cell[(2, "1B")] == pytest.approx(4.0)
    assert cell[(2, "SS")] == 0.0
    assert cell[(1, "C")] == pytest.approx(0.5)       # a bench player's WAR still counts for the position


def test_position_war_ignores_pitchers():
    result = transform.team_position_war(seasons_fixture(), TEAMS, 2028)
    assert "P" not in set(result["pos_label"])


# ----------------------------------------------------------- pitching by role
def test_pitching_by_role_computes_team_and_league_era():
    pit = pd.DataFrame({
        "team_id": [1, 1, 2, 2], "year": 2028, "role": ["starter", "reliever", "starter", "reliever"],
        "er": [30, 10, 60, 20], "outs": [270, 90, 270, 90],
    })
    result = transform.pitching_by_role(pit, TEAMS, 2028).set_index(["team_id", "role"])
    assert result.loc[(1, "starter"), "era"] == pytest.approx(3.0)
    assert result.loc[(2, "starter"), "era"] == pytest.approx(6.0)
    assert result.loc[(1, "starter"), "league_era"] == pytest.approx(4.5)     # (30 + 60) * 27 / 540
    assert result.loc[(2, "starter"), "gap"] == pytest.approx(1.5)
    assert result.loc[(1, "reliever"), "gap"] == pytest.approx(-1.5)


def test_pitching_by_role_only_uses_the_requested_season():
    pit = pd.DataFrame({"team_id": [1, 1], "year": [2027, 2028], "role": "starter", "er": [90, 10], "outs": [90, 90]})
    assert transform.pitching_by_role(pit, TEAMS, 2028).loc[0, "era"] == pytest.approx(3.0)


# -------------------------------------------------------------------- ratings
def rating_frames():
    hit = {2026: pd.DataFrame({"player_id": [1, 2], "contact": [5, 3], "power": [4, 4]}),
           2028: pd.DataFrame({"player_id": [1, 2, 3], "contact": [4, 3, 9], "power": [4, 6, 9]})}
    pit = {2026: pd.DataFrame({"player_id": [20], "stuff": [7]}), 2028: pd.DataFrame({"player_id": [20], "stuff": [6]})}
    return transform.ratings_long(hit, pit)


def test_ratings_long_has_one_row_per_player_rating_and_season():
    long = rating_frames()
    assert len(long) == (2 * 2 + 3 * 2) + (1 + 1)
    assert set(long.columns) == {"player_id", "rating", "value", "kind", "season"}


def test_rating_changes_use_the_latest_earlier_snapshot_even_with_a_gap():
    changes = transform.rating_changes(rating_frames(), 2028)
    assert set(changes["previous_season"]) == {2026}
    row = changes[(changes["player_id"] == 1) & (changes["rating"] == "contact")].iloc[0]
    assert (row["previous"], row["current"], row["change"]) == (5, 4, -1)


def test_rating_changes_skip_players_missing_from_a_snapshot():
    changes = transform.rating_changes(rating_frames(), 2028)
    assert 3 not in set(changes["player_id"])          # player 3 only exists in 2028


def test_rating_changes_for_hitters_and_pitchers_are_kept_apart():
    changes = transform.rating_changes(rating_frames(), 2028)
    stuff = changes[changes["rating"] == "stuff"].iloc[0]
    assert (stuff["kind"], stuff["change"]) == ("pitcher", -1)


def test_rating_changes_are_empty_without_an_earlier_snapshot():
    assert transform.rating_changes(rating_frames(), 2026).empty
    assert list(transform.rating_changes(rating_frames(), 2026).columns) == transform.RATING_CHANGE_COLUMNS


def test_ratings_long_of_nothing_is_empty_with_columns():
    assert transform.ratings_long({}, {}).empty


# ------------------------------------------------------------------- contracts
def test_attach_contracts_keeps_players_without_a_contract():
    frame = pd.DataFrame({"player_id": [1, 2]})
    contracts = pd.DataFrame({"player_id": [1], "last_year": [2030]})
    result = transform.attach_contracts(frame, contracts)
    assert result.loc[0, "last_year"] == 2030
    assert np.isnan(result.loc[1, "last_year"])


# ---------------------------------------------------------------- team summary
def test_team_summary_record_change_war_and_best_player():
    standings = pd.DataFrame({
        "team_id": [1, 2, 1, 2], "year": [2027, 2027, 2028, 2028], "w": [80, 90, 95, 70],
        "l": [82, 72, 67, 92], "pct": [0.49, 0.56, 0.59, 0.43], "division_rank": [2, 1, 1, 2],
    })
    summary = transform.build_team_summary(standings, seasons_fixture(), TEAMS, 2028).set_index("abbr")
    assert summary.loc["LA", "win_change"] == 15
    assert summary.loc["SJ", "win_change"] == -20
    assert summary.loc["LA", "hitter_war"] == pytest.approx(3.5)      # Hal 3.0 + bench 0.5
    assert summary.loc["LA", "pitcher_war"] == pytest.approx(2.0)
    assert summary.loc["LA", "team_war"] == pytest.approx(5.5)
    assert summary.loc["SJ", "best_player"] == "Ivy Infield"


def test_team_summary_without_last_season_has_missing_win_change():
    standings = pd.DataFrame({"team_id": [1], "year": [2028], "w": [95], "l": [67], "pct": [0.59],
                              "division_rank": [1]})
    summary = transform.build_team_summary(standings, seasons_fixture(), TEAMS, 2028).set_index("abbr")
    assert np.isnan(summary.loc["LA", "win_change"])


# ------------------------------------------------------- the real sample league
@pytest.fixture(scope="module")
def sample():
    root = Path(__file__).resolve().parent.parent / "data" / "sample"
    config = load_config()
    snapshots = gather_snapshots(root, root / "unused_archive")
    latest = snapshots[max(snapshots)]
    teams = clean.clean_teams(load_table(latest, "teams.csv"))
    players = clean.clean_players(load_table(latest, "players.csv"))
    batting = clean.clean_batting(load_table(latest, "players_career_batting_stats.csv"))
    pitching = clean.clean_pitching(load_table(latest, "players_career_pitching_stats.csv"),
                                    config["pitching_gap"]["starter_share"])
    fielding = clean.clean_fielding(load_table(latest, "players_career_fielding_stats.csv"))
    hitter_ratings = {s: clean.clean_hitter_ratings(load_table(f, "players_batting.csv"),
                                                    config["rating_decline"]["hitter_ratings"])
                      for s, f in snapshots.items()}
    pitcher_ratings = {s: clean.clean_pitcher_ratings(load_table(f, "players_pitching.csv"),
                                                      config["rating_decline"]["pitcher_ratings"])
                       for s, f in snapshots.items()}
    seasons = transform.build_player_seasons(batting, pitching, players, teams, config, fielding)
    standings = clean.clean_standings(load_table(latest, "team_history_record.csv"))
    return {"teams": teams, "pitching": pitching, "seasons": seasons, "standings": standings, "batting": batting,
            "fielding": fielding, "ratings": transform.ratings_long(hitter_ratings, pitcher_ratings)}


def test_sample_regulars_in_both_years(sample):
    yoy = transform.year_over_year(sample["seasons"], 2028)
    assert (yoy["kind"] == "hitter").sum() == 249 and len(yoy) == 464


def test_sample_contact_changes_cover_the_whole_player_pool(sample):
    changes = transform.rating_changes(sample["ratings"], 2028)
    contact = changes[(changes["rating"] == "contact") & (changes["kind"] == "hitter")]
    assert set(contact["previous_season"]) == {2027}
    assert contact["change"].value_counts().to_dict() == {0.0: 7647, 1.0: 1035, -1.0: 128, 2.0: 22, -2.0: 2, 3.0: 2}


def test_sample_team_summary_matches_the_standings(sample):
    summary = transform.build_team_summary(sample["standings"], sample["seasons"], sample["teams"], 2028)
    assert len(summary) == 30
    best = summary.sort_values("w", ascending=False).iloc[0]
    assert (best["abbr"], best["w"], best["win_change"], best["best_player"]) == ("FW", 99, 24, "Jordan Gavilan")


def test_sample_position_war_covers_every_team_and_position(sample):
    result = transform.team_position_war(sample["seasons"], sample["teams"], 2028)
    assert len(result) == 30 * len(transform.HITTER_SLOTS)          # every team has a DH in this league
    assert result["war"].notna().all()


def test_sample_pitching_gap_is_balanced_around_zero(sample):
    result = transform.pitching_by_role(sample["pitching"], sample["teams"], 2028)
    weighted = (result["gap"] * result["outs"]).groupby(result["role"]).sum() / result.groupby("role")["outs"].sum()
    assert weighted.abs().max() < 1e-9      # weighted by innings, team gaps cancel out against the league


# ------------------------------------------------------- depth chart and roster
@pytest.fixture(scope="module")
def sample_depth_inputs():
    folder = Path(__file__).resolve().parent.parent / "data" / "sample" / "season_2028"
    config = load_config()
    batting = clean.clean_batting(load_table(folder, "players_career_batting_stats.csv"))
    fielding = clean.clean_fielding(load_table(folder, "players_career_fielding_stats.csv"))
    seasons = transform.build_player_seasons(
        batting, clean.clean_pitching(load_table(folder, "players_career_pitching_stats.csv"),
                                      config["pitching_gap"]["starter_share"]),
        clean.clean_players(load_table(folder, "players.csv")), clean.clean_teams(load_table(folder, "teams.csv")),
        config, fielding)
    return seasons, fielding, batting


def test_slot_is_the_position_for_hitters_and_the_role_for_pitchers():
    seasons = seasons_fixture().set_index(["player_id", "year"])["slot"]
    assert seasons[(10, 2028)] == "SS" and seasons[(20, 2028)] == "SP" and seasons[(21, 2028)] == "RP"


def test_hitter_slots_come_from_games_fielded_and_dh_from_games_batted():
    batting = pd.DataFrame({"player_id": [1, 2, 3], "year": 2028, "g": [150, 140, 100]})
    fielding = pd.DataFrame({"player_id": [1, 1, 2], "year": 2028, "position": [6, 4, 3], "pos_label": ["SS", "2B", "1B"],
                             "g": [100, 30, 60]})
    slots = transform.hitter_slots(batting, fielding).set_index("player_id")
    assert slots.loc[1, "slot"] == "SS" and slots.loc[1, "slot_games"] == 100
    assert slots.loc[2, "slot"] == "DH" and slots.loc[2, "dh_games"] == 80      # batted 140, fielded 60
    assert slots.loc[3, "slot"] == "DH" and slots.loc[3, "dh_games"] == 100     # never fielded at all


def test_depth_chart_fills_every_spot_for_every_team(sample_depth_inputs):
    seasons, fielding, batting = sample_depth_inputs
    depth = transform.depth_chart(seasons, 2028, fielding, batting, rotation_size=5, bullpen_size=8)
    counts = depth.groupby(["abbr", "slot"]).size().unstack()
    assert (counts[transform.HITTER_SLOTS] == 1).all().all()
    assert (counts["SP"] <= 5).all() and (counts["SP"] >= 3).all() and (counts["RP"] == 8).all()
    lineup = depth[depth["slot"].isin(transform.HITTER_SLOTS)]
    assert not lineup.duplicated(["abbr", "player_id"]).any()       # one player never fills two spots


def test_depth_chart_picks_the_most_games_at_each_position(sample_depth_inputs):
    seasons, fielding, batting = sample_depth_inputs
    depth = transform.depth_chart(seasons, 2028, fielding, batting)
    bro = depth[(depth["abbr"] == "BRO") & depth["slot"].isin(transform.HITTER_SLOTS)].set_index("slot")
    assert bro.loc["C", "name"] == "Miguel Reyes" and bro.loc["C", "slot_g"] == 67
    assert bro.loc["DH", "name"] == "Joe Brady" and bro.loc["DH", "slot_g"] == 83


def test_depth_chart_uses_the_best_games_total_when_two_players_want_one_spot():
    teams = pd.DataFrame({"team_id": [1], "team": ["A"], "abbr": ["A"]})
    players = pd.DataFrame({"player_id": [1, 2], "name": ["Ann", "Bo"], "age": [25, 30], "pos_label": ["SS", "SS"]})
    batting = pd.DataFrame({"player_id": [1, 2], "year": 2028, "team_id": 1, "g": [120, 130], "pa": [500, 550],
                            "war": [2.0, 3.0], "ops": [0.8, 0.8]})
    fielding = pd.DataFrame({"player_id": [1, 2, 2], "year": 2028, "team_id": 1, "position": [6, 6, 4],
                             "pos_label": ["SS", "SS", "2B"], "g": [120, 100, 30], "gs": [110, 90, 25],
                             "ip": [900.0, 800.0, 200.0]})
    seasons = transform.build_player_seasons(batting, pitchers([]).iloc[0:0], players, teams, CONFIG, fielding)
    depth = transform.depth_chart(seasons, 2028, fielding, batting).set_index("slot")
    assert depth.loc["SS", "name"] == "Ann"          # 120 games beats 100
    assert depth.loc["2B", "name"] == "Bo"           # Bo moves to where he still has games


def test_rotation_is_ranked_by_war(sample_depth_inputs):
    seasons, fielding, batting = sample_depth_inputs
    depth = transform.depth_chart(seasons, 2028, fielding, batting)
    oak = depth[(depth["abbr"] == "OAK") & (depth["slot"] == "SP")].sort_values("rank")
    assert list(oak["war"]) == sorted(oak["war"], reverse=True)
    assert oak.iloc[0]["name"] == "Fernando Galvan"


def test_roster_change_marks_a_small_sample_last_season():
    roster = transform.roster_change(seasons_fixture(), 2028).set_index("player_id")
    assert roster.loc[11, "small_sample"] and roster.loc[11, "pa_prev"] == 150     # Ivy: 150 PA in 2027
    assert not roster.loc[10, "small_sample"]
    assert not roster.loc[21, "small_sample"]            # no season before at all, so nothing to mark
    assert roster.loc[11, "war_change"] == pytest.approx(3.0)                      # still has a change to show


def test_roster_change_keeps_everyone_and_groups_them():
    roster = transform.roster_change(seasons_fixture(), 2028)
    assert set(roster["player_id"]) == {10, 11, 12, 20, 21}
    assert list(roster.drop_duplicates("group")["group"])[:1] == ["Position players"]
    rae = roster[roster["player_id"] == 21].iloc[0]
    assert rae["group"] == "Relievers" and pd.isna(rae["war_prev"])
    hal = roster[roster["player_id"] == 10].iloc[0]
    assert hal["war_change"] == pytest.approx(-2.0)


def test_ratings_wide_puts_a_players_ratings_on_one_row():
    changes = pd.DataFrame({"player_id": [10, 10, 20], "kind": ["hitter", "hitter", "pitcher"],
                            "rating": ["contact", "power", "stuff"], "previous_season": 2027,
                            "previous": [5, 6, 7], "current": [6, 5, 7], "change": [1, -1, 0],
                            "name": ["Hal Hitter", "Hal Hitter", "Pat Pitcher"], "abbr": ["LA", "LA", "LA"]})
    wide = transform.ratings_wide(changes, seasons_fixture(), 2028).set_index("player_id")
    assert len(wide) == 2
    assert (wide.loc[10, "contact"], wide.loc[10, "contact_change"], wide.loc[10, "net"]) == (6, 1, 0)
    assert wide.loc[10, "group"] == "Position players" and wide.loc[20, "group"] == "Starting pitchers"


def test_ratings_wide_handles_no_changes():
    empty = pd.DataFrame(columns=transform.RATING_CHANGE_COLUMNS + ["name", "abbr"])
    assert transform.ratings_wide(empty, seasons_fixture(), 2028).empty
