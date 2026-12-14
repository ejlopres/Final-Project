"""Tests for code/rules.py: each rule fires when it should, stays quiet when it should, and
the tuned defaults give the expected flags on the sample league."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import clean
import rules
import transform
from acquire import gather_snapshots, load_table
from config import DEFAULTS, deep_merge, load_config

SEASON = 2028
TEAMS = pd.DataFrame({"team_id": [1, 2], "team": ["Los Angeles Condors", "San Jose Glory"], "abbr": ["LA", "SJ"]})


def make_config(**overrides):
    """The default settings with some values replaced, for example make_config(aging_core={"age": 30})."""
    return deep_merge(DEFAULTS, overrides)


def performers(rows):
    """Qualified-player rows as transform.season_performers would produce them."""
    frame = pd.DataFrame(rows, columns=["player_id", "name", "team_id", "kind", "age", "war", "team_rank"])
    frame["team"] = frame["team_id"].map(TEAMS.set_index("team_id")["team"])
    frame["abbr"] = frame["team_id"].map(TEAMS.set_index("team_id")["abbr"])
    return frame


# ------------------------------------------------------------------- rule 1
def test_aging_core_flags_old_top_performers_including_the_exact_age():
    frame = performers([(1, "Old Ace", 1, "pitcher", 33, 5.0, 1), (2, "Prime Bat", 1, "hitter", 32, 4.0, 2)])
    flags = rules.aging_core(frame, make_config(), SEASON)
    assert list(flags["name"]) == ["Old Ace"]
    assert flags.loc[0, "rule"] == rules.AGING_CORE
    assert "Age 33" in flags.loc[0, "detail"]


def test_aging_core_ignores_old_players_outside_the_teams_top_group():
    frame = performers([(1, "Old Bench", 1, "hitter", 40, 1.0, 6)])
    assert rules.aging_core(frame, make_config(), SEASON).empty


def test_aging_core_respects_the_age_setting():
    frame = performers([(1, "Vet", 1, "hitter", 31, 3.0, 1)])
    assert rules.aging_core(frame, make_config(aging_core={"age": 30}), SEASON)["name"].tolist() == ["Vet"]


# ------------------------------------------------------------------- rule 2
def yoy_row(kind="hitter", war_prev=5.0, war=5.0, ops_prev=0.800, ops=0.800, era_prev=np.nan, era=np.nan, name="P"):
    return {"player_id": 1, "name": name, "team_id": 1, "team": "Los Angeles Condors", "abbr": "LA", "kind": kind,
            "pos_label": "SS", "war_prev": war_prev, "war": war, "war_change": war - war_prev, "ops_prev": ops_prev,
            "ops": ops, "ops_change": ops - ops_prev, "era_prev": era_prev, "era": era, "era_change": era - era_prev}


def test_production_drop_flags_a_big_war_drop_at_exactly_the_threshold():
    flags = rules.production_drop(pd.DataFrame([yoy_row(war_prev=5.0, war=3.0)]), make_config(), SEASON)
    assert len(flags) == 1


def test_production_drop_flags_an_ops_collapse_even_if_war_held_up():
    flags = rules.production_drop(pd.DataFrame([yoy_row(ops_prev=0.900, ops=0.770)]), make_config(), SEASON)
    assert len(flags) == 1
    assert "OPS 0.900 -> 0.770" in flags.loc[0, "detail"]


def test_production_drop_flags_a_pitcher_whose_era_jumped():
    row = yoy_row(kind="pitcher", ops_prev=np.nan, ops=np.nan, era_prev=3.00, era=4.60)
    flags = rules.production_drop(pd.DataFrame([row]), make_config(), SEASON)
    assert len(flags) == 1
    assert "ERA 3.00 -> 4.60" in flags.loc[0, "detail"]


def test_production_drop_ignores_small_changes_and_improvements():
    rows = [yoy_row(war_prev=5.0, war=4.0, ops_prev=0.800, ops=0.750),
            yoy_row(war_prev=1.0, war=6.0, ops_prev=0.700, ops=0.950),
            yoy_row(kind="pitcher", ops_prev=np.nan, ops=np.nan, era_prev=4.0, era=3.0)]
    assert rules.production_drop(pd.DataFrame(rows), make_config(), SEASON).empty


def test_pitcher_is_not_judged_on_ops_and_hitter_not_on_era():
    pitcher = yoy_row(kind="pitcher", ops_prev=0.9, ops=0.1, era_prev=3.0, era=3.0)
    hitter = yoy_row(kind="hitter", era_prev=3.0, era=9.0)
    assert rules.production_drop(pd.DataFrame([pitcher, hitter]), make_config(), SEASON).empty


# ------------------------------------------------------------------- rule 3
def changes(rows):
    return pd.DataFrame(rows, columns=["player_id", "kind", "rating", "previous_season", "previous", "current",
                                       "change"])


def test_rating_decline_flags_a_core_rating_drop_of_a_key_player():
    perf = performers([(1, "Slugger", 1, "hitter", 27, 4.0, 1)])
    flags = rules.rating_decline(changes([(1, "hitter", "power", 2027, 6, 5, -1)]), perf, make_config(), SEASON)
    assert flags["name"].tolist() == ["Slugger"]
    assert flags.loc[0, "detail"] == "power 6 -> 5 (since 2027)"


def test_rating_decline_combines_several_ratings_into_one_flag():
    perf = performers([(1, "Slugger", 1, "hitter", 27, 4.0, 1)])
    drops = changes([(1, "hitter", "power", 2027, 6, 5, -1), (1, "hitter", "contact", 2027, 5, 3, -2)])
    flags = rules.rating_decline(drops, perf, make_config(), SEASON)
    assert len(flags) == 1
    assert flags.loc[0, "detail"] == "contact 5 -> 3, power 6 -> 5 (since 2027)"


def test_rating_decline_ignores_improvements_non_core_ratings_and_lesser_players():
    perf = performers([(1, "Slugger", 1, "hitter", 27, 4.0, 1), (2, "Bench", 1, "hitter", 27, 0.5, 11)])
    rows = changes([(1, "hitter", "power", 2027, 5, 6, 1),         # improved
                    (1, "hitter", "babip", 2027, 6, 2, -4),        # not in the core list
                    (2, "hitter", "power", 2027, 6, 5, -1)])       # not a top-10 player on his team
    assert rules.rating_decline(rows, perf, make_config(), SEASON).empty


def test_rating_decline_uses_the_pitcher_list_for_pitchers():
    perf = performers([(1, "Ace", 1, "pitcher", 27, 4.0, 1)])
    rows = changes([(1, "pitcher", "stuff", 2027, 7, 6, -1), (1, "pitcher", "contact", 2027, 7, 1, -6)])
    flags = rules.rating_decline(rows, perf, make_config(), SEASON)
    assert flags.loc[0, "detail"] == "stuff 7 -> 6 (since 2027)"


def test_rating_decline_threshold_can_be_raised_for_a_20_80_scale():
    perf = performers([(1, "Slugger", 1, "hitter", 27, 4.0, 1)])
    rows = changes([(1, "hitter", "power", 2027, 60, 55, -5), (1, "hitter", "contact", 2027, 60, 58, -2)])
    flags = rules.rating_decline(rows, perf, make_config(rating_decline={"drop": 5}), SEASON)
    assert flags.loc[0, "detail"] == "power 60 -> 55 (since 2027)"


def test_rating_decline_with_no_snapshot_history_gives_no_flags():
    empty = pd.DataFrame(columns=transform.RATING_CHANGE_COLUMNS)
    assert rules.rating_decline(empty, performers([(1, "A", 1, "hitter", 27, 4.0, 1)]), make_config(), SEASON).empty


# ------------------------------------------------------------------- rule 4
def position_war(values):
    """values: {team_id: war} for the shortstop position."""
    return pd.DataFrame({"team_id": list(values), "pos_label": "SS", "war": list(values.values())})


def test_weak_position_flags_the_bottom_of_the_league_with_a_team_level_flag():
    wars = position_war({1: 0.2, 2: 3.0, 3: 4.0, 4: 6.0})
    teams = pd.DataFrame({"team_id": [1, 2, 3, 4], "team": list("ABCD"), "abbr": list("abcd")})
    flags = rules.weak_position(wars, teams, make_config(), SEASON)
    assert flags["abbr"].tolist() == ["a"]
    assert pd.isna(flags.loc[0, "player_id"]) and flags.loc[0, "name"] == ""
    assert flags.loc[0, "detail"].startswith("SS: 0.2 WAR")


def test_weak_position_does_not_flag_a_decent_position_just_because_it_ranks_low():
    wars = position_war({1: 2.5, 2: 3.0, 3: 4.0, 4: 6.0})       # lowest is 2.5, above the 1.5 WAR limit
    teams = pd.DataFrame({"team_id": [1, 2, 3, 4], "team": list("ABCD"), "abbr": list("abcd")})
    assert rules.weak_position(wars, teams, make_config(), SEASON).empty


# ------------------------------------------------------------------- rule 5
def roles(gaps):
    rows = [{"team_id": 1, "role": role, "outs": 1000, "era": 4.0 + gap, "league_era": 4.0, "gap": gap}
            for role, gap in gaps.items()]
    return pd.DataFrame(rows)


def test_pitching_gap_flags_at_the_margin_and_names_the_unit():
    flags = rules.pitching_gap(roles({"starter": 0.50, "reliever": 0.49}), TEAMS, make_config(), SEASON)
    assert len(flags) == 1
    assert flags.loc[0, "detail"] == "Rotation ERA 4.50 vs league 4.00 (+0.50)"


def test_pitching_gap_does_not_flag_better_than_average_staffs():
    assert rules.pitching_gap(roles({"starter": -1.0, "reliever": 0.0}), TEAMS, make_config(), SEASON).empty


# ------------------------------------------------------------------- rule 6
def contracts(rows):
    return pd.DataFrame(rows, columns=["player_id", "last_year"])


def test_expiring_star_flags_a_top_player_whose_deal_ends_this_season():
    perf = performers([(1, "Star", 1, "hitter", 27, 6.0, 1)])
    flags = rules.expiring_star(perf, contracts([(1, SEASON)]), make_config(), SEASON)
    assert flags["name"].tolist() == ["Star"]
    assert flags.loc[0, "detail"] == "6.0 WAR (No. 1 on the team), contract ends after 2028"


def test_expiring_star_needs_the_service_time_to_actually_leave():
    perf = performers([(1, "Vet", 1, "hitter", 30, 6.0, 1), (2, "Young", 1, "hitter", 24, 5.0, 2)])
    service = pd.DataFrame({"player_id": [1, 2], "mlb_service_years": [8, 2]})
    deals = contracts([(1, SEASON), (2, SEASON)])
    flags = rules.expiring_star(perf, deals, make_config(), SEASON, service=service, fa_years=6)
    assert flags["name"].tolist() == ["Vet"]          # the 2-year player's team still controls him
    assert "8 years of service" in flags.loc[0, "detail"]


def test_expiring_star_ignores_longer_contracts_unless_the_window_is_widened():
    perf = performers([(1, "Star", 1, "hitter", 27, 6.0, 1)])
    assert rules.expiring_star(perf, contracts([(1, SEASON + 1)]), make_config(), SEASON).empty
    wider = make_config(expiring_star={"years": 2})
    assert len(rules.expiring_star(perf, contracts([(1, SEASON + 1)]), wider, SEASON)) == 1


def test_expiring_star_needs_enough_war_and_a_high_team_rank_and_a_contract():
    perf = performers([(1, "Good", 1, "hitter", 27, 3.9, 1),         # below 4.0 WAR
                       (2, "Sixth", 1, "hitter", 27, 4.5, 6),        # not top 5 on the team
                       (3, "Unsigned", 1, "hitter", 27, 5.0, 2)])    # no contract on file
    assert rules.expiring_star(perf, contracts([(1, SEASON), (2, SEASON)]), make_config(), SEASON).empty


# ------------------------------------------------------------------ run_all
def test_run_all_returns_one_sorted_table_with_nullable_player_ids():
    perf = performers([(1, "Old Ace", 1, "pitcher", 36, 5.0, 1)])
    tables = {
        "performers": perf, "yoy": pd.DataFrame([yoy_row(war_prev=6.0, war=1.0)]),
        "rating_changes": pd.DataFrame(columns=transform.RATING_CHANGE_COLUMNS),
        "position_war": position_war({1: 0.0, 2: 3.0, 3: 4.0, 4: 6.0}), "pitching_roles": roles({"starter": 1.0}),
        "contracts": contracts([(1, SEASON)]), "teams": TEAMS,
    }
    flags = rules.run_all(tables, make_config(), SEASON)
    assert list(flags.columns) == rules.FLAG_COLUMNS
    assert flags["rule"].tolist() == [rules.AGING_CORE, rules.PRODUCTION_DROP, rules.WEAK_POSITION,
                                      rules.PITCHING_GAP, rules.EXPIRING_STAR]
    assert str(flags["player_id"].dtype) == "Int64"
    assert flags["player_id"].isna().sum() == 2


def test_run_all_with_nothing_to_flag_returns_an_empty_table_with_columns():
    tables = {
        "performers": performers([(1, "Fine", 1, "hitter", 25, 3.0, 1)]), "yoy": pd.DataFrame([yoy_row()]),
        "rating_changes": pd.DataFrame(columns=transform.RATING_CHANGE_COLUMNS),
        "position_war": position_war({1: 3.0, 2: 3.0}), "pitching_roles": roles({"starter": 0.0}),
        "contracts": contracts([]), "teams": TEAMS,
    }
    flags = rules.run_all(tables, make_config(), SEASON)
    assert flags.empty and list(flags.columns) == rules.FLAG_COLUMNS


# ------------------------------------------------------- the real sample league
@pytest.fixture(scope="module")
def sample_flags():
    root = Path(__file__).resolve().parent.parent / "data" / "sample"
    config = load_config()
    snapshots = gather_snapshots(root, root / "unused_archive")
    season = max(snapshots)
    latest = snapshots[season]
    teams = clean.clean_teams(load_table(latest, "teams.csv"))
    players = clean.clean_players(load_table(latest, "players.csv"))
    batting = clean.clean_batting(load_table(latest, "players_career_batting_stats.csv"))
    pitching = clean.clean_pitching(load_table(latest, "players_career_pitching_stats.csv"),
                                    config["pitching_gap"]["starter_share"])
    fielding = clean.clean_fielding(load_table(latest, "players_career_fielding_stats.csv"))
    seasons = transform.build_player_seasons(batting, pitching, players, teams, config, fielding)
    hitter_ratings = {s: clean.clean_hitter_ratings(load_table(f, "players_batting.csv"),
                                                    config["rating_decline"]["hitter_ratings"])
                      for s, f in snapshots.items()}
    pitcher_ratings = {s: clean.clean_pitcher_ratings(load_table(f, "players_pitching.csv"),
                                                      config["rating_decline"]["pitcher_ratings"])
                       for s, f in snapshots.items()}
    tables = {
        "performers": transform.season_performers(seasons, season),
        "yoy": transform.year_over_year(seasons, season),
        "rating_changes": transform.rating_changes(transform.ratings_long(hitter_ratings, pitcher_ratings), season),
        "position_war": transform.team_position_war(seasons, teams, season),
        "pitching_roles": transform.pitching_by_role(pitching, teams, season),
        "contracts": clean.clean_contracts(load_table(latest, "players_contract.csv")),
        "teams": teams, "service": clean.clean_service(load_table(latest, "players_roster_status.csv")),
        "fa_years": clean.clean_league_rules(load_table(latest, "leagues.csv"), int(teams["league_id"].iloc[0]))["fa_years"],
    }
    return rules.run_all(tables, config, season)


def test_default_settings_give_a_short_report_on_the_sample_league(sample_flags):
    # These counts document the tuned defaults in config/rules.yaml. If you change a default,
    # update the numbers here on purpose.
    counts = sample_flags["rule"].value_counts().to_dict()
    assert counts == {rules.RATING_DECLINE: 123, rules.PRODUCTION_DROP: 98, rules.WEAK_POSITION: 72,
                      rules.AGING_CORE: 12, rules.PITCHING_GAP: 7, rules.EXPIRING_STAR: 5}
    per_team = sample_flags.groupby("abbr").size()
    assert per_team.max() <= 18 and len(per_team) == 30


def test_sample_expiring_stars_all_have_enough_service_to_leave(sample_flags):
    stars = sample_flags[sample_flags["rule"] == rules.EXPIRING_STAR]
    assert len(stars) == 5
    assert stars["detail"].str.contains("years of service so he can become a free agent").all()
