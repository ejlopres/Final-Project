"""Build the end-of-season report tables for one season.

This is where cleaning, transforming and the rules are wired together. A report for a
season reads that season's own snapshot for stats, players, contracts and standings (so
ages and contracts are as they were that year) and every snapshot up to that season for
the rating history.
"""
import logging

import clean
import rules
import transform
from acquire import load_table

logger = logging.getLogger(__name__)


def _rating_history(snapshots, season, config):
    """Load hitter and pitcher ratings from every archived snapshot up to `season`, as one long table."""
    wanted = config["rating_decline"]
    hitters, pitchers = {}, {}
    for snapshot_season, folder in snapshots.items():
        if snapshot_season > season:
            continue
        hitters[snapshot_season] = clean.clean_hitter_ratings(load_table(folder, "players_batting.csv"),
                                                              wanted["hitter_ratings"])
        pitchers[snapshot_season] = clean.clean_pitcher_ratings(load_table(folder, "players_pitching.csv"),
                                                                wanted["pitcher_ratings"])
    return transform.ratings_long(hitters, pitchers)


def build_report(snapshots, season, config):
    """Return every output table for `season` as a dict of DataFrames.

    `snapshots` is {season: folder} from acquire.gather_snapshots. The season must be one of them.
    """
    if season not in snapshots:
        raise ValueError(f"No snapshot for season {season}. Available seasons: {sorted(snapshots)}")
    folder = snapshots[season]
    logger.info("Building the %s report from %s", season, folder)

    teams = clean.clean_teams(load_table(folder, "teams.csv"))
    players = clean.clean_players(load_table(folder, "players.csv"))
    batting = clean.clean_batting(load_table(folder, "players_career_batting_stats.csv"))
    pitching = clean.clean_pitching(load_table(folder, "players_career_pitching_stats.csv"),
                                    config["pitching_gap"]["starter_share"])
    contracts = clean.clean_contracts(load_table(folder, "players_contract.csv"))
    standings = clean.clean_standings(load_table(folder, "team_history_record.csv"))

    seasons = transform.build_player_seasons(batting, pitching, players, teams, config)
    performers = transform.season_performers(seasons, season)
    year_over_year = transform.year_over_year(seasons, season)
    changes = transform.rating_changes(_rating_history(snapshots, season, config), season)
    position_war = transform.team_position_war(seasons, teams, season)
    pitching_roles = transform.pitching_by_role(pitching, teams, season)

    flags = rules.run_all({
        "performers": performers, "yoy": year_over_year, "rating_changes": changes, "position_war": position_war,
        "pitching_roles": pitching_roles, "contracts": contracts, "teams": teams,
    }, config, season)

    team_summary = transform.build_team_summary(standings, seasons, teams, season)
    flag_counts = flags.groupby("team_id").size().rename("flag_count")
    team_summary = team_summary.merge(flag_counts, on="team_id", how="left")
    team_summary["flag_count"] = team_summary["flag_count"].fillna(0).astype(int)

    # Give the smaller tables readable team and player names so they can be used on their own.
    names = seasons[seasons["year"] == season][["player_id", "kind", "name", "abbr"]]
    changes = changes.merge(names, on=["player_id", "kind"])
    position_war = position_war.merge(teams[["team_id", "abbr"]], on="team_id")
    pitching_roles = pitching_roles.merge(teams[["team_id", "abbr"]], on="team_id")

    return {
        "team_summary": team_summary,
        "top_performers": transform.top_performers(seasons, season, config["top_n"]),
        "year_over_year": year_over_year,
        "rating_changes": changes,
        "position_war": position_war,
        "pitching_roles": pitching_roles,
        "flags": flags,
        "player_seasons": seasons,
    }
