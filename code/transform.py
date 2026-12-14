"""Combine the cleaned tables into the analysis tables the rules and dashboard use.

Techniques used here: concat (hitters + pitchers stacked into one table), merge (adding
names and teams), groupby (team totals), pivot and melt (position WAR and rating changes),
and year-over-year comparison within a single export.
"""
import pandas as pd

from clean import safe_divide

# Positions that a team has to fill in the field. Pitchers are judged separately (rule 5),
# and this league has no designated-hitter code, so DH is left out.
FIELD_POSITIONS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF"]

SEASON_COLUMNS = ["player_id", "name", "year", "team_id", "team", "abbr", "kind", "pos_label", "role", "age",
                  "pa", "ip", "war", "ops", "era", "qualified"]


def build_player_seasons(batting, pitching, players, teams, config):
    """Stack every hitter season and pitcher season into one table, one row per player per season.

    Rows get the player's name, age and position, and the team's name. `qualified` marks
    seasons with enough playing time (config min_pa / min_ip) to be compared fairly.
    Age is the player's age at the time of the export, so it is only meaningful for the
    latest season.
    """
    hitters = batting[["player_id", "year", "team_id", "pa", "war", "ops"]].copy()
    hitters["kind"] = "hitter"
    hitters["role"] = "hitter"
    hitters["qualified"] = hitters["pa"] >= config["min_pa"]

    pitchers = pitching[["player_id", "year", "team_id", "ip", "war", "era", "role"]].copy()
    pitchers["kind"] = "pitcher"
    pitchers["qualified"] = pitchers["ip"] >= config["min_ip"]

    seasons = pd.concat([hitters, pitchers], ignore_index=True)
    seasons = seasons.merge(players[["player_id", "name", "age", "pos_label"]], on="player_id", how="left")
    seasons = seasons.merge(teams[["team_id", "team", "abbr"]], on="team_id", how="inner")
    missing_name = seasons["name"].isna()
    seasons.loc[missing_name, "name"] = "Player " + seasons.loc[missing_name, "player_id"].astype(str)
    seasons["pos_label"] = seasons["pos_label"].fillna("?")
    return seasons[SEASON_COLUMNS].sort_values(["year", "team_id", "war"], ascending=[True, True, False],
                                               ignore_index=True)


def rank_within_team(frame):
    """Add team_rank: 1 for the team's highest-WAR player in `frame`, 2 for the next, and so on."""
    frame = frame.copy()
    frame["team_rank"] = frame.groupby("team_id")["war"].rank(ascending=False, method="first").astype(int)
    return frame


def season_performers(seasons, season):
    """Qualified players of one season, ranked by WAR within their own team."""
    chosen = seasons[(seasons["year"] == season) & seasons["qualified"]]
    return rank_within_team(chosen).sort_values(["team_id", "team_rank"], ignore_index=True)


def top_performers(seasons, season, n):
    """The league's `n` best qualified players of a season by WAR."""
    chosen = seasons[(seasons["year"] == season) & seasons["qualified"]]
    return chosen.sort_values("war", ascending=False).head(n).reset_index(drop=True)


def year_over_year(seasons, season):
    """Compare each qualified player's season with the season before.

    Only players who qualified in BOTH seasons are included, so a part-time year cannot
    look like a collapse. Hitters get an OPS change and pitchers get an ERA change.
    Everything comes from one export, because the career tables hold every season.
    """
    now = seasons[(seasons["year"] == season) & seasons["qualified"]]
    before = seasons[(seasons["year"] == season - 1) & seasons["qualified"]]
    before = before[["player_id", "kind", "war", "ops", "era"]]
    merged = now.merge(before, on=["player_id", "kind"], suffixes=("", "_prev"))
    merged["war_change"] = merged["war"] - merged["war_prev"]
    merged["ops_change"] = merged["ops"] - merged["ops_prev"]
    merged["era_change"] = merged["era"] - merged["era_prev"]
    columns = ["player_id", "name", "team_id", "team", "abbr", "kind", "pos_label", "war_prev", "war", "war_change",
               "ops_prev", "ops", "ops_change", "era_prev", "era", "era_change"]
    return merged[columns].reset_index(drop=True)


def team_position_war(seasons, teams, season):
    """Total WAR each team got from its hitters at each fielding position.

    Every team gets a row for every position; a position nobody played counts as 0 WAR.
    """
    hitters = seasons[(seasons["year"] == season) & (seasons["kind"] == "hitter")
                      & seasons["pos_label"].isin(FIELD_POSITIONS)]
    wide = hitters.pivot_table(index="team_id", columns="pos_label", values="war", aggfunc="sum", fill_value=0.0)
    wide = wide.reindex(index=teams["team_id"], columns=FIELD_POSITIONS, fill_value=0.0)
    long = wide.reset_index().melt(id_vars="team_id", var_name="pos_label", value_name="war")
    return long.sort_values(["team_id", "pos_label"], ignore_index=True)


def pitching_by_role(pitching, teams, season):
    """Each team's ERA as a group of starters and as a group of relievers, next to the league's.

    ERA is computed from summed earned runs and outs, so it is weighted by innings.
    """
    year = pitching[pitching["year"] == season].merge(teams[["team_id"]], on="team_id")
    by_team = year.groupby(["team_id", "role"], as_index=False)[["er", "outs"]].sum()
    by_team["era"] = safe_divide(by_team["er"] * 27, by_team["outs"])
    league = year.groupby("role", as_index=False)[["er", "outs"]].sum()
    league["league_era"] = safe_divide(league["er"] * 27, league["outs"])
    result = by_team.merge(league[["role", "league_era"]], on="role")
    result["gap"] = result["era"] - result["league_era"]
    return result[["team_id", "role", "outs", "era", "league_era", "gap"]].sort_values(["team_id", "role"],
                                                                                     ignore_index=True)


def ratings_long(hitters_by_season, pitchers_by_season):
    """Melt each season's wide ratings tables into one long table.

    Both arguments are {season: DataFrame}. The result has one row per player, rating and
    season: player_id, rating, value, kind, season.
    """
    parts = []
    for kind, by_season in (("hitter", hitters_by_season), ("pitcher", pitchers_by_season)):
        for season, frame in by_season.items():
            part = frame.melt(id_vars="player_id", var_name="rating", value_name="value")
            part["kind"] = kind
            part["season"] = season
            parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["player_id", "rating", "value", "kind", "season"])
    return pd.concat(parts, ignore_index=True)


RATING_CHANGE_COLUMNS = ["player_id", "kind", "rating", "previous_season", "previous", "current", "change"]


def rating_changes(long_ratings, season):
    """How each rating moved between the previous archived snapshot and `season`'s snapshot.

    The previous snapshot is the latest earlier season in the archive (not necessarily
    season - 1). Players missing from either snapshot are left out. Returns an empty table
    if there is no earlier snapshot.
    """
    earlier = sorted(s for s in long_ratings["season"].unique() if s < season)
    if not earlier or season not in set(long_ratings["season"]):
        return pd.DataFrame(columns=RATING_CHANGE_COLUMNS)
    previous = earlier[-1]
    pair = long_ratings[long_ratings["season"].isin([previous, season])]
    wide = pair.pivot_table(index=["player_id", "kind", "rating"], columns="season", values="value")
    wide = wide.dropna(subset=[previous, season]).reset_index()
    wide.columns.name = None
    wide = wide.rename(columns={previous: "previous", season: "current"})
    wide["previous_season"] = previous
    wide["change"] = wide["current"] - wide["previous"]
    return wide[RATING_CHANGE_COLUMNS]


def attach_contracts(frame, contracts):
    """Add each player's final contract year (last_year); players without a contract get NaN."""
    return frame.merge(contracts[["player_id", "last_year"]], on="player_id", how="left")


def build_team_summary(standings, seasons, teams, season):
    """One row per major league team: record, change in wins, WAR by group and best player."""
    record = standings[standings["year"] == season][["team_id", "w", "l", "pct", "division_rank"]]
    before = standings[standings["year"] == season - 1][["team_id", "w"]].rename(columns={"w": "prev_w"})

    year = seasons[seasons["year"] == season]
    war = year.pivot_table(index="team_id", columns="kind", values="war", aggfunc="sum", fill_value=0.0)
    war = war.reindex(columns=["hitter", "pitcher"], fill_value=0.0)
    war.columns = ["hitter_war", "pitcher_war"]
    war["team_war"] = war["hitter_war"] + war["pitcher_war"]
    war = war.reset_index()

    best = (year[year["qualified"]].sort_values("war", ascending=False).drop_duplicates("team_id")
            [["team_id", "name", "war"]].rename(columns={"name": "best_player", "war": "best_war"}))

    summary = (teams[["team_id", "team", "abbr"]].merge(record, on="team_id", how="left")
               .merge(before, on="team_id", how="left").merge(war, on="team_id", how="left")
               .merge(best, on="team_id", how="left"))
    summary["season"] = season
    summary["win_change"] = summary["w"] - summary["prev_w"]
    return summary
