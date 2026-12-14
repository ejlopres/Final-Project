"""The six concern rules.

Every rule takes already-prepared tables plus the settings from config/rules.yaml and
returns "flags" in one common shape, so the dashboard can list them all together:

    season, team_id, abbr, team, player_id, name, rule, detail

Team-level rules (weak position, pitching gap) leave player_id and name empty.
"""
import pandas as pd

import transform

FLAG_COLUMNS = ["season", "team_id", "abbr", "team", "player_id", "name", "rule", "detail"]

AGING_CORE = "Aging core"
PRODUCTION_DROP = "Production drop"
RATING_DECLINE = "Rating decline"
WEAK_POSITION = "Weak position"
PITCHING_GAP = "Pitching gap"
EXPIRING_STAR = "Expiring star"
RULE_ORDER = [AGING_CORE, PRODUCTION_DROP, RATING_DECLINE, WEAK_POSITION, PITCHING_GAP, EXPIRING_STAR]

ROLE_LABELS = {"starter": "Rotation", "reliever": "Bullpen"}


def empty_flags():
    """A flags table with the right columns and no rows."""
    return pd.DataFrame(columns=FLAG_COLUMNS)


def _finish(frame, season, rule, detail):
    """Put a table of flagged rows into the common flag shape."""
    flags = frame.copy()
    flags["season"] = season
    flags["rule"] = rule
    flags["detail"] = detail
    for column, empty in (("player_id", pd.NA), ("name", "")):
        if column not in flags.columns:
            flags[column] = empty
    return flags[FLAG_COLUMNS].reset_index(drop=True)


# ------------------------------------------------------------------ rule 1
def aging_core(performers, config, season):
    """A top performer on his team who is old enough that his decline is a risk."""
    rule = config["aging_core"]
    older = performers[(performers["team_rank"] <= rule["top_n"]) & (performers["age"] >= rule["age"])]
    if older.empty:
        return empty_flags()
    detail = older.apply(lambda row: f"Age {row['age']}, {row['war']:.1f} WAR (No. {row['team_rank']} on the team)",
                         axis=1)
    return _finish(older, season, AGING_CORE, detail)


# ------------------------------------------------------------------ rule 2
def _production_detail(row):
    """Describe a drop: always WAR, plus OPS for hitters or ERA for pitchers."""
    text = f"WAR {row['war_prev']:.1f} -> {row['war']:.1f}"
    if row["kind"] == "hitter":
        return text + f", OPS {row['ops_prev']:.3f} -> {row['ops']:.3f}"
    return text + f", ERA {row['era_prev']:.2f} -> {row['era']:.2f}"


def production_drop(yoy, config, season):
    """A player whose WAR, OPS (hitters) or ERA (pitchers) got sharply worse than last season."""
    rule = config["production_drop"]
    is_hitter = yoy["kind"] == "hitter"
    war_fell = yoy["war_change"] <= -rule["war"]
    ops_fell = is_hitter & (yoy["ops_change"] <= -rule["ops"])
    era_rose = ~is_hitter & (yoy["era_change"] >= rule["era"])
    dropped = yoy[war_fell | ops_fell | era_rose]
    if dropped.empty:
        return empty_flags()
    return _finish(dropped, season, PRODUCTION_DROP, dropped.apply(_production_detail, axis=1))


# ------------------------------------------------------------------ rule 3
def rating_decline(changes, performers, config, season):
    """A key player whose core ratings fell since the previous archived snapshot."""
    rule = config["rating_decline"]
    is_hitter = changes["kind"] == "hitter"
    core = (is_hitter & changes["rating"].isin(rule["hitter_ratings"])) | \
           (~is_hitter & changes["rating"].isin(rule["pitcher_ratings"]))
    drops = changes[core & (changes["change"] <= -rule["drop"])]
    key_players = performers[performers["team_rank"] <= rule["top_n"]]
    joined = drops.merge(key_players, on=["player_id", "kind"])
    if joined.empty:
        return empty_flags()
    joined = joined.sort_values(["player_id", "rating"])
    joined["piece"] = joined.apply(lambda row: f"{row['rating']} {row['previous']:g} -> {row['current']:g}", axis=1)
    pieces = joined.groupby(["player_id", "kind"])["piece"].agg(", ".join).rename("pieces").reset_index()
    since = int(joined["previous_season"].iloc[0])
    flagged = key_players.merge(pieces, on=["player_id", "kind"])
    return _finish(flagged, season, RATING_DECLINE, flagged["pieces"] + f" (since {since})")


# ------------------------------------------------------------------ rule 4
def weak_position(position_war, teams, config, season):
    """A team whose position produced little WAR and ranks near the bottom of the league."""
    rule = config["weak_position"]
    frame = position_war.copy()
    frame["cutoff"] = frame.groupby("pos_label")["war"].transform(lambda wars: wars.quantile(rule["quantile"]))
    frame["league_median"] = frame.groupby("pos_label")["war"].transform("median")
    weak = frame[(frame["war"] <= frame["cutoff"]) & (frame["war"] <= rule["max_war"])]
    if weak.empty:
        return empty_flags()
    weak = weak.merge(teams[["team_id", "team", "abbr"]], on="team_id")
    detail = weak.apply(lambda row: f"{row['pos_label']}: {row['war']:.1f} WAR (league median {row['league_median']:.1f})",
                        axis=1)
    return _finish(weak, season, WEAK_POSITION, detail)


# ------------------------------------------------------------------ rule 5
def pitching_gap(roles, teams, config, season):
    """A team whose rotation or bullpen ERA is clearly worse than the league's."""
    rule = config["pitching_gap"]
    weak = roles[roles["gap"] >= rule["margin"]]
    if weak.empty:
        return empty_flags()
    weak = weak.merge(teams[["team_id", "team", "abbr"]], on="team_id")
    detail = weak.apply(lambda row: f"{ROLE_LABELS[row['role']]} ERA {row['era']:.2f} vs league "
                                    f"{row['league_era']:.2f} (+{row['gap']:.2f})", axis=1)
    return _finish(weak, season, PITCHING_GAP, detail)


# ------------------------------------------------------------------ rule 6
def expiring_star(performers, contracts, config, season, service=None, fa_years=None):
    """One of a team's best players whose contract runs out soon and who can actually leave.

    When service time is given, a player only counts if he has at least `fa_years` of major
    league service, which is when the league lets him become a free agent. Everyone else
    can be re-signed or taken to arbitration, so losing him is not the same risk.
    """
    rule = config["expiring_star"]
    frame = transform.attach_contracts(performers, contracts)
    last_year_allowed = season + rule["years"] - 1
    stars = frame[(frame["team_rank"] <= rule["top_n"]) & (frame["war"] >= rule["min_war"])
                  & (frame["last_year"] <= last_year_allowed)]
    if service is not None and fa_years is not None:
        stars = stars.merge(service, on="player_id", how="left")
        stars = stars[stars["mlb_service_years"] >= fa_years]
    if stars.empty:
        return empty_flags()
    ends = stars["last_year"].astype(int)
    detail = [f"{row.war:.1f} WAR (No. {row.team_rank} on the team), contract ends after {end}"
              + (f", {int(row.mlb_service_years)} years of service so he can become a free agent"
                 if "mlb_service_years" in stars.columns else "")
              for row, end in zip(stars.itertuples(), ends)]
    return _finish(stars, season, EXPIRING_STAR, pd.Series(detail, index=stars.index))


# --------------------------------------------------------------------- all
def run_all(tables, config, season):
    """Run all six rules and return every flag in one table.

    `tables` is a dict with: performers, yoy, rating_changes, position_war, pitching_roles,
    contracts and teams (see transform.py for how each is built). It may also have `service`
    (major league service years) and `fa_years` (years needed for free agency); with them the
    expiring-star rule only flags players who can really leave.
    """
    results = [
        aging_core(tables["performers"], config, season),
        production_drop(tables["yoy"], config, season),
        rating_decline(tables["rating_changes"], tables["performers"], config, season),
        weak_position(tables["position_war"], tables["teams"], config, season),
        pitching_gap(tables["pitching_roles"], tables["teams"], config, season),
        expiring_star(tables["performers"], tables["contracts"], config, season, tables.get("service"),
                      tables.get("fa_years")),
    ]
    results = [flags for flags in results if not flags.empty]
    if not results:
        return empty_flags().astype({"player_id": "Int64"})
    flags = pd.concat(results, ignore_index=True)
    flags["player_id"] = flags["player_id"].astype("Int64")      # whole numbers, with blanks for team-level flags
    flags["rule"] = pd.Categorical(flags["rule"], categories=RULE_ORDER, ordered=True)
    flags = flags.sort_values(["abbr", "rule", "name"], ignore_index=True)
    flags["rule"] = flags["rule"].astype(str)
    return flags
