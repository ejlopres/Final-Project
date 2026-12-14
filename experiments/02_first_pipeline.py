"""Step 2: first end-to-end version (v1). One file, hard-coded settings.

Reads the latest season's OOTP export and writes a small concern report for every
major league team, using three of the six planned rules:
  1. Aging core      - a top-5 performer (by WAR) on his team who is 33 or older
  2. Production drop - WAR or OPS / ERA fell sharply from last season
  6. Expiring star   - a top-10 performer on his team whose contract ends this season

Run from the repo root:   python experiments/02_first_pipeline.py
Output:                   output/first_report.csv

Known limitations of v1 (these are the reasons for the later refactor):
  - the folder, season and thresholds are hard-coded in the script
  - no check that the export files exist or have the expected columns
  - rating declines, weak positions and pitching gaps are not covered yet
  - everything lives in one long script, so nothing can be tested on its own
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "sample" / "season_2028"
SEASON = 2028
MIN_PA = 200
MIN_IP = 50

# ------------------------------------------------------------------ load
players = pd.read_csv(FOLDER / "players.csv", low_memory=False)
teams = pd.read_csv(FOLDER / "teams.csv")
bat = pd.read_csv(FOLDER / "players_career_batting_stats.csv")
pit = pd.read_csv(FOLDER / "players_career_pitching_stats.csv")
contracts = pd.read_csv(FOLDER / "players_contract.csv")

# ------------------------------------------------------- major league teams
teams = teams[(teams["level"] == 1) & (teams["allstar_team"] == 0)].copy()
teams["team"] = teams["abbr"]
teams = teams[["team_id", "team"]]

# ------------------------------------------------------------- hitters
bat = bat[(bat["level_id"] == 1) & (bat["split_id"] == 1)]
counting = ["ab", "h", "d", "t", "hr", "bb", "hp", "sf", "pa", "war"]
bat = bat.groupby(["player_id", "year"], as_index=False).agg({**{c: "sum" for c in counting}, "team_id": "last"})
bases = bat["h"] + bat["d"] + 2 * bat["t"] + 3 * bat["hr"]
obp = (bat["h"] + bat["bb"] + bat["hp"]) / (bat["ab"] + bat["bb"] + bat["hp"] + bat["sf"])
bat["ops"] = obp + bases / bat["ab"]
bat = bat[bat["pa"] >= MIN_PA]

# ------------------------------------------------------------- pitchers
pit = pit[(pit["level_id"] == 1) & (pit["split_id"] == 1)]
pit = pit.groupby(["player_id", "year"], as_index=False).agg({"outs": "sum", "er": "sum", "war": "sum", "team_id": "last"})
pit["era"] = pit["er"] / pit["outs"] * 27
pit["ip"] = pit["outs"] / 3
pit = pit[pit["ip"] >= MIN_IP]

# --------------------------------------- one table with every player-season
bat["kind"] = "hitter"
pit["kind"] = "pitcher"
both = pd.concat([bat[["player_id", "year", "team_id", "kind", "war", "ops"]], pit[["player_id", "year", "team_id", "kind", "war", "era"]]])

info = players[["player_id", "first_name", "last_name", "age"]].copy()
info["name"] = info["first_name"] + " " + info["last_name"]
both = both.merge(info[["player_id", "name", "age"]], on="player_id", how="left").merge(teams, on="team_id", how="inner")

now = both[both["year"] == SEASON].copy()
last = both[both["year"] == SEASON - 1].set_index("player_id")

# the rank of each player inside his own team, by WAR
now["team_rank"] = now.groupby("team_id")["war"].rank(ascending=False, method="first")

rows = []

# ------------------------------------------------------ rule 1: aging core
for _, p in now[(now["team_rank"] <= 5) & (now["age"] >= 33)].iterrows():
    rows.append({"team": p["team"], "player": p["name"], "rule": "Aging core", "detail": f"age {p['age']}, {p['war']:.1f} WAR"})

# -------------------------------------------------- rule 2: production drop
for _, p in now.iterrows():
    if p["player_id"] not in last.index:
        continue
    before = last.loc[p["player_id"]]
    if isinstance(before, pd.DataFrame):
        before = before.iloc[0]
    war_drop = before["war"] - p["war"]
    if p["kind"] == "hitter":
        stat_drop = before["ops"] - p["ops"]
        stat_hit = stat_drop >= 0.080
        stat_text = f"OPS {before['ops']:.3f} -> {p['ops']:.3f}"
    else:
        stat_drop = p["era"] - before["era"]
        stat_hit = stat_drop >= 0.75
        stat_text = f"ERA {before['era']:.2f} -> {p['era']:.2f}"
    if war_drop >= 1.0 or stat_hit:
        rows.append({"team": p["team"], "player": p["name"], "rule": "Production drop", "detail": f"WAR {before['war']:.1f} -> {p['war']:.1f}, {stat_text}"})

# ------------------------------------------------ rule 6: expiring star
contracts = contracts[contracts["is_major"] == 1].copy()
contracts["last_year"] = contracts["season_year"] + contracts["years"] - 1
expiring = contracts[contracts["last_year"] <= SEASON]["player_id"]
for _, p in now[(now["team_rank"] <= 10) & (now["player_id"].isin(expiring))].iterrows():
    rows.append({"team": p["team"], "player": p["name"], "rule": "Expiring star", "detail": f"{p['war']:.1f} WAR, contract ends {SEASON}"})

# ---------------------------------------------------------------- output
report = pd.DataFrame(rows, columns=["team", "player", "rule", "detail"]).sort_values(["team", "rule", "player"])
out_dir = ROOT / "output"
out_dir.mkdir(exist_ok=True)
report.to_csv(out_dir / "first_report.csv", index=False)

print(f"Season {SEASON}: {len(report)} flags written to output/first_report.csv")
print(report.groupby("rule").size().to_string())
print()
print(report[report["team"] == "OAK"].to_string(index=False))
