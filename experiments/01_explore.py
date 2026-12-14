"""Step 1: first look at the OOTP exports (EXPERIMENT, not production code).

Goal: answer a few questions by hand before designing the real pipeline.
  1. What do the raw tables look like, and which rows do I actually need?
  2. Can I get top performers, year-over-year change, rating change and
     expiring contracts out of the exports?

Run from the repo root:   python experiments/01_explore.py
"""
from pathlib import Path

import pandas as pd

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"
LATEST = "season_2028"
PREVIOUS = "season_2027"
LATEST_YEAR = 2028
MIN_PA = 200

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# ---------------------------------------------------------------- 1. load
folder = SAMPLE / LATEST
players = pd.read_csv(folder / "players.csv", low_memory=False)
teams = pd.read_csv(folder / "teams.csv")
bat = pd.read_csv(folder / "players_career_batting_stats.csv")
pit = pd.read_csv(folder / "players_career_pitching_stats.csv")
contracts = pd.read_csv(folder / "players_contract.csv")

print("=== 1. raw shapes ===")
for name, df in [("players", players), ("teams", teams), ("bat", bat), ("pit", pit), ("contracts", contracts)]:
    print(f"{name:10s} {df.shape}")
print("years in batting table:", sorted(bat["year"].unique()))

# -------------------------------------------------- 2. keep the rows I need
# level_id 1 = major league, split_id 1 = overall (not vs L / vs R / playoffs)
bat = bat[(bat["level_id"] == 1) & (bat["split_id"] == 1)]
pit = pit[(pit["level_id"] == 1) & (pit["split_id"] == 1)]
print("\n=== 2. after filtering to MLB overall ===")
print("bat rows:", len(bat), "| pit rows:", len(pit))

# ------------------------------- 3. players traded mid-season have 2 rows
# Decision: sum the counting stats per player-year (rates like OPS are computed afterwards
# from the summed totals), and credit the season to the team he played for last.
counting = ["ab", "h", "d", "t", "hr", "bb", "hp", "sf", "pa", "war"]
bat = bat.groupby(["player_id", "year"], as_index=False).agg({**{c: "sum" for c in counting}, "team_id": "last"})

# ---------------------------------------------------- 4. compute OPS, ERA
total_bases = bat["h"] + bat["d"] + 2 * bat["t"] + 3 * bat["hr"]
obp = (bat["h"] + bat["bb"] + bat["hp"]) / (bat["ab"] + bat["bb"] + bat["hp"] + bat["sf"])
bat["ops"] = obp + total_bases / bat["ab"]

pit = pit.groupby(["player_id", "year"], as_index=False).agg({"outs": "sum", "er": "sum", "gs": "sum", "war": "sum", "team_id": "last"})
pit["era"] = pit["er"] / pit["outs"] * 27

# --------------------------------------------------------- 5. add names
info = players[["player_id", "first_name", "last_name", "age", "position"]].copy()
info["name"] = info["first_name"] + " " + info["last_name"]
info = info.drop(columns=["first_name", "last_name"])
team_names = teams[["team_id", "abbr"]]
bat = bat.merge(info, on="player_id", how="left").merge(team_names, on="team_id", how="left")

print("\n=== 5. top 10 hitters by WAR, latest season ===")
latest = bat[(bat["year"] == LATEST_YEAR) & (bat["pa"] >= MIN_PA)]
print(latest.sort_values("war", ascending=False).head(10)[["name", "abbr", "position", "age", "pa", "ops", "war"]].round(3))

# ----------------------------------------- 6. year-over-year (one export!)
# The career table already holds every season, so no second file needed.
print("\n=== 6. biggest WAR improvers, 2027 -> 2028 ===")
wide = bat[bat["pa"] >= MIN_PA].pivot(index="player_id", columns="year", values="war")
both = wide[[LATEST_YEAR - 1, LATEST_YEAR]].dropna()
both["change"] = both[LATEST_YEAR] - both[LATEST_YEAR - 1]
top = both.sort_values("change", ascending=False).head(5).join(info.set_index("player_id")["name"])
print(top.round(2))
print("hitters with 200+ PA in both years:", len(both))

# --------------------------------------- 7. rating change between snapshots
print("\n=== 7. contact rating change, 2027 snapshot -> 2028 snapshot ===")
col = "batting_ratings_overall_contact"
old = pd.read_csv(SAMPLE / PREVIOUS / "players_batting.csv", usecols=["player_id", col])
new = pd.read_csv(SAMPLE / LATEST / "players_batting.csv", usecols=["player_id", col])
ratings = old.merge(new, on="player_id", suffixes=("_old", "_new"))
ratings["change"] = ratings[col + "_new"] - ratings[col + "_old"]
print(ratings["change"].value_counts().sort_index())

# ---------------------------------------------------- 8. expiring contracts
print("\n=== 8. best hitters with contracts ending this season ===")
major = contracts[contracts["is_major"] == 1].copy()
major["last_year"] = major["season_year"] + major["years"] - 1
expiring = major[major["last_year"] <= LATEST_YEAR][["player_id", "last_year"]]
print(latest.merge(expiring, on="player_id").sort_values("war", ascending=False).head(5)[["name", "abbr", "war", "last_year"]].round(2))
