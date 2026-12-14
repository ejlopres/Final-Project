# OOTP End-of-Season Report

A Python data pipeline that turns the CSV files exported by **Out of the Park Baseball 27 (OOTP)** into an end-of-season report for each team in a league. It acquires the export files, cleans and combines them with pandas, applies six configurable "concern" rules (aging core, production drop, rating decline, weak position, pitching gap, expiring star), looks ahead with prospects, contract value and suggested moves, saves everything as tables, and shows it in a Streamlit dashboard. The audience is an OOTP manager (the user) who wants a better end-of-year summary than the game's own screens: who played where, who improved or declined against last season, which spots are weak, who is about to leave in free agency, and which prospects are coming for which job. It was built and tuned on a 30-team, MLB-style fictional league (6 levels, designated hitter, 162 games, five seasons 2026-2030) that is included as sample data.

Built for IST 356 (final project).

## What you get

The dashboard has a team picker and a season picker, and five tabs:

| Tab | What it shows |
|---|---|
| **Team report** | A baseball diamond with the player who played the most games at each position (name, age, WAR), including the DH; the five-man rotation and the bullpen listed by WAR; highlights (best player, biggest improver and decline); top performers. |
| **Concerns** | Every flag for the team with the player's position, age, games played and WAR. Each flag can be moved between High / Medium / Low / Dismissed. Your choices are saved. |
| **Year over year** | WAR change for every player who played in both seasons, rosters grouped like Baseball-Reference (by position, starters, relievers), and a one-row-per-player table of rating changes. |
| **League** | Wins against team WAR, a red-to-green heatmap of WAR by position for every team, rotation and bullpen ERA against the league. |
| **The Future** | Prospects and the spot they are coming for (and who holds it now), suggested moves for each team (players to move on from, trade targets, free agency targets, prospects to plan around), and a contract value table (WAR x $10M against salary). |

## Install and run

You need a recent Python 3 (the project was built and tested on 3.13).

```bash
git clone <this repository>
cd <repository folder>
pip install -r requirements.txt
```

**1. Run the pipeline on the included sample league** (no OOTP needed):

```bash
python code/project.py --season all
```

This reads `data/sample/` (five seasons), writes a report for each season into `output/season_YYYY/`, and prints how many concerns each season produced. `--season 2030` builds just one season; with no `--season` it builds the latest.

**2. Open the dashboard:**

```bash
streamlit run code/dashboard.py
```

**3. Run the tests** (about 80 seconds, 256 tests):

```bash
python -m pytest tests/test_config.py tests/test_acquire.py tests/test_clean.py tests/test_transform.py tests/test_rules.py tests/test_store.py tests/test_pipeline.py tests/test_charts.py tests/test_dashboard.py tests/test_future.py tests/test_display.py -q
```

(The `tests/` folder holds only these project tests. They do not need OOTP, only the sample data.)

All command line options:

| Option | Meaning |
|---|---|
| `--source` | A folder of `season_YYYY` folders (like `data/sample`), one OOTP CSV export folder, or `auto` to look for the newest OOTP export in the usual Windows Documents folder. Default: the sample league. |
| `--archive` | Where a single export is saved so later seasons can use its ratings. Default `data/archive`. |
| `--out` | Where the report files go. Default `output`. |
| `--config` | A settings file. Default `config/rules.yaml`. |
| `--season` | A year, or `all`. Default: the latest season. |

## Using your own OOTP league

### Step 1: tell OOTP which files to export

In OOTP, open **Game Settings > Database > Database Tools > Configure Data Export for CSV Files** and tick these boxes. (Other files can stay ticked; the pipeline ignores them.)

| Box to tick | Used for |
|---|---|
| `players` | names, ages, positions, team, free agent and retired flags |
| `teams` | team names, abbreviations, league, division, level (MLB, AAA, ...) |
| `players_career_batting_stats` | hitter seasons: games, plate appearances, OPS parts, WAR |
| `players_career_pitching_stats` | pitcher seasons: innings, ERA parts, games started, WAR |
| `players_career_fielding_stats` | games at each fielding position, which decides who plays where (and the DH) |
| `players_batting` | hitter ratings (contact, gap, power, eye, strikeouts) for rating changes |
| `players_pitching` | pitcher ratings (stuff, movement, control, home run avoidance) |
| `players_value` | OOTP's own overall and potential rating (1-10) used for prospects |
| `players_contract` | salaries and the year each contract ends |
| `players_roster_status` | years of MLB service time |
| `team_history_record` | wins, losses, division finish |
| `leagues` | the league's own rules: service years to reach arbitration and free agency, games per season |

Then run **Export data to CSV files**. OOTP writes them to:

```
<your league>.lg/import_export/csv
```

on Windows usually under `Documents/Out of the Park Developments/OOTP Baseball 27/saved_games/`. OOTP **overwrites this folder every time you export**, so copy or process each season before you export the next one.

### Step 2: get the CSVs to the pipeline

If the CSVs are on your computer, point the pipeline at the folder. It accepts the `csv` folder itself, its parent `import_export`, or the `.lg` league folder:

```bash
python code/project.py --source "C:/path/to/your league.lg/import_export/csv"
```

The pipeline checks that every needed file and column is present (and lists everything that is missing in one message), detects the season from the standings, and copies the needed files into `data/archive/season_YYYY`.

Do this **once at the end of each season**. Each run adds that season to the archive, and the archive is what gives the next season its rating history, because OOTP's ratings files only hold the current ratings. A first-ever export works and gives a full report except for the rating decline rule and the rating tables, which need two snapshots. (Career statistics are cumulative, so one export already contains every earlier season's stats, which is why year-over-year WAR works from a single export.)

If you already have several seasons exported, run `--source` once for each season's folder, oldest first, then build every report:

```bash
python code/project.py --source "<csv folder for 2026>"
python code/project.py --source "<csv folder for 2027>"
python code/project.py --source "<csv folder for 2028>" --season all
```

You can also create the folders yourself: put each season's CSVs in a folder named `season_2026`, `season_2027`, and so on, inside one parent folder, and use that parent as `--source`. This is exactly how `data/sample/` is laid out.

If you work in a GitHub Codespace (or any remote machine) it cannot see files on your PC. Upload the export folder through the file explorer, or zip it, upload the zip and `unzip` it, then use that path as `--source`.

### Step 3: shrink the export if you want to commit it

A full MLB-style export is 20 to 35 MB per season. `code/make_sample.py` keeps only the columns and rows the pipeline reads (about 2 MB per season):

```bash
python code/make_sample.py "<csv folder 2029>" "<csv folder 2030>" --out data/sample
```

## Data sources

All data comes from one place: the CSV export of an OOTP league created and simulated by the author. The league was exported once per season (five exports, 2026-2030). Nothing is downloaded from the internet and no API keys or secrets are used. The committed sample in `data/sample/` is a trimmed copy of those exports.

Notes on the data worth knowing:

* **Ratings scale.** OOTP can show ratings on 20-80 or 1-10. This project is tuned for **1-10** (the rating decline rule fires when a core rating drops by 1). If your game uses 20-80, raise `rating_decline.drop` in `config/rules.yaml` (for example to 5). Prospects use OOTP's own 1-10 `oa_rating` and `pot_rating`.
* **WAR** is OOTP's own WAR for each player. The $10M per WAR used for contract value is the common market estimate and is a setting (`future.dollars_per_war`).
* **League rules come from the export.** The service years needed for arbitration (3) and free agency (6) are read from `leagues.csv`, so a different league setup is picked up automatically.

## How it works

```
OOTP CSV export  ->  acquire  ->  clean  ->  transform  ->  rules + future  ->  store  ->  dashboard
                    validate     filter,     merge, group,   concern flags,     parquet     Streamlit
                    + archive    derive      pivot, melt     prospects, moves   + csv       + Plotly
```

| File | Job |
|---|---|
| `code/acquire.py` | finds and validates the export (every file and column), detects the season, archives one season per folder |
| `code/clean.py` | filters to major league rows, merges mid-season trade stints, computes OPS and ERA, builds names and dates, reads contracts, service, ratings and league rules |
| `code/transform.py` | builds one table of player seasons, the fielding-based lineup and DH, the depth chart, year-over-year and roster changes, rating changes, position WAR, team summary |
| `code/rules.py` | the six concern rules |
| `code/future.py` | contract value, prospects, team needs, suggested moves |
| `code/report.py` | wires one season's report together |
| `code/store.py` | saves and loads the tables (parquet for the dashboard, csv copies you can open in Excel), plus the saved concern levels |
| `code/charts.py`, `code/display.py`, `code/dashboard.py` | the Plotly charts, table formatting and the Streamlit app |
| `code/project.py` | the command line entry point |
| `code/make_sample.py` | shrinks an export into a small sample |
| `config/rules.yaml` | every threshold, all changeable without touching code |
| `experiments/` | the first prototypes (01 explore, 02 first pipeline), kept as development history |

The report for a season uses that season's own files for stats, contracts and standings, and every snapshot up to that season for rating history.

### The six concern rules

All thresholds live in `config/rules.yaml` and are tuned so a team gets a short, useful list (about 10 flags per team on the sample league).

1. **Aging core** - one of the team's top 5 players by WAR who is 33 or older.
2. **Production drop** - WAR fell by 2.0+, or OPS fell by .120+, or ERA rose by 1.5+ against last season (both seasons need 200 PA or 50 IP).
3. **Rating decline** - a core rating of one of the team's top 10 players fell by 1+ since the last snapshot.
4. **Weak position** - the team is in the bottom quarter of the league at a position and below 1.5 WAR there. (This rule is defined by a league percentile, so it flags about the same number of spots in every season.)
5. **Pitching gap** - rotation or bullpen ERA at least 0.50 worse than the league.
6. **Expiring star** - one of the team's top 5 players with 4+ WAR whose contract ends after this season **and** who has the years of service to actually reach free agency. Players still under team control are not flagged.

### Output files

Each report season is written to `output/season_YYYY/` as parquet (fast, keeps types, read by the dashboard) and csv (open in Excel): `team_summary`, `top_performers`, `year_over_year`, `roster_change`, `rating_changes`, `position_war`, `pitching_roles`, `flags`, `player_seasons`, `depth_chart`, `player_value`, `prospects`, `team_needs`, `moves` and `league_rules`, plus `metadata.json` (when it was built, from where, and the exact settings used). Concern levels you set in the dashboard are saved to `concern_tiers.csv` in the same folder.

## Settings you can change

Everything is in `config/rules.yaml`, with a comment on each value. Pass another file with `--config my_rules.yaml`; anything you leave out falls back to the default, and an invalid value stops the run with a message naming the setting. Examples: raise `production_drop.war` for shorter lists, set `expiring_star.years: 2` to look two seasons ahead, set `future.prospect_min_potential: 6` for more prospects.

## Development history

The project was built in logical steps, each tested before the next:

1. `experiments/01_explore.py`, `02_first_pipeline.py` - exploring the exports and a first end-to-end script
2. configuration and settings validation
3. acquire (find, validate, archive)
4. clean
5. transform
6. rules
7. store
8. project command line and tests of the whole pipeline
9. charts and the dashboard
10. the lineup diamond, tiered concerns, roster tables, heatmap and The Future tab
11. migration from the first small 8-team league to the 30-team MLB-style league (fielding, DH, service time, OOTP's own ratings, small-sample handling)

Commit your work at each step so the git history shows them. The `experiments/` folder was written against the first small league and is kept only as a record of the early attempts.

## Limits and honest gaps

* **Rule thresholds are tuned to one league.** A league with different scoring, a different number of teams or a different rating scale may need different values in `rules.yaml`. Rating decline is the noisiest rule (it produces the most flags).
* **Ratings history needs yearly exports.** OOTP only stores current ratings, so the rating rule and rating tables need one archived export per season.
* **The DH is inferred.** Fielding stats record only games in the field. A hitter's DH games are his games batted minus his games fielded.
* **Position players who pitch** and **pitchers who bat** are kept out of the lineup and roster tables.
* **Small samples.** A player with fewer than 200 PA (or 50 IP) in the earlier season still appears in the improver and decline highlights, marked with `*`, but he cannot trigger the concern rules, because a change from a tiny sample is mostly noise.
* **Suggested moves are starting points.** They use WAR, salary, contract status and positional need. They do not know about no-trade clauses, payroll limits, injuries, or whether another team would accept a trade.
* **Windows-style auto-detect.** `--source auto` only looks in the usual Windows Documents folders; otherwise pass the path.
* **Scale.** The pipeline reads only the columns it needs and runs in a few seconds per season on the 30-team league, but it has not been tried on leagues with several hundred teams.

### How far can this extend?

The sample league is already an MLB-style league: 30 teams, six levels of minor leagues, a designated hitter, arbitration and free agency by service time. Pointing the pipeline at a **real-roster MLB simulation** (OOTP's "Major League Baseball" start with real players and teams) uses the same export, with no code changes. Likely follow-up work for that case: re-tuning the rule thresholds against the real league, adding the optional export files that the pipeline does not use yet (`players_fielding` defense ratings, `players_contract_extension`, `players_salary_history`, `team_financials`, `trade_history`) for better defense and payroll analysis, and adding a payroll-limit check to the suggested moves. The same design (acquire, clean, transform, rules, store, report) would also work for other OOTP-style sports games that export CSV tables, with new column lists in `acquire.py` and new rules.

## AI use statement

I used **Claude (Anthropic's AI assistant)** throughout this project, in a chat with the project guidelines and class content attached. I used it for:

* **Brainstorming and planning:** judging whether the idea met the project requirements, designing the sample-data plan (which exports to make), and sketching the pipeline structure and the six concern rules.
* **Writing code and tests:** most of the code in `code/` and the tests in `tests/` was drafted by Claude in steps, and I ran the tests and the pipeline myself after each step (the test counts I reported at each step were from my own runs).
* **Writing the README.**

I decided what the project should do, built the OOTP leagues and made all of the exports myself, chose which rules and features I wanted, chose the 1-10 rating scale, and asked for the dashboard changes (the diamond, the concern levels, the roster tables, the red-to-green heatmap, The Future tab, and the move to the MLB-style league).

Places where the AI's output was wrong or needed changing, and how it was fixed:

* **Rating decline threshold.** The first version used a drop of 5, which only makes sense on the 20-80 scale. My game uses 1-10, so the rule flagged nothing. We changed the threshold to 1 and documented the scale in the settings and this README.
* **`team_roster.csv` misread.** An early assumption that this file was each team's roster was wrong; it is not a roster. The lineup and roster came from the stats files instead.
* **Year-over-year needed only one export.** The first design assumed one export per season for statistics; career stat tables are cumulative, so the latest export already holds earlier seasons. This was checked with a test (`test_stats_for_both_years_come_from_the_latest_export_only`).
* **Noisy thresholds.** The first thresholds flagged too many players. They were tuned on the sample league until each team got a short list.
* **Read-only copy bug.** A test failed with a `PermissionError` when the sample files were read-only, because copying files also copied their permissions. The code now copies only file contents.
* **Young prospects wrongly treated as ready.** A prospect who was years away was marked as pushing out a veteran. A check on the arrival estimate was added so only prospects who are ready now or one to two years away count.
* **Chart theme ignored dark mode,** because Streamlit reported "light" when dark was forced. The code now checks the theme setting first.
* **A bug I found myself.** A catcher who improved by 4.5 WAR was missing from the team's "biggest improver" line and chart. The cause was that those used the regulars-only table, and he had only 174 plate appearances the season before. I asked for the fix: highlights and the chart now use every player who played in both seasons, small samples are marked with `*`, and the concern rules still use the strict table.
* **A missing team.** On the 30-team league one team's abbreviation, "NA", was read by pandas as a missing value and its players lost their team. The file reader now treats only empty cells as missing, and tests cover the sample league's 30 distinct teams.

## Project layout

```
code/         the pipeline, charts and dashboard
config/       rules.yaml, every threshold
data/sample/  the five-season sample league (committed)
data/archive/ seasons archived from your own exports (not committed)
experiments/  the first prototypes
output/       generated reports (not committed)
tests/        the test suite
.streamlit/   dashboard theme
```
