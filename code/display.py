"""Turn report tables into the tables the dashboard shows: readable columns, formatted numbers.

Nothing here imports Streamlit, so every function can be tested on its own. The dashboard
calls these and only decides where things go on the page.
"""
import pandas as pd

import store

RATING_LABELS = {"contact": "Contact", "gap": "Gap", "power": "Power", "eye": "Eye", "strikeouts": "Avoid K",
                 "babip": "BABIP", "stuff": "Stuff", "movement": "Movement", "control": "Control",
                 "hra": "Avoid HR", "pbabip": "pBABIP"}
UP, DOWN = "▲", "▼"
GOOD, BAD = "#2f9e50", "#d64541"   # text colors for better / worse; readable on light and dark pages


def ip_text(innings):
    """Innings the way box scores write them: 204.2 means 204 and two thirds."""
    if pd.isna(innings):
        return ""
    outs = round(innings * 3)
    return f"{outs // 3}.{outs % 3}"


def ops_text(ops):
    """.894 style; blank when missing."""
    return "" if pd.isna(ops) else f"{ops:.3f}".lstrip("0")


def holder_text(prospect):
    """'Matt Ludwig (33, 2.2 WAR, thru 2028)' for the player holding a prospect's spot, or '' if nobody."""
    if pd.isna(prospect.get("incumbent")):
        return ""
    until = f", thru {int(prospect['incumbent_until'])}" if pd.notna(prospect.get("incumbent_until")) else ""
    return (f"{prospect['incumbent']} ({int(prospect['incumbent_age'])}, {prospect['incumbent_war']:.1f} WAR"
            f"{until})")


def concern_details(flags, seasons, season, saved_tiers, default_tiers):
    """The team's flags with each player's position, age, playing time and WAR, plus a concern level.

    The level is the one the user saved if there is one, otherwise the rule's default from
    the config (concern_tiers). Team-level flags (weak position, pitching gap) show "Team".
    """
    year = seasons[seasons["year"] == season].copy()
    year["time"] = year["pa"].fillna(year["ip"] * 3)
    year = year.sort_values("time", ascending=False).drop_duplicates("player_id")
    year["playing"] = [f"{int(g)} G" if kind == "hitter" else f"{int(g)} G, {ip_text(ip)} IP"
                       for kind, g, ip in zip(year["kind"], year["g"], year["ip"])]
    info = year[["player_id", "slot", "age", "playing", "war"]]
    details = flags.copy()
    details["player_id"] = details["player_id"].astype("Int64")
    info = info.assign(player_id=info["player_id"].astype("Int64"))
    details = details.merge(info, on="player_id", how="left")
    details["who"] = details["name"].where(details["name"].fillna("") != "", "Team")
    details["key"] = [store.concern_key(abbr, rule, name, detail) for abbr, rule, name, detail in
                      zip(details["abbr"], details["rule"], details["name"].fillna(""), details["detail"])]
    details["tier"] = [saved_tiers.get(key, default_tiers.get(rule, "Medium"))
                       for key, rule in zip(details["key"], details["rule"])]
    return details[["key", "tier", "rule", "who", "slot", "age", "playing", "war", "detail"]].reset_index(drop=True)


def roster_tables(roster, abbr, season):
    """The team's roster next to last season, split into position players, starters and relievers.

    Returns {group name: DataFrame} with display column names. Changes are this season minus last.
    """
    mine = roster[roster["abbr"] == abbr]
    last = str(season - 1)
    hitters = mine[mine["group"] == "Position players"]
    tables = {"Position players": pd.DataFrame({
        "Pos": hitters["slot"], "Player": hitters["name"], "Age": hitters["age"], "G": hitters["g"],
        "PA": hitters["pa"], "OPS": hitters["ops"], "OPS +/-": hitters["ops_change"],
        f"WAR {last}": hitters["war_prev"], "WAR": hitters["war"], "WAR +/-": hitters["war_change"]})}
    for group in ("Starting pitchers", "Relievers"):
        pitchers = mine[mine["group"] == group].sort_values("ip", ascending=False)
        tables[group] = pd.DataFrame({
            "Player": pitchers["name"], "Age": pitchers["age"], "G": pitchers["g"], "GS": pitchers["gs"],
            "IP": pitchers["ip"].map(ip_text), "ERA": pitchers["era"], "ERA +/-": pitchers["era_change"],
            f"WAR {last}": pitchers["war_prev"], "WAR": pitchers["war"], "WAR +/-": pitchers["war_change"]})
    return {group: table.reset_index(drop=True) for group, table in tables.items()}


def rating_cell(current, change):
    """'6 ▲1' / '5 ▼1' / '7' for a rating and its change."""
    if pd.isna(current):
        return ""
    text = f"{current:g}"
    if pd.notna(change) and change != 0:
        text += f" {UP if change > 0 else DOWN}{abs(change):g}"
    return text


def ratings_table(wide, abbr, kind, rating_names, only_changed=False):
    """One row per player of `kind` ('hitter' or 'pitcher') with every rating and its change in one cell."""
    mine = wide[(wide["abbr"] == abbr) & (wide["kind"] == kind)]
    if only_changed:
        changed = [f"{name}_change" for name in rating_names if f"{name}_change" in mine.columns]
        mine = mine[mine[changed].fillna(0).ne(0).any(axis=1)]
    table = pd.DataFrame({"Pos": mine["slot"], "Player": mine["name"], "Age": mine["age"]})
    for name in rating_names:
        if name in mine.columns:
            table[RATING_LABELS.get(name, name)] = [rating_cell(current, change) for current, change in
                                                    zip(mine[name], mine[f"{name}_change"])]
    table["Net"] = mine["net"].map(lambda net: "" if pd.isna(net) or net == 0 else f"{net:+g}")
    return table.reset_index(drop=True)


def color_change(value, lower_is_better=False):
    """CSS text color for a change: green when it is an improvement, red when it is worse."""
    if isinstance(value, str):
        if UP in value or value.startswith("+"):
            return f"color: {GOOD}"
        if DOWN in value or (value.startswith("-") and len(value) > 1):
            return f"color: {BAD}"
        return ""
    if pd.isna(value) or value == 0:
        return ""
    better = value < 0 if lower_is_better else value > 0
    return f"color: {GOOD if better else BAD}"


def formatted(table, formats):
    """The table as text, with each column's format applied and blanks (not 'None') for missing values.

    `formats` maps a column to a format string like '{:.1f}' or to a function.
    """
    text = table.copy()
    for column, fmt in formats.items():
        if column in text.columns:
            convert = fmt if callable(fmt) else fmt.format
            text[column] = [_no_signed_zero(convert(value)) if pd.notna(value) else "" for value in table[column]]
    return text.astype(object).where(table.notna(), "")


def _is_zero(text):
    """True for text like '0.0', '-0.0', '+0.000' or '$0.0M' (a value that rounds to zero)."""
    digits = [char for char in str(text) if char.isdigit()]
    return bool(digits) and set(digits) == {"0"}


def _no_signed_zero(text):
    """'-0.0' and '+0.0' read as plain '0.0'."""
    return text.replace("-", "", 1).replace("+", "", 1) if _is_zero(text) else text


def style_table(table, formats, higher_better=(), lower_better=()):
    """A pandas Styler for st.dataframe: formatted text, with green/red change columns.

    higher_better: columns where a rise is good (WAR, OPS, surplus). lower_better: where a
    fall is good (ERA). Rating cells like '6 ▲1' are colored by their arrow.
    """
    text = formatted(table, formats)
    styler = text.style
    for columns, lower in ((higher_better, False), (lower_better, True)):
        for column in [column for column in columns if column in table.columns]:
            colors = ["" if _is_zero(shown) else color_change(value, lower_is_better=lower)
                      for value, shown in zip(table[column], text[column])]
            styler = styler.apply(lambda _, colors=colors: colors, subset=[column])
    return styler.hide(axis="index")


def signed_money(millions_value):
    """+$3.2M / -$1.5M for a surplus given in millions."""
    return f"{'-' if millions_value < 0 else '+'}${abs(millions_value):.1f}M"


def millions(series):
    """Dollars to millions of dollars (for $12.5M style columns)."""
    return series / 1e6


def sample_note(player, season):
    """A short note after a name when last season was a small sample, like " (174 PA in 2027)"; else empty."""
    if not player.get("small_sample"):
        return ""
    if pd.notna(player.get("pa_prev")):
        return f" *({player['pa_prev']:.0f} PA in {season - 1})*"
    return f" *({player['ip_prev']:.0f} IP in {season - 1})*"
