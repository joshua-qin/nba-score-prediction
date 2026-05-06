"""Build a per-team-per-game log with box-score + derived stats (rest_days, b2b, etc)."""
import pandas as pd

raw = pd.read_csv("data/raw_games.csv")
games = pd.read_csv("data/all_games.csv")  # one row per game (already deduped)

# Build a lookup of opp_score from game_id + team perspective
# raw has 2 rows per game (one per team). We need to attach opp's points.
opp_lookup = {}  # (game_id, team) -> opp_score
for game_id, group in raw.groupby("GAME_ID"):
    if len(group) != 2:
        continue
    teams_in_game = group["TEAM_ABBREVIATION"].tolist()
    pts_in_game = group["PTS"].tolist()
    opp_lookup[(game_id, teams_in_game[0])] = pts_in_game[1]
    opp_lookup[(game_id, teams_in_game[1])] = pts_in_game[0]

raw["OPP_PTS"] = [opp_lookup.get((gid, team)) for gid, team in zip(raw["GAME_ID"], raw["TEAM_ABBREVIATION"])]
raw = raw.dropna(subset=["OPP_PTS"]).copy()
raw["OPP_PTS"] = raw["OPP_PTS"].astype(int)

# is_home from MATCHUP: "vs." = home, "@" = away
raw["IS_HOME"] = raw["MATCHUP"].str.contains("vs.", regex=False)
# Opponent abbreviation
raw["OPP_ABBR"] = raw["MATCHUP"].str.extract(r"(?:vs\.|@)\s*([A-Z]{3})")
raw["GAME_DATE"] = pd.to_datetime(raw["GAME_DATE"])

# Compute rest days per team
raw = raw.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"]).reset_index(drop=True)
raw["PREV_DATE"] = raw.groupby("TEAM_ABBREVIATION")["GAME_DATE"].shift(1)
raw["REST_DAYS"] = (raw["GAME_DATE"] - raw["PREV_DATE"]).dt.days
raw["B2B"] = raw["REST_DAYS"] == 1

# Pace estimate (possessions): 0.5 * (FGA + 0.44*FTA - OREB + TOV) summed over both teams
# Approx per-game pace = (FGA + 0.44*FTA + TOV - OREB) for one team
# Simpler total: avg of both teams' (FGA + 0.44*FTA + TOV - OREB)
raw["POSS_EST"] = raw["FGA"] + 0.44 * raw["FTA"] + raw["TOV"] - raw["OREB"]

# Offensive/defensive efficiency (per 100 possessions)
raw["OFF_EFF"] = (raw["PTS"] / raw["POSS_EST"]) * 100
raw["DEF_EFF"] = (raw["OPP_PTS"] / raw["POSS_EST"]) * 100

# Margin
raw["MARGIN"] = raw["PTS"] - raw["OPP_PTS"]

# Save streamlined log
keep = [
    "GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "OPP_ABBR", "IS_HOME",
    "PTS", "OPP_PTS", "MARGIN", "WL",
    "FG_PCT", "FG3_PCT", "FT_PCT",
    "REB", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF",
    "PLUS_MINUS", "POSS_EST", "OFF_EFF", "DEF_EFF",
    "REST_DAYS", "B2B",
]
log = raw[keep].copy()
log.columns = [c.lower() for c in log.columns]
log["game_date"] = log["game_date"].dt.strftime("%Y-%m-%d")
log.to_csv("data/team_game_log.csv", index=False)

print(f"Team game log built: {len(log)} rows")
print(log.head(3).to_string())
print()
print("Sample stats for LAL (most recent 3):")
lal = log[log["team_abbreviation"] == "LAL"].sort_values("game_date").tail(3)
print(lal[["game_date", "opp_abbr", "is_home", "pts", "opp_pts", "off_eff", "def_eff", "rest_days", "b2b"]].to_string())
