import pandas as pd

raw = pd.read_csv("data/raw_games.csv")

def consolidate_games(df):
    games = []
    for game_id, group in df.groupby("GAME_ID"):
        if len(group) != 2:
            continue
        home_row = group[group["MATCHUP"].str.contains("vs.", regex=False)]
        away_row = group[group["MATCHUP"].str.contains("@", regex=False)]
        if len(home_row) != 1 or len(away_row) != 1:
            continue
        h, a = home_row.iloc[0], away_row.iloc[0]
        games.append({
            "game_id": game_id,
            "date": h["GAME_DATE"],
            "home_team": h["TEAM_ABBREVIATION"],
            "away_team": a["TEAM_ABBREVIATION"],
            "home_score": int(h["PTS"]),
            "away_score": int(a["PTS"]),
            "home_won": h["WL"] == "W",
        })
    return pd.DataFrame(games).sort_values(["date", "game_id"]).reset_index(drop=True)

games = consolidate_games(raw)
games.to_csv("data/all_games.csv", index=False)
print(f"Total consolidated games: {len(games)}")
print(f"Date range: {games['date'].min()} to {games['date'].max()}")
print()

eval_set = games.tail(30).reset_index(drop=True)
eval_set.to_csv("data/eval_set.csv", index=False)
print(f"Eval set: {len(eval_set)} games")
print(f"Eval date range: {eval_set['date'].min()} to {eval_set['date'].max()}")
print()
print("First 5 eval games:")
print(eval_set.head().to_string())
print()
print(f"Home win rate in eval: {eval_set['home_won'].mean():.0%}")
print(f"Avg home score: {eval_set['home_score'].mean():.1f}")
print(f"Avg away score: {eval_set['away_score'].mean():.1f}")
print(f"Avg margin (home - away): {(eval_set['home_score'] - eval_set['away_score']).mean():+.1f}")
