from nba_api.stats.endpoints import leaguegamefinder
import pandas as pd

gf = leaguegamefinder.LeagueGameFinder(
    season_nullable="2025-26",
    league_id_nullable="00",
)
raw = gf.get_data_frames()[0]
print(f"Raw rows: {len(raw)}")
print(f"Columns: {raw.columns.tolist()}")
print()
print("First 2 rows:")
print(raw.head(2).to_string())
print()
print(f"Date range: {raw['GAME_DATE'].min()} to {raw['GAME_DATE'].max()}")

raw.to_csv("data/raw_games.csv", index=False)
print("\nSaved to raw_games.csv")
