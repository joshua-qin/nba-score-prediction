import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Predict the next few games (today + tomorrow) using haiku_best_vegas.
This is the spec deliverable: 'predict the results of the next few games'."""
import pandas as pd
from llm_predict import llm_with_tools

all_games = pd.read_csv("data/all_games.csv")

upcoming = [
    {"date": "2026-05-06", "home_team": "NYK", "away_team": "PHI", "vegas": "NYK -10.5 / 214.5"},
    {"date": "2026-05-06", "home_team": "SAS", "away_team": "MIN", "vegas": "SAS -10.5 / 216.5"},
    {"date": "2026-05-07", "home_team": "DET", "away_team": "CLE", "vegas": "DET -3.5 / 215.5"},
    {"date": "2026-05-07", "home_team": "OKC", "away_team": "LAL", "vegas": "OKC -15.5 / 209.5"},
]

print("=" * 70)
print("UPCOMING GAME PREDICTIONS — claude-haiku-4-5 + best_vegas toolset")
print("=" * 70)

results = []
for g in upcoming:
    print(f"\n[{g['date']}] {g['away_team']} @ {g['home_team']}  (vegas: {g['vegas']})")
    pred = llm_with_tools(
        g["home_team"], g["away_team"], g["date"], all_games,
        model="claude-haiku-4-5", toolset="best_vegas",
    )
    margin = pred["home_score"] - pred["away_score"]
    winner = g["home_team"] if margin > 0 else g["away_team"]
    print(f"  Predicted: {g['home_team']} {pred['home_score']} - {g['away_team']} {pred['away_score']}")
    print(f"  Margin: {g['home_team']} {'+' if margin>=0 else ''}{margin}, total {pred['home_score']+pred['away_score']}")
    print(f"  Predicted winner: {winner}")
    print(f"  Reasoning: {pred['reasoning']}")
    results.append({
        "date": g["date"], "home": g["home_team"], "away": g["away_team"],
        "pred_home": pred["home_score"], "pred_away": pred["away_score"],
        "pred_winner": winner, "vegas": g["vegas"], "reasoning": pred["reasoning"],
    })

pd.DataFrame(results).to_csv("upcoming_predictions.csv", index=False)
print("\nSaved to upcoming_predictions.csv")
