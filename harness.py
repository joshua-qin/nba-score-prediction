"""Eval harness + heuristic baseline. predict_fn signature:
    predict_fn(home_team, away_team, date, history_df) -> {"home_score": int, "away_score": int, "reasoning": str}
"""
import pandas as pd


def evaluate(predict_fn, eval_set, all_games, verbose=False):
    predictions = []
    for i, game in eval_set.iterrows():
        # Leakage guard: only games strictly before this game's date
        history = all_games[all_games["date"] < game["date"]].copy()
        try:
            pred = predict_fn(game["home_team"], game["away_team"], game["date"], history)
            row = {
                "game_id": game["game_id"],
                "date": game["date"],
                "home_team": game["home_team"],
                "away_team": game["away_team"],
                "pred_home": int(pred["home_score"]),
                "pred_away": int(pred["away_score"]),
                "actual_home": game["home_score"],
                "actual_away": game["away_score"],
                "actual_home_won": game["home_won"],
                "pred_home_won": int(pred["home_score"]) > int(pred["away_score"]),
                "reasoning": pred.get("reasoning", ""),
            }
            predictions.append(row)
            if verbose:
                print(f"[{i+1}/{len(eval_set)}] {game['away_team']}@{game['home_team']}: "
                      f"pred {pred['home_score']}-{pred['away_score']}, "
                      f"actual {game['home_score']}-{game['away_score']}")
        except Exception as e:
            print(f"Error on game {game['game_id']}: {e}")
            continue

    df = pd.DataFrame(predictions)
    df["home_err"] = (df["pred_home"] - df["actual_home"]).abs()
    df["away_err"] = (df["pred_away"] - df["actual_away"]).abs()
    df["margin_err"] = ((df["pred_home"] - df["pred_away"]) - (df["actual_home"] - df["actual_away"])).abs()

    metrics = {
        "n": len(df),
        "mae_home": df["home_err"].mean(),
        "mae_away": df["away_err"].mean(),
        "mae_margin": df["margin_err"].mean(),
        "rmse_margin": (df["margin_err"] ** 2).mean() ** 0.5,
        "winner_acc": (df["pred_home_won"] == df["actual_home_won"]).mean(),
    }
    return metrics, df


def get_team_recent_games(team, history, n=5):
    """Return team's last n games as a list of dicts."""
    team_games = history[
        (history["home_team"] == team) | (history["away_team"] == team)
    ].tail(n)
    out = []
    for _, g in team_games.iterrows():
        if g["home_team"] == team:
            out.append({
                "date": g["date"],
                "team_score": int(g["home_score"]),
                "opp": g["away_team"],
                "opp_score": int(g["away_score"]),
                "home_or_away": "home",
                "won": bool(g["home_won"]),
            })
        else:
            out.append({
                "date": g["date"],
                "team_score": int(g["away_score"]),
                "opp": g["home_team"],
                "opp_score": int(g["home_score"]),
                "home_or_away": "away",
                "won": not bool(g["home_won"]),
            })
    return out


def baseline_avg_last5(home_team, away_team, date, history):
    """Predict by avg points-scored over last 5 games for each team."""
    home_recent = get_team_recent_games(home_team, history, n=5)
    away_recent = get_team_recent_games(away_team, history, n=5)
    home_avg = sum(g["team_score"] for g in home_recent) / max(len(home_recent), 1) if home_recent else 110
    away_avg = sum(g["team_score"] for g in away_recent) / max(len(away_recent), 1) if away_recent else 110
    return {
        "home_score": int(round(home_avg)),
        "away_score": int(round(away_avg)),
        "reasoning": "avg of last 5 games for each team",
    }


def baseline_always_home(home_team, away_team, date, history):
    """Always predict home wins by 5 (110-105). Tests home court advantage as priors."""
    return {
        "home_score": 110,
        "away_score": 105,
        "reasoning": "constant home win 110-105",
    }


_VEGAS_CACHE = None

def baseline_vegas(home_team, away_team, date, history):
    """Vegas baseline: uses real closing spreads + totals to predict scores.
    Returns None-fallback (110-110) for games not in vegas_lines.csv."""
    global _VEGAS_CACHE
    import pandas as pd
    if _VEGAS_CACHE is None:
        _VEGAS_CACHE = pd.read_csv("data/vegas_lines.csv")
    row = _VEGAS_CACHE[
        (_VEGAS_CACHE["date"] == date)
        & (_VEGAS_CACHE["home_team"] == home_team)
        & (_VEGAS_CACHE["away_team"] == away_team)
    ]
    if len(row) == 0:
        return {"home_score": 110, "away_score": 110, "reasoning": "no vegas line available - fallback"}
    r = row.iloc[0]
    return {
        "home_score": int(round(r["vegas_home_score"])),
        "away_score": int(round(r["vegas_away_score"])),
        "reasoning": f"vegas: home_spread={r['home_spread']:+.1f}, total={r['total']}",
    }


def baseline_pace_efficiency(home_team, away_team, date, history):
    """
    Vegas-style baseline: predict via pace × efficiency math.
    Same first-order logic Vegas uses (without market inputs).

    home_score = avg_pace * (home_off_eff + away_def_eff) / 200 + HCA
    away_score = avg_pace * (away_off_eff + home_def_eff) / 200
    HCA ~= 2.5 points (NBA avg).
    """
    import pandas as pd
    log = pd.read_csv("data/team_game_log.csv")
    HCA = 2.5

    h_log = log[(log["team_abbreviation"] == home_team) & (log["game_date"] < date)]
    a_log = log[(log["team_abbreviation"] == away_team) & (log["game_date"] < date)]
    if len(h_log) == 0 or len(a_log) == 0:
        return {"home_score": 110, "away_score": 105, "reasoning": "no data fallback"}

    h_off, h_def = h_log["off_eff"].mean(), h_log["def_eff"].mean()
    a_off, a_def = a_log["off_eff"].mean(), a_log["def_eff"].mean()
    avg_pace = (h_log["poss_est"].mean() + a_log["poss_est"].mean()) / 2

    home_score = avg_pace * ((h_off + a_def) / 2) / 100 + HCA
    away_score = avg_pace * ((a_off + h_def) / 2) / 100

    return {
        "home_score": int(round(home_score)),
        "away_score": int(round(away_score)),
        "reasoning": (
            f"pace={avg_pace:.0f}, h_off={h_off:.0f}, h_def={h_def:.0f}, "
            f"a_off={a_off:.0f}, a_def={a_def:.0f}, +HCA"
        ),
    }


if __name__ == "__main__":
    eval_set = pd.read_csv("data/eval_set.csv")
    all_games = pd.read_csv("data/all_games.csv")

    print("=== Baseline: avg points last 5 games ===")
    metrics, df = evaluate(baseline_avg_last5, eval_set, all_games)
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
