"""Experiment tracker. Each run appends to results.json and saves predictions CSV."""
import json
import os
import time
import pandas as pd
from harness import evaluate, baseline_avg_last5

RESULTS_FILE = "results/results.json"


def load_results():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            return json.load(f)
    return []


def save_results(results):
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)


def run_experiment(name, predict_fn, eval_set, all_games, notes="", verbose=False):
    print(f"\n=== Running: {name} ===")
    t0 = time.time()
    metrics, df = evaluate(predict_fn, eval_set, all_games, verbose=verbose)
    elapsed = time.time() - t0

    safe_name = name.replace(" ", "_").replace("/", "_")
    df.to_csv(f"results/preds_{safe_name}.csv", index=False)

    entry = {
        "name": name,
        "notes": notes,
        "elapsed_sec": round(elapsed, 1),
        **metrics,
    }
    # Round floats for cleanliness
    for k, v in entry.items():
        if isinstance(v, float):
            entry[k] = round(v, 3)

    results = load_results()
    results.append(entry)
    save_results(results)

    print(f"  elapsed: {elapsed:.1f}s")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")
    return entry


def print_table():
    results = load_results()
    if not results:
        print("No results yet")
        return
    df = pd.DataFrame(results)
    cols = ["name", "n", "mae_home", "mae_away", "mae_margin", "rmse_margin", "winner_acc", "elapsed_sec", "notes"]
    cols = [c for c in cols if c in df.columns]
    print("\n=== ALL RESULTS ===")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    eval_set = pd.read_csv("data/eval_set.csv")
    all_games = pd.read_csv("data/all_games.csv")

    # Reset results for clean run
    save_results([])

    from llm_predict import llm_no_tools, llm_with_tools

    # 1. Heuristic baseline
    run_experiment(
        "baseline_avg_last5",
        baseline_avg_last5,
        eval_set, all_games,
        notes="predicts each team's avg score over their last 5 games",
    )

    # 2. LLM no tools
    run_experiment(
        "haiku-4-5_no_tools",
        lambda *a: llm_no_tools(*a, model="claude-haiku-4-5"),
        eval_set, all_games,
        notes="just team names + date, no tools, uses general knowledge",
    )

    # 3. LLM with 1 tool (recent games only)
    run_experiment(
        "haiku-4-5_with_recent_games",
        lambda *a: llm_with_tools(*a, model="claude-haiku-4-5"),
        eval_set, all_games,
        notes="1 tool: get_team_recent_games",
    )

    print_table()
