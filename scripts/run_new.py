import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Run the two new methods: pace-efficiency baseline + haiku with max toolset."""
import pandas as pd
from experiments import run_experiment, print_table
from harness import baseline_always_home, baseline_pace_efficiency
from llm_predict import llm_with_tools, reset_trace

eval_set = pd.read_csv("data/eval_set.csv")
all_games = pd.read_csv("data/all_games.csv")

# Always-home baseline (instant)
run_experiment(
    "baseline_always_home",
    baseline_always_home,
    eval_set, all_games,
    notes="constant 110-105 home win; tests home court advantage as a flat prior",
)

# Haiku with the MAX toolset (5 tools: recent_rich, h2h, season, playoff_series, recent_form)
reset_trace()
run_experiment(
    "haiku_max_5tools",
    lambda *a: llm_with_tools(*a, model="claude-haiku-4-5", toolset="max",
                              trace_log_path="results/trace_haiku_max.txt"),
    eval_set, all_games,
    notes="5 tools: rich recent + h2h + season + playoff_series + recent_form",
)

print_table()