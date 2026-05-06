import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Run the BEST haiku config: forced playoff_series workflow + tightened tool descriptions."""
import pandas as pd
from experiments import run_experiment, print_table
from llm_predict import llm_with_tools, reset_trace

eval_set = pd.read_csv("data/eval_set.csv")
all_games = pd.read_csv("data/all_games.csv")

reset_trace()
run_experiment(
    "haiku_best",
    lambda *a: llm_with_tools(*a, model="claude-haiku-4-5", toolset="best",
                              trace_log_path="results/trace_haiku_best.txt"),
    eval_set, all_games,
    notes="Forced workflow: playoff_series first, then season/recent_form/recent_games. h2h is regular-season-only.",
)

print_table()
