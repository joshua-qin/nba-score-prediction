import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Haiku with vegas tool added."""
import pandas as pd
from experiments import run_experiment, print_table
from llm_predict import llm_with_tools, reset_trace

eval_set = pd.read_csv("data/eval_set.csv")
all_games = pd.read_csv("data/all_games.csv")

reset_trace()
run_experiment(
    "haiku_best_vegas",
    lambda *a: llm_with_tools(*a, model="claude-haiku-4-5", toolset="best_vegas",
                              trace_log_path="results/trace_haiku_best_vegas.txt"),
    eval_set, all_games,
    notes="best toolset + Vegas line tool. System prompt instructs to use Vegas as strong prior, deviate only with specific reasons.",
)

print_table()
