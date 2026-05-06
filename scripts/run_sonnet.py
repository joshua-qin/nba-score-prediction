import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Sweep sonnet with the best toolset; also try extended thinking."""
import pandas as pd
from experiments import run_experiment, print_table
from llm_predict import llm_with_tools, reset_trace

eval_set = pd.read_csv("data/eval_set.csv")
all_games = pd.read_csv("data/all_games.csv")

# Sonnet, best toolset, no extended thinking
reset_trace()
run_experiment(
    "sonnet_best",
    lambda *a: llm_with_tools(*a, model="claude-sonnet-4-6", toolset="best",
                              trace_log_path="results/trace_sonnet_best.txt"),
    eval_set, all_games,
    notes="claude-sonnet-4-6 with best toolset (forced playoff_series workflow)",
)

# Sonnet with extended thinking
reset_trace()
run_experiment(
    "sonnet_best_thinking",
    lambda *a: llm_with_tools(*a, model="claude-sonnet-4-6", toolset="best",
                              thinking_budget=2000,
                              trace_log_path="results/trace_sonnet_thinking.txt"),
    eval_set, all_games,
    notes="claude-sonnet-4-6 with extended thinking (2000 token budget)",
)

print_table()
