import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Sonnet sweep: no_tools, best_vegas, best_vegas + extended thinking."""
import pandas as pd
from experiments import run_experiment, print_table
from llm_predict import llm_with_tools, llm_no_tools, reset_trace

eval_set = pd.read_csv("data/eval_set.csv")
all_games = pd.read_csv("data/all_games.csv")

print("\n*** SONNET NO TOOLS ***\n", flush=True)
run_experiment(
    "sonnet_no_tools",
    lambda *a: llm_no_tools(*a, model="claude-sonnet-4-6"),
    eval_set, all_games,
    notes="claude-sonnet-4-6, no tools - tests raw model knowledge",
)

print("\n*** SONNET BEST_VEGAS ***\n", flush=True)
reset_trace()
run_experiment(
    "sonnet_best_vegas",
    lambda *a: llm_with_tools(*a, model="claude-sonnet-4-6", toolset="best_vegas",
                              trace_log_path="results/trace_sonnet_best_vegas.txt"),
    eval_set, all_games,
    notes="claude-sonnet-4-6 with best_vegas toolset",
)

print("\n*** SONNET BEST_VEGAS + EXTENDED THINKING ***\n", flush=True)
reset_trace()
run_experiment(
    "sonnet_best_vegas_thinking",
    lambda *a: llm_with_tools(*a, model="claude-sonnet-4-6", toolset="best_vegas",
                              thinking_budget=2000,
                              trace_log_path="results/trace_sonnet_thinking.txt"),
    eval_set, all_games,
    notes="claude-sonnet-4-6 with best_vegas + 2000-token extended thinking budget",
)

print_table()
