import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Run the LLM with the richer 3-tool toolset."""
import pandas as pd
from experiments import run_experiment, print_table
from llm_predict import llm_with_tools, reset_trace

eval_set = pd.read_csv("data/eval_set.csv")
all_games = pd.read_csv("data/all_games.csv")

reset_trace()

run_experiment(
    "haiku_richer_3tools",
    lambda *a: llm_with_tools(*a, model="claude-haiku-4-5", toolset="all",
                              trace_log_path="results/trace_haiku_richer.txt"),
    eval_set, all_games,
    notes="3 tools (recent_rich, h2h, season_record); rich box-score stats inc. eff, pace, rest, b2b",
)

print_table()
