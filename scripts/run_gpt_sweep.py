import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""GPT sweep using GPT-5 family."""
import pandas as pd
from experiments import run_experiment
from gpt_predict import gpt_no_tools, gpt_with_tools

eval_set = pd.read_csv("data/eval_set.csv")
all_games = pd.read_csv("data/all_games.csv")

print("\n*** GPT-5-MINI NO TOOLS ***\n", flush=True)
run_experiment(
    "gpt5mini_no_tools",
    lambda *a: gpt_no_tools(*a, model="gpt-5-mini"),
    eval_set, all_games,
    notes="gpt-5-mini, no tools - tests raw model knowledge (parallel to haiku no_tools)",
)

print("\n*** GPT-5 BEST_VEGAS ***\n", flush=True)
run_experiment(
    "gpt5_best_vegas",
    lambda *a: gpt_with_tools(*a, model="gpt-5", toolset="best_vegas",
                              trace_log_path="results/trace_gpt5_best_vegas.txt"),
    eval_set, all_games,
    notes="gpt-5 with best_vegas toolset (parallel to sonnet best_vegas)",
)
