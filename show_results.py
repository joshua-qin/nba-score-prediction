"""Pretty print results.json — sorted, grouped, with best-of highlights."""
import json

with open("results/results.json") as f:
    results = json.load(f)


def fmt_row(r, best_winner, best_margin):
    name = r["name"]
    n = r["n"]
    margin = r["mae_margin"]
    winner = r["winner_acc"]
    elapsed = r.get("elapsed_sec", 0)
    notes = r.get("notes", "")[:60]
    margin_marker = " ← best margin" if abs(margin - best_margin) < 0.01 else ""
    winner_marker = " ← best winner" if abs(winner - best_winner) < 0.01 else ""
    return f"| {name:30s} | {n:3d} | {margin:6.2f} | {winner:.1%} | {elapsed:6.0f}s | {notes}{margin_marker}{winner_marker}"


def categorize(name):
    if name.startswith("baseline"):
        return "0_baseline"
    if "no_tools" in name:
        return "1_no_tools"
    if name.startswith("haiku"):
        return "2_haiku_tools"
    if name.startswith("sonnet"):
        return "3_sonnet_tools"
    if name.startswith("gpt"):
        return "4_gpt"
    return "5_other"


# Compute best
best_winner = max(r["winner_acc"] for r in results)
best_margin = min(r["mae_margin"] for r in results)

print("=" * 110)
print("  ALL RESULTS — sorted by category, then by winner_acc desc")
print("=" * 110)
print(f"| {'name':30s} | {'n':3s} | {'margin':6s} | {'winner':6s} | {'elapsed':7s} | notes")
print("|" + "-" * 32 + "|" + "-" * 5 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 9 + "|" + "-" * 30)

# Group + sort
results_sorted = sorted(results, key=lambda r: (categorize(r["name"]), -r["winner_acc"], r["mae_margin"]))

current_cat = None
for r in results_sorted:
    cat = categorize(r["name"])
    if cat != current_cat:
        cat_label = {
            "0_baseline": "BASELINES",
            "1_no_tools": "NO TOOLS (across models)",
            "2_haiku_tools": "HAIKU + TOOLS (iteration story)",
            "3_sonnet_tools": "SONNET + TOOLS",
            "4_gpt": "GPT",
        }.get(cat, cat)
        print(f"\n--- {cat_label} ---")
        current_cat = cat
    print(fmt_row(r, best_winner, best_margin))

print()
print("=" * 110)
print("  HEADLINE RANKING — top by winner accuracy")
print("=" * 110)
top_by_winner = sorted(results, key=lambda r: (-r["winner_acc"], r["mae_margin"]))[:6]
for i, r in enumerate(top_by_winner, 1):
    is_baseline = "(baseline)" if r["name"].startswith("baseline") else ""
    print(f"  {i}. {r['name']:30s} | margin {r['mae_margin']:5.2f} | winner {r['winner_acc']:.1%} {is_baseline}")

print()
print("=" * 110)
print("  TOP BY MARGIN MAE (score-quality)")
print("=" * 110)
top_by_margin = sorted(results, key=lambda r: r["mae_margin"])[:6]
for i, r in enumerate(top_by_margin, 1):
    is_baseline = "(baseline)" if r["name"].startswith("baseline") else ""
    print(f"  {i}. {r['name']:30s} | margin {r['mae_margin']:5.2f} | winner {r['winner_acc']:.1%} {is_baseline}")

print()
print("=" * 110)
print("  KEY COMPARISONS")
print("=" * 110)


def find(name):
    for r in results:
        if r["name"] == name:
            return r
    return None


pairs = [
    ("haiku_max_5tools", "haiku_best", "Tool descriptions matter (loose vs forced workflow)"),
    ("haiku_best", "haiku_best_vegas", "Adding Vegas to agent — helped or hurt?"),
    ("haiku-4-5_no_tools", "sonnet_no_tools", "Model size at the no-tools floor"),
    ("baseline_vegas", "haiku_best", "Our agent vs real Vegas closing line"),
    ("haiku_best", "sonnet_best_vegas", "Smaller model + best prompt vs bigger model + vegas tool"),
]

for a, b, label in pairs:
    ra, rb = find(a), find(b)
    if ra and rb:
        margin_delta = rb["mae_margin"] - ra["mae_margin"]
        winner_delta = rb["winner_acc"] - ra["winner_acc"]
        print(f"  {label}")
        print(f"    {a:30s} → margin {ra['mae_margin']:5.2f}, winner {ra['winner_acc']:.1%}")
        print(f"    {b:30s} → margin {rb['mae_margin']:5.2f}, winner {rb['winner_acc']:.1%}")
        print(f"    Δ margin: {margin_delta:+.2f}   Δ winner: {winner_delta:+.1%}")
        print()
