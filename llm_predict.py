"""LLM predictors with extensible tool set."""
import json
import pandas as pd
from anthropic import Anthropic

client = Anthropic()

# Load team game log once at module level (richer than all_games)
TEAM_LOG = pd.read_csv("data/team_game_log.csv")

# ===== Tools =====

PREDICT_TOOL = {
    "name": "submit_prediction",
    "description": "Submit your final NBA score prediction. Call exactly once when ready.",
    "input_schema": {
        "type": "object",
        "properties": {
            "home_score": {"type": "integer"},
            "away_score": {"type": "integer"},
            "reasoning": {"type": "string"},
        },
        "required": ["home_score", "away_score", "reasoning"],
    },
}

GET_RECENT_GAMES_TOOL = {
    "name": "get_team_recent_games",
    "description": (
        "Get the most recent N games for a team with rich box-score stats: "
        "score, opp score, FG%/3P%/FT%, REB/AST/TOV, off/def efficiency (per 100 poss), "
        "pace estimate, rest days, back-to-back flag, home/away."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "team": {"type": "string", "description": "Team abbreviation, e.g. 'LAL', 'BOS'"},
            "n": {"type": "integer", "description": "Number of recent games (default 5, max 15)"},
        },
        "required": ["team"],
    },
}

GET_H2H_TOOL = {
    "name": "get_head_to_head_regular_season",
    "description": (
        "Get REGULAR-SEASON-ONLY games between two teams this season. "
        "Use this for general matchup history. For active playoff series, call "
        "get_playoff_series_status instead — it's more focused."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "team_a": {"type": "string"},
            "team_b": {"type": "string"},
        },
        "required": ["team_a", "team_b"],
    },
}

GET_SEASON_RECORD_TOOL = {
    "name": "get_team_season_record",
    "description": (
        "Get a team's season summary: W-L record, avg points scored/allowed, "
        "avg pace, avg off/def efficiency, home and away splits."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"team": {"type": "string"}},
        "required": ["team"],
    },
}

GET_PLAYOFF_SERIES_TOOL = {
    "name": "get_playoff_series_status",
    "description": (
        "STRONGLY RECOMMENDED FIRST CALL. Returns the current playoff series record "
        "between two teams this season (e.g. 'team_a leads 2-1') with all completed "
        "games' scores and dates. This is the most important context for playoff games — "
        "series state heavily influences team motivation, rotations, and home-court "
        "rotation. Returns null only if these teams have no playoff history."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "team_a": {"type": "string"},
            "team_b": {"type": "string"},
        },
        "required": ["team_a", "team_b"],
    },
}

GET_RECENT_FORM_TOOL = {
    "name": "get_recent_form",
    "description": (
        "Get a team's recent form summary: last 10 games W-L, scoring trend "
        "(avg in last 5 vs last 10), and current win/loss streak."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"team": {"type": "string"}},
        "required": ["team"],
    },
}

GET_VEGAS_LINE_TOOL = {
    "name": "get_vegas_line",
    "description": (
        "Get the closing Vegas line for this specific game: home_spread (negative = home favored), "
        "total (over/under), and Vegas-implied home_score and away_score. "
        "Vegas is the market consensus and well-calibrated; treat it as a strong prior. "
        "You may disagree if you have a specific data-backed reason."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "home_team": {"type": "string"},
            "away_team": {"type": "string"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
        },
        "required": ["home_team", "away_team", "date"],
    },
}


def _team_log(team, history_dates):
    """Return team's log filtered to dates strictly before the eval game date."""
    return TEAM_LOG[
        (TEAM_LOG["team_abbreviation"] == team) & (TEAM_LOG["game_date"] < history_dates)
    ].sort_values("game_date")


def get_team_recent_games_rich(team, eval_date, n=5):
    """Return last N games with rich stats."""
    log = _team_log(team, eval_date).tail(n)
    out = []
    for _, g in log.iterrows():
        out.append({
            "date": g["game_date"],
            "opp": g["opp_abbr"],
            "home_or_away": "home" if g["is_home"] else "away",
            "result": g["wl"],
            "team_score": int(g["pts"]),
            "opp_score": int(g["opp_pts"]),
            "margin": int(g["margin"]),
            "fg_pct": round(g["fg_pct"], 3),
            "fg3_pct": round(g["fg3_pct"], 3),
            "ft_pct": round(g["ft_pct"], 3),
            "reb": int(g["reb"]),
            "ast": int(g["ast"]),
            "tov": int(g["tov"]),
            "off_eff_per100": round(g["off_eff"], 1),
            "def_eff_per100": round(g["def_eff"], 1),
            "pace_estimate": round(g["poss_est"], 1),
            "rest_days": None if pd.isna(g["rest_days"]) else int(g["rest_days"]),
            "b2b": bool(g["b2b"]),
        })
    return out


def get_head_to_head(team_a, team_b, eval_date, regular_season_only=True):
    log = TEAM_LOG[
        (TEAM_LOG["team_abbreviation"] == team_a)
        & (TEAM_LOG["opp_abbr"] == team_b)
        & (TEAM_LOG["game_date"] < eval_date)
    ].copy()
    if regular_season_only:
        log = log[log["game_id"].astype(str).str.zfill(10).str.startswith("0022")]
    log = log.sort_values("game_date")
    out = []
    for _, g in log.iterrows():
        out.append({
            "date": g["game_date"],
            "home": team_a if g["is_home"] else team_b,
            "away": team_b if g["is_home"] else team_a,
            f"{team_a}_score": int(g["pts"]),
            f"{team_b}_score": int(g["opp_pts"]),
            f"{team_a}_won": g["wl"] == "W",
        })
    return out


def get_playoff_series_status(team_a, team_b, eval_date):
    """Return playoff series record between two teams this season."""
    # Filter to playoff games (game_id starting with 0042) between these two teams, before date
    log = TEAM_LOG[
        (TEAM_LOG["team_abbreviation"] == team_a)
        & (TEAM_LOG["opp_abbr"] == team_b)
        & (TEAM_LOG["game_date"] < eval_date)
        & (TEAM_LOG["game_id"].astype(str).str.zfill(10).str.startswith("0042"))
    ].sort_values("game_date")
    if len(log) == 0:
        return None
    a_wins = int((log["wl"] == "W").sum())
    b_wins = int((log["wl"] == "L").sum())
    games = []
    for _, g in log.iterrows():
        games.append({
            "date": g["game_date"],
            "home": team_a if g["is_home"] else team_b,
            "away": team_b if g["is_home"] else team_a,
            f"{team_a}_score": int(g["pts"]),
            f"{team_b}_score": int(g["opp_pts"]),
            "winner": team_a if g["wl"] == "W" else team_b,
        })
    if a_wins > b_wins:
        leader = f"{team_a} leads {a_wins}-{b_wins}"
    elif b_wins > a_wins:
        leader = f"{team_b} leads {b_wins}-{a_wins}"
    else:
        leader = f"series tied {a_wins}-{b_wins}"
    return {
        "in_playoff_series": True,
        "series_status": leader,
        f"{team_a}_wins": a_wins,
        f"{team_b}_wins": b_wins,
        "games_played": len(log),
        "games": games,
    }


def get_vegas_line(home_team, away_team, date):
    import pandas as pd
    vegas = pd.read_csv("data/vegas_lines.csv")
    row = vegas[
        (vegas["date"] == date)
        & (vegas["home_team"] == home_team)
        & (vegas["away_team"] == away_team)
    ]
    if len(row) == 0:
        return {"available": False, "note": "No Vegas line available for this game."}
    r = row.iloc[0]
    return {
        "available": True,
        "home_team": home_team,
        "away_team": away_team,
        "home_spread": float(r["home_spread"]),
        "total_over_under": float(r["total"]),
        "vegas_implied_home_score": float(r["vegas_home_score"]),
        "vegas_implied_away_score": float(r["vegas_away_score"]),
        "interpretation": (
            f"home_spread {r['home_spread']:+.1f} means "
            + (f"{home_team} (home) favored by {-r['home_spread']:.1f}"
               if r['home_spread'] < 0 else f"{away_team} (away) favored by {r['home_spread']:.1f}")
        ),
    }


def get_recent_form(team, eval_date):
    """Recent form: last 10 W-L, scoring trend, streak."""
    log = _team_log(team, eval_date)
    last10 = log.tail(10)
    last5 = log.tail(5)
    if len(last10) == 0:
        return {"team": team, "no_data": True}
    # Streak: consecutive same-result from the end
    results = log["wl"].tolist()
    streak_kind = results[-1] if results else None
    streak_len = 0
    for r in reversed(results):
        if r == streak_kind:
            streak_len += 1
        else:
            break
    return {
        "team": team,
        "last_10_record": f"{int((last10['wl']=='W').sum())}-{int((last10['wl']=='L').sum())}",
        "avg_pts_last_10": round(last10["pts"].mean(), 1),
        "avg_pts_last_5": round(last5["pts"].mean(), 1),
        "avg_opp_pts_last_10": round(last10["opp_pts"].mean(), 1),
        "avg_opp_pts_last_5": round(last5["opp_pts"].mean(), 1),
        "streak": f"{streak_len}{streak_kind}",
        "trend_last5_vs_last10_margin": round(
            (last5["pts"] - last5["opp_pts"]).mean() - (last10["pts"] - last10["opp_pts"]).mean(), 1
        ),
    }


def get_team_season_record(team, eval_date):
    log = _team_log(team, eval_date)
    if len(log) == 0:
        return {"team": team, "games_played": 0}
    home = log[log["is_home"]]
    away = log[~log["is_home"]]
    return {
        "team": team,
        "wins": int((log["wl"] == "W").sum()),
        "losses": int((log["wl"] == "L").sum()),
        "games_played": len(log),
        "avg_points_scored": round(log["pts"].mean(), 1),
        "avg_points_allowed": round(log["opp_pts"].mean(), 1),
        "avg_pace": round(log["poss_est"].mean(), 1),
        "avg_off_eff": round(log["off_eff"].mean(), 1),
        "avg_def_eff": round(log["def_eff"].mean(), 1),
        "home_record": f"{int((home['wl']=='W').sum())}-{int((home['wl']=='L').sum())}",
        "away_record": f"{int((away['wl']=='W').sum())}-{int((away['wl']=='L').sum())}",
    }


# ===== Predictors =====

def llm_no_tools(home_team, away_team, date, history, model="claude-haiku-4-5"):
    prompt = f"""Predict the final score of this NBA game on {date}:
Away: {away_team}
Home: {home_team}

Submit your prediction with brief reasoning."""
    resp = client.messages.create(
        model=model,
        max_tokens=400,
        tools=[PREDICT_TOOL],
        tool_choice={"type": "tool", "name": "submit_prediction"},
        messages=[{"role": "user", "content": prompt}],
    )
    for block in resp.content:
        if block.type == "tool_use":
            return block.input
    raise RuntimeError("Model didn't call submit_prediction")


TOOLSETS = {
    "recent_only": [GET_RECENT_GAMES_TOOL, PREDICT_TOOL],
    "recent_h2h": [GET_RECENT_GAMES_TOOL, GET_H2H_TOOL, PREDICT_TOOL],
    "all": [GET_RECENT_GAMES_TOOL, GET_H2H_TOOL, GET_SEASON_RECORD_TOOL, PREDICT_TOOL],
    "max": [GET_RECENT_GAMES_TOOL, GET_H2H_TOOL, GET_SEASON_RECORD_TOOL,
            GET_PLAYOFF_SERIES_TOOL, GET_RECENT_FORM_TOOL, PREDICT_TOOL],
    # "best" puts playoff_series first in the tool list and removes overlap
    "best": [GET_PLAYOFF_SERIES_TOOL, GET_SEASON_RECORD_TOOL, GET_RECENT_FORM_TOOL,
             GET_RECENT_GAMES_TOOL, GET_H2H_TOOL, PREDICT_TOOL],
    # "best_vegas" adds the Vegas line tool as a strong calibrated prior
    "best_vegas": [GET_VEGAS_LINE_TOOL, GET_PLAYOFF_SERIES_TOOL, GET_SEASON_RECORD_TOOL,
                   GET_RECENT_FORM_TOOL, GET_RECENT_GAMES_TOOL, GET_H2H_TOOL, PREDICT_TOOL],
}


SYSTEM_PROMPT_BEST = """You are an NBA score predictor for the 2025-26 season. \
ALL games you are predicting are PLAYOFF games (not regular season).

REQUIRED workflow for every prediction:
1. FIRST call get_playoff_series_status(team_a, team_b) — this tells you the series record \
and prior playoff matchups. This is the single most important signal for playoff games.
2. Then call get_team_season_record on each team to anchor on regular-season strength.
3. Then call get_recent_form on each team to see who's hot coming in.
4. Optionally call get_team_recent_games for box-score detail (off/def efficiency, pace, rest, b2b).
5. Use get_head_to_head_regular_season ONLY if you need pre-playoff matchup data.
6. Submit submit_prediction with concrete home_score and away_score.

Predictive priorities (in order):
- Playoff series state (who's winning the series, motivation, urgency)
- Home-court advantage (~2-3 points typical)
- Team strength differential (off_eff - def_eff)
- Recent form / streaks
- Pace (affects total points)
- Rest days / back-to-back

Be DECISIVE in your score prediction. Avoid hedging at 110-110 — use the data to commit to \
a real margin and total. Realistic NBA playoff totals are 200-225 points; margins are typically \
5-15 points.
"""

SYSTEM_PROMPT_BEST_VEGAS = """You are an NBA score predictor for the 2025-26 season. \
ALL games you are predicting are PLAYOFF games.

REQUIRED workflow:
1. FIRST call get_vegas_line — Vegas closing lines are the market consensus and well-calibrated. \
Use them as a strong prior for both margin (home_spread) and total points.
2. Call get_playoff_series_status(team_a, team_b) — for series state and recent series matchups.
3. Call get_team_season_record on each team for strength anchors.
4. Optionally call get_recent_form and get_team_recent_games for momentum/box-score detail.
5. Submit submit_prediction.

How to combine Vegas with your own analysis:
- Default to Vegas's implied scores unless you have a specific data-backed reason to deviate.
- Reasons you might deviate: very fresh injury news, unusual rest patterns, series momentum \
that Vegas underweights.
- When you do deviate, stay within ~5 points of Vegas — large disagreements rarely beat the market.
- Don't blindly copy Vegas: think through whether you agree, then commit.

Be decisive. NBA playoff totals are typically 200-225; margins typically 5-15.
"""

USER_PROMPT_BEST = """Predict the final score of {away_team} (away) @ {home_team} (home) on \
{date}. This is a 2025-26 NBA playoff game. Use tools per the required workflow, then submit \
your prediction."""


# Capture the first call's full conversation for transparency
_FIRST_TRACE = {"captured": False}


def llm_with_tools(home_team, away_team, date, history,
                   model="claude-haiku-4-5", toolset="all", max_turns=8, thinking_budget=None,
                   trace_log_path=None):
    eval_date = date  # all _team_log lookups will exclude this date

    if toolset == "best":
        system = SYSTEM_PROMPT_BEST
        user = USER_PROMPT_BEST.format(home_team=home_team, away_team=away_team, date=date)
    elif toolset == "best_vegas":
        system = SYSTEM_PROMPT_BEST_VEGAS
        user = USER_PROMPT_BEST.format(home_team=home_team, away_team=away_team, date=date)
    else:
        system = (
            "You are an NBA score predictor for the 2025-26 season. "
            "Many of these are playoff games — head-to-head this season matters most. "
            "You have access to box-score-rich tools: recent games (with eff, pace, rest), "
            "head-to-head, and season records. "
            "Use 2-4 tool calls efficiently, then submit a precise score prediction. "
            "Account for: recent form, head-to-head, home court advantage, rest/b2b, season strength."
        )
        user = (
            f"Predict {away_team} (away) @ {home_team} (home) on {date}. "
            f"Use the tools to research the matchup, then submit your prediction."
        )

    messages = [{"role": "user", "content": user}]
    tools = TOOLSETS[toolset]

    capture_this = trace_log_path and not _FIRST_TRACE["captured"]
    if capture_this:
        _FIRST_TRACE["captured"] = True

    create_kwargs = dict(
        model=model,
        max_tokens=4000 if not thinking_budget else 8000,
        system=system,
        tools=tools,
    )
    if thinking_budget:
        create_kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}

    trace_lines = []
    if capture_this:
        trace_lines.append(f"=== EXAMPLE TRACE ({home_team} vs {away_team} on {date}, model={model}, toolset={toolset}) ===\n")
        trace_lines.append(f"SYSTEM:\n{system}\n")
        trace_lines.append(f"USER:\n{user}\n")

    for turn in range(max_turns):
        resp = client.messages.create(messages=messages, **create_kwargs)
        messages.append({"role": "assistant", "content": resp.content})

        if capture_this:
            trace_lines.append(f"\n--- TURN {turn+1} ASSISTANT ---")
            for block in resp.content:
                if block.type == "text":
                    trace_lines.append(f"[text] {block.text}")
                elif block.type == "thinking":
                    trace_lines.append(f"[thinking] {block.thinking[:500]}...")
                elif block.type == "tool_use":
                    trace_lines.append(f"[tool_use] {block.name}({json.dumps(block.input)})")

        for block in resp.content:
            if block.type == "tool_use" and block.name == "submit_prediction":
                if capture_this:
                    trace_lines.append(f"\n=== FINAL PREDICTION: {json.dumps(block.input)} ===\n")
                    with open(trace_log_path, "w") as f:
                        f.write("\n".join(trace_lines))
                return block.input

        tool_results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            if block.name == "get_team_recent_games":
                team = block.input["team"]
                n = min(int(block.input.get("n", 5)), 15)
                result = get_team_recent_games_rich(team, eval_date, n=n)
            elif block.name in ("get_head_to_head", "get_head_to_head_regular_season"):
                result = get_head_to_head(block.input["team_a"], block.input["team_b"], eval_date)
            elif block.name == "get_team_season_record":
                result = get_team_season_record(block.input["team"], eval_date)
            elif block.name == "get_playoff_series_status":
                result = get_playoff_series_status(block.input["team_a"], block.input["team_b"], eval_date)
            elif block.name == "get_recent_form":
                result = get_recent_form(block.input["team"], eval_date)
            elif block.name == "get_vegas_line":
                result = get_vegas_line(
                    block.input["home_team"], block.input["away_team"], block.input.get("date", eval_date)
                )
            else:
                continue
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result),
            })
            if capture_this:
                trace_lines.append(f"  -> result: {json.dumps(result)[:600]}...")

        if not tool_results:
            break
        messages.append({"role": "user", "content": tool_results})

    if capture_this:
        with open(trace_log_path, "w") as f:
            f.write("\n".join(trace_lines))
    return {"home_score": 110, "away_score": 110, "reasoning": "fallback - agent loop exhausted"}


def reset_trace():
    _FIRST_TRACE["captured"] = False
