"""GPT predictors mirroring llm_predict.py for OpenAI models."""
import json
from openai import OpenAI

# Reuse all the same tool implementations
from llm_predict import (
    PREDICT_TOOL, GET_RECENT_GAMES_TOOL, GET_H2H_TOOL, GET_SEASON_RECORD_TOOL,
    GET_PLAYOFF_SERIES_TOOL, GET_RECENT_FORM_TOOL, GET_VEGAS_LINE_TOOL,
    SYSTEM_PROMPT_BEST, SYSTEM_PROMPT_BEST_VEGAS, USER_PROMPT_BEST,
    get_team_recent_games_rich, get_head_to_head, get_team_season_record,
    get_playoff_series_status, get_recent_form, get_vegas_line,
)

client = OpenAI()


def _to_openai_tool(t):
    """Convert Anthropic tool definition to OpenAI function tool format."""
    return {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": t["input_schema"],
        },
    }


def _openai_toolset(toolset):
    from llm_predict import TOOLSETS
    return [_to_openai_tool(t) for t in TOOLSETS[toolset]]


def _create_kwargs(model, **extra):
    """Use max_completion_tokens for gpt-5 family, max_tokens for older."""
    kw = dict(model=model)
    if "gpt-5" in model.lower() or model.startswith("o"):
        kw["max_completion_tokens"] = extra.pop("max_tokens", 4000)
    else:
        kw["max_tokens"] = extra.pop("max_tokens", 4000)
    kw.update(extra)
    return kw


def gpt_no_tools(home_team, away_team, date, history, model="gpt-4o-mini"):
    user = f"""Predict the final score of this NBA playoff game on {date}:
Away: {away_team}
Home: {home_team}

Submit your prediction with brief reasoning."""
    kw = _create_kwargs(
        model=model,
        max_tokens=600,
        tools=[_to_openai_tool(PREDICT_TOOL)],
        tool_choice={"type": "function", "function": {"name": "submit_prediction"}},
        messages=[{"role": "user", "content": user}],
    )
    resp = client.chat.completions.create(**kw)
    msg = resp.choices[0].message
    if msg.tool_calls:
        return json.loads(msg.tool_calls[0].function.arguments)
    raise RuntimeError("Model didn't call submit_prediction")


def gpt_with_tools(home_team, away_team, date, history, model="gpt-4o-mini",
                   toolset="best_vegas", max_turns=8, trace_log_path=None):
    eval_date = date

    if toolset == "best":
        system = SYSTEM_PROMPT_BEST
    elif toolset == "best_vegas":
        system = SYSTEM_PROMPT_BEST_VEGAS
    else:
        system = "You are an NBA score predictor. Use tools then submit a prediction."

    user = USER_PROMPT_BEST.format(home_team=home_team, away_team=away_team, date=date)
    tools = _openai_toolset(toolset)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    trace_lines = []
    if trace_log_path:
        trace_lines.append(f"=== TRACE ({home_team} vs {away_team} on {date}, model={model}, toolset={toolset}) ===")
        trace_lines.append(f"SYSTEM: {system[:300]}...")
        trace_lines.append(f"USER: {user}")

    for turn in range(max_turns):
        kw = _create_kwargs(
            model=model,
            max_tokens=4000,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        resp = client.chat.completions.create(**kw)
        msg = resp.choices[0].message
        # Append assistant message preserving tool calls
        assistant_msg = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_msg)

        if trace_log_path:
            if msg.content:
                trace_lines.append(f"\n[turn {turn+1} text] {msg.content[:200]}")
            for tc in (msg.tool_calls or []):
                trace_lines.append(f"[turn {turn+1} tool_use] {tc.function.name}({tc.function.arguments[:200]})")

        # Check for submit_prediction
        if msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.function.name == "submit_prediction":
                    pred = json.loads(tc.function.arguments)
                    if trace_log_path:
                        trace_lines.append(f"\n=== FINAL: {pred} ===")
                        with open(trace_log_path, "w") as f:
                            f.write("\n".join(trace_lines))
                    return pred

        # Process other tool calls
        if not msg.tool_calls:
            break

        for tc in msg.tool_calls:
            if tc.function.name == "submit_prediction":
                continue
            args = json.loads(tc.function.arguments)
            if tc.function.name == "get_team_recent_games":
                result = get_team_recent_games_rich(args["team"], eval_date, n=min(args.get("n", 5), 15))
            elif tc.function.name in ("get_head_to_head", "get_head_to_head_regular_season"):
                result = get_head_to_head(args["team_a"], args["team_b"], eval_date)
            elif tc.function.name == "get_team_season_record":
                result = get_team_season_record(args["team"], eval_date)
            elif tc.function.name == "get_playoff_series_status":
                result = get_playoff_series_status(args["team_a"], args["team_b"], eval_date)
            elif tc.function.name == "get_recent_form":
                result = get_recent_form(args["team"], eval_date)
            elif tc.function.name == "get_vegas_line":
                result = get_vegas_line(args["home_team"], args["away_team"], args.get("date", eval_date))
            else:
                result = {"error": f"unknown tool {tc.function.name}"}
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result),
            })

    if trace_log_path:
        with open(trace_log_path, "w") as f:
            f.write("\n".join(trace_lines))
    return {"home_score": 110, "away_score": 110, "reasoning": "fallback - agent loop exhausted"}
