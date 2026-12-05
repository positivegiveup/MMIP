"""Quiz 1 - LLM AI Agent with 5 functions (ReAct).

* 5 general functions (tools.py #1-5): get_weather, convert_currency, calculator, get_local_time, search_wikipedia
* 3 tasks x 2 phrasings; every task needs >= 2 functions and the 3 tasks together use all 5
* advanced: 2 LLMs (Qwen2.5-7B / Qwen3-VL-8B, both local) x 3 prompting techniques = 6 tests
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .common import OUT_DIR, pretty, render_cards, save_fig, set_style
from .react import STYLE_LABEL, STYLES, ReActAgent, plot_trace, save_runs, strip_images
from .tools import Q1_TOOL_NAMES, call_tool, tool_table

# ----------------------------------------------------------------------------- function demo
DEMO_CALLS = [
    ("get_weather", {"city": "東京", "date": "tomorrow"},
     "查城市某天天氣預報（天氣、高低溫、降雨機率）→ 旅遊 / 出門決策"),
    ("convert_currency", {"amount": 30000, "from_currency": "TWD", "to_currency": "JPY"},
     "即時匯率換算 → 旅費預算"),
    ("calculator", {"expression": "round(634 / 508, 3)"},
     "安全計算（AST，不用 eval）→ 讓 LLM 不必心算，避免算錯"),
    ("get_local_time", {"city": "倫敦"},
     "城市目前時間與 UTC 偏移 → 時差、開會/通話時間安排"),
    ("search_wikipedia", {"query": "東京晴空塔"},
     "維基百科搜尋 + 條目導言 → 補足模型知識、提供可引用來源"),
]


def demo_functions(show: bool = True):
    """Call each of the 5 functions directly, print + render the returns (the "screenshot")."""
    rows, cards = [], []
    for name, args, purpose in DEMO_CALLS:
        res, info = call_tool(name, args)
        print(f"■ {name}({json.dumps(args, ensure_ascii=False)})  [{info['latency']:.2f}s]\n  用途：{purpose}")
        print(pretty(res), "\n")
        cards.append((f"{name}({json.dumps(args, ensure_ascii=False)})   # {purpose}", pretty(res)))
        rows.append({"function": name, "args": json.dumps(args, ensure_ascii=False), "purpose": purpose,
                     "latency_s": round(info["latency"], 2), "ok": "error" not in res})
    render_cards(cards, "Q1_function_returns", width=105, max_lines=22, cols=1, show=show)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tasks
TASKS = [
    {"id": "T1", "name": "Trip: weather + currency", "required": ["get_weather", "convert_currency"],
     "phrasings": {
         "A": "我明天要去東京出差，請幫我查東京明天的天氣，另外我帶了 30000 新台幣，換成日圓大約是多少？",
         "B": "明天飛東京～需要帶傘嗎？錢包裡有三萬台幣，到那邊大概能換多少日幣？"}},
    {"id": "T2", "name": "Time zone: local time + calculator", "required": ["get_local_time", "calculator"],
     "phrasings": {
         "A": "現在倫敦和台北的當地時間各是幾點？兩地相差幾個小時？",
         "B": "我想在台北時間晚上 9 點打電話給住在倫敦的朋友，那時倫敦是幾點？"}},
    {"id": "T3", "name": "Knowledge: Wikipedia + calculator", "required": ["search_wikipedia", "calculator"],
     "phrasings": {
         "A": "請查維基百科：東京晴空塔和台北 101 各有多高？晴空塔比台北 101 高多少公尺？是台北 101 的幾倍？",
         "B": "東京晴空塔跟台北101哪個比較高？差幾公尺、大概幾倍？"}},
]


def queries() -> List[dict]:
    return [{"qid": f"{t['id']}-{k}", "task": t["id"], "phrasing": k, "question": q, "required": t["required"]}
            for t in TASKS for k, q in t["phrasings"].items()]


def coverage_table() -> pd.DataFrame:
    """Which function each task needs (shows that the 3 tasks use all 5 functions)."""
    rows = []
    for t in TASKS:
        rows.append({"task": f"{t['id']} {t['name']}", **{f: ("✔" if f in t["required"] else "") for f in Q1_TOOL_NAMES}})
    return pd.DataFrame(rows).set_index("task")


# ----------------------------------------------------------------------------- automatic checking
def numbers_in(text: str) -> List[float]:
    """All numbers in a text; handles 145,004.5 / 14.5萬 / 1.25倍."""
    out = []
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(萬)?", text or ""):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        out.append(v * 10000 if m.group(2) else v)
    return out


def _close(nums, target, rel_tol=0.02, abs_tol=0.0):
    return any(abs(n - target) <= max(abs(target) * rel_tol, abs_tol) for n in nums)


def ground_truth() -> Dict[str, Any]:
    gt = {}
    fx, _ = call_tool("convert_currency", {"amount": 30000, "from_currency": "TWD", "to_currency": "JPY"})
    gt["T1_jpy"] = fx.get("converted")
    w, _ = call_tool("get_weather", {"city": "東京", "date": "tomorrow"})
    gt["T1_weather"] = w
    lon, _ = call_tool("get_local_time", {"city": "London"})
    tpe, _ = call_tool("get_local_time", {"city": "Taipei"})
    gt["T2_diff"] = tpe["utc_offset_hours"] - lon["utc_offset_hours"]
    gt["T2_call_hour"] = int((21 - gt["T2_diff"]) % 24)
    gt["T3_heights"] = {"skytree": 634, "taipei101": 508}
    gt["T3_diff"] = 126
    gt["T3_ratio"] = round(634 / 508, 3)
    (OUT_DIR / "q1_ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), "utf-8")
    return gt


def check_run(q: dict, res: dict, gt: dict) -> Dict[str, Any]:
    ans = res.get("final_answer") or ""
    nums = numbers_in(ans)
    used = set(res.get("actions", []))
    tool_ok = all(r in used for r in q["required"])
    detail = ""
    if q["task"] == "T1":
        # use the rate the agent actually observed (rates move), fall back to ground truth
        obs = [s.get("result", {}) for s in res["steps"] if s.get("action") == "convert_currency"]
        target = next((o.get("converted") for o in obs if isinstance(o, dict) and o.get("converted")), gt["T1_jpy"])
        money = _close(nums, target, 0.02) or _close(nums, gt["T1_jpy"], 0.03)
        w = gt["T1_weather"]
        weather = (w.get("weather", "@@") in ans) or _close(nums, w.get("precip_probability_pct", -99), 0, 0.5) \
            or _close(nums, w.get("temp_max_c", -99), 0, 0.6) or bool(re.search(r"帶傘|雨", ans))
        answer_ok = money and weather
        detail = f"money={money} weather={weather}"
    elif q["task"] == "T2":
        if q["phrasing"] == "A":
            answer_ok = bool(re.search(rf"(?<![\d.]){int(gt['T2_diff'])}(?:\.0+)?\s*(個)?\s*(小時|hours?)", ans))
        else:
            h = gt["T2_call_hour"]
            h12 = h - 12 if h > 12 else h
            no_min = r"(?!\s*(?:0?[1-9]|[1-5]\d)\s*分)(?!\s*[:：]\s*(?:0[1-9]|[1-5]\d))"     # "1 點 50 分" is wrong, "1 點" / "1 點整" ok
            pats = [rf"(?<!\d){h}\s*[:：]\s*00", rf"(?<!\d){h}\s*點{no_min}", rf"下午\s*{h12}\s*點{no_min}",
                    rf"下午\s*{'一二三四五六七八九十'[h12 - 1]}\s*點{no_min}", rf"(?<!\d){h12}\s*(PM|pm)"]
            answer_ok = any(re.search(p, ans) for p in pats)
        detail = f"diff={gt['T2_diff']}"
    else:
        has_heights = _close(nums, 634, 0, 0.5) and _close(nums, 508, 0, 0.5)
        diff = _close(nums, gt["T3_diff"], 0, 0.5)
        ratio = _close(nums, gt["T3_ratio"], 0.02)
        answer_ok = diff and ratio and (has_heights or q["phrasing"] == "B")
        detail = f"heights={has_heights} diff={diff} ratio={ratio}"
    return {"tool_ok": tool_ok, "answer_ok": bool(answer_ok), "success": bool(tool_ok and answer_ok), "check": detail}


# ----------------------------------------------------------------------------- experiments
def run_queries(llm, style: str, qs: List[dict], gt: dict, verbose: bool = False, cache=None) -> List[dict]:
    agent = ReActAgent(llm, Q1_TOOL_NAMES, style=style, verbose=verbose, max_steps=8, cache=cache)
    runs = []
    for q in qs:
        if verbose:
            print("=" * 100, f"\n[{q['qid']}] style={style} model={getattr(llm, 'label', '?')}")
        res = agent.run(q["question"])
        res.update({k: q[k] for k in ("qid", "task", "phrasing", "required")})
        res.update(check_run(q, res, gt))
        if verbose:
            print(f"→ tool_ok={res['tool_ok']} answer_ok={res['answer_ok']} ({res['check']})")
        runs.append(res)
    return runs


def runs_df(runs: List[dict]) -> pd.DataFrame:
    cols = ["model", "style", "qid", "task", "phrasing", "success", "tool_ok", "answer_ok", "n_steps", "n_actions",
            "format_errors", "invalid_actions", "tool_errors", "total_time", "llm_time", "tool_time",
            "prompt_tokens", "completion_tokens", "actions", "final_answer", "check"]
    df = pd.DataFrame([{c: r.get(c) for c in cols} for r in runs])
    df["test"] = df["model"] + " | " + df["style"].map(STYLE_LABEL)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "style"], sort=False).agg(
        success_rate=("success", "mean"), tool_ok=("tool_ok", "mean"), answer_ok=("answer_ok", "mean"),
        avg_steps=("n_steps", "mean"), avg_actions=("n_actions", "mean"), format_errors=("format_errors", "sum"),
        tool_errors=("tool_errors", "sum"), avg_time_s=("total_time", "mean"),
        avg_prompt_tokens=("prompt_tokens", "mean"), avg_completion_tokens=("completion_tokens", "mean"),
        n=("qid", "count")).reset_index()
    g["technique"] = g["style"].map(STYLE_LABEL)
    return g.round(3)


def plot_six_tests(summary: pd.DataFrame, show: bool = True):
    import matplotlib.pyplot as plt
    set_style()
    models = list(dict.fromkeys(summary["model"]))
    x = np.arange(len(STYLES))
    w = 0.38
    metrics = [("success_rate", "Success rate (tool_ok & answer_ok)"), ("avg_steps", "Avg ReAct steps"),
               ("avg_time_s", "Avg wall time per query (s)"), ("avg_prompt_tokens", "Avg prompt tokens per query")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    colors = ["#4C72B0", "#DD8452"]
    for ax, (m, title) in zip(axes, metrics):
        for k, model in enumerate(models):
            vals = [summary[(summary["model"] == model) & (summary["style"] == s)][m].mean() for s in STYLES]
            b = ax.bar(x + (k - 0.5) * w, vals, w, label=model, color=colors[k % 2])
            ax.bar_label(b, fmt="%.2f" if m == "success_rate" else "%.1f" if m != "avg_prompt_tokens" else "%.0f",
                         fontsize=8)
        ax.set_xticks(x, [STYLE_LABEL[s].replace(" ReAct", "") for s in STYLES], fontsize=9)
        ax.set_title(title)
        if m == "success_rate":
            ax.set_ylim(0, 1.15)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Quiz 1 advanced: 2 LLMs x 3 prompting techniques (6 tests, 6 queries each)", y=1.03)
    return save_fig("Q1_six_tests_summary", fig, show=show)


def plot_query_matrix(df: pd.DataFrame, show: bool = True):
    import matplotlib.pyplot as plt
    set_style()
    tests = list(dict.fromkeys(df["test"]))
    qids = [q["qid"] for q in queries()]
    M = np.full((len(qids), len(tests)), np.nan)
    txt = [["" for _ in tests] for _ in qids]
    for i, q in enumerate(qids):
        for j, t in enumerate(tests):
            r = df[(df["qid"] == q) & (df["test"] == t)]
            if len(r):
                r = r.iloc[0]
                M[i, j] = 1.0 if r["success"] else 0.5 if r["tool_ok"] or r["answer_ok"] else 0.0
                txt[i][j] = ("✔" if r["success"] else "✘") + f"\n{r['n_steps']} st / {r['total_time']:.0f}s"
    fig, ax = plt.subplots(figsize=(1.7 * len(tests) + 2, 0.75 * len(qids) + 1.5))
    ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(len(qids)):
        for j in range(len(tests)):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=8.5)
    ax.set_xticks(range(len(tests)), [t.replace(" | ", "\n") for t in tests], fontsize=8.5)
    ax.set_yticks(range(len(qids)), qids)
    ax.grid(False)
    ax.set_title("Per-query result (green = success, yellow = only tools OR answer correct, red = fail)")
    return save_fig("Q1_query_matrix", fig, show=show)


def plot_step_timeline(res: dict, name: str, show: bool = True):
    """Gantt-style view of one ReAct run: LLM reasoning time vs function execution time per step."""
    import matplotlib.pyplot as plt
    set_style()
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(res["steps"]) + 1.4))
    t = 0.0
    for i, s in enumerate(res["steps"]):
        ax.barh(i, s["llm_latency"], left=t, color="#4C72B0")
        ax.text(t + s["llm_latency"] / 2, i, "Thought", ha="center", va="center", color="white", fontsize=8)
        t += s["llm_latency"]
        if s["action"]:
            ax.barh(i, max(s["tool_latency"], 0.05), left=t, color="#55A868")
            ax.text(t + max(s["tool_latency"], 0.05) + 0.1, i, f"{s['action']} ({s['tool_latency']:.2f}s)",
                    va="center", fontsize=8)
            t += s["tool_latency"]
        else:
            ax.text(t + 0.1, i, "Final Answer", va="center", fontsize=8, color="#C44E52")
    ax.set_yticks(range(len(res["steps"])), [f"step {s['step']}" for s in res["steps"]])
    ax.invert_yaxis()
    ax.set_xlabel("seconds")
    ax.set_title(f"ReAct timeline - {res['model']} / {STYLE_LABEL[res['style']]} / {res.get('qid', '')}  "
                 "(blue = LLM reasoning, green = function call)")
    return save_fig(name, fig, show=show)


def save_all(runs: List[dict]) -> pd.DataFrame:
    save_runs(runs, OUT_DIR / "q1_runs.json")
    df = runs_df(runs)
    df.drop(columns=["final_answer"]).to_csv(OUT_DIR / "q1_runs.csv", index=False)
    s = summarize(df)
    s.to_csv(OUT_DIR / "q1_summary.csv", index=False)
    print(f"[saved] Outputs/q1_runs.csv, Outputs/q1_summary.csv")
    return s
