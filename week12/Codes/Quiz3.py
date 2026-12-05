"""Quiz 3 - a more capable agent: 2 Agent Skills + 11 functions + writing its own code.

* Skills/panorama-stitching, Skills/photo-enhancement (SKILL.md + scripts), tested with
  - a commercial agent: Claude Code (skills installed to week12/.claude/skills, screenshots by the user)
  - an open-source agent: our ReAct engine on Qwen2.5-VL-7B
* image task that needs >= 1 skill AND custom code (no skill / function provides it)
* advanced: expanded ReAct, showing that every decision chooses among {2 skills, 11 functions, write_code}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .common import OUT_DIR, ROOT, rel, render_cards, resolve_path, save_fig, set_style
from .react import ReActAgent, save_runs
from .skills import WORKSPACE, CodeSandbox, SkillLibrary
from .tools import ALL_TOOL_NAMES_11

Q3_NOTE = ("優先順序：(1) 先看 Skills 清單，若某個 Skill 的描述和子任務相關，先 load_skill 閱讀 SKILL.md，有合適腳本就用 run_skill_script；"
           "(2) 沒有合適 Skill 時，若某個 Function 能直接完成，就呼叫 Function；"
           "(3) 只有在讀過相關 SKILL.md、確認 Skills 與 Functions 都沒有合適程式碼時，才用 write_code 自行撰寫。"
           "每一步都要寫 Decision 行。輸出檔一律存到 Outputs/q3_workspace/。"
           "write_code 產生圖片後，Observation 會附上該圖片：請仔細檢查它是否真的符合要求（例如小星球必須是把全景彎成一個圓形的星球，"
           "而不是把原圖貼在方框裡）；不符合就修正程式再執行一次。不要假設前一步沒有做過的事已經完成。")


def make_agent(llm, style: str = "few_shot", verbose: bool = True, max_steps: int = 14, timeout: int = 120):
    skills = SkillLibrary()
    sandbox = CodeSandbox(timeout=timeout)
    agent = ReActAgent(llm, ALL_TOOL_NAMES_11, style=style, skills=skills, sandbox=sandbox, verbose=verbose,
                       max_steps=max_steps, extra_instructions=Q3_NOTE, remind=True)
    return agent


# ----------------------------------------------------------------------------- skill tests (open-source agent)
SKILL_TESTS = [
    {"qid": "K1", "skill": "panorama-stitching",
     "question": "請用適合的 Agent Skill 把 Data/q2_stitch/map_set/scan_1.jpg、scan_2.jpg、scan_3.jpg、scan_4.jpg 這 4 張地圖掃描拼成一張，"
                 "存成 Outputs/q3_workspace/map_mosaic.jpg，並說明 Skill 選擇了哪種模式。"},
    {"qid": "K2", "skill": "photo-enhancement",
     "question": "請用適合的 Agent Skill 檢查 Data/q2_stitch/boat_set/shot_4.jpg 的畫質，自動修正它的問題，存成 "
                 "Outputs/q3_workspace/shot_4_enhanced.jpg，並列出修正前後的數值。"},
]

# ----------------------------------------------------------------------------- the image task (skill + own code)
TASKS = [
    {"qid": "T1", "needs": ["panorama-stitching", "photo-enhancement", "code"],
     "expected_output": "Outputs/q3_workspace/little_planet.jpg",
     "question": "請完成以下影像處理任務：(1) 把 Data/q2_stitch/boat_set/ 裡的船隻照片（shot_1.jpg ~ shot_7.jpg，其中可能混有不相關的照片）"
                 "拼成全景；(2) 改善全景的畫質；(3) 把改善後的全景轉換成「小星球（little planet，極座標 / 立體投影）」效果的正方形圖片，"
                 "天空在外圈、海面在中心，存成 Outputs/q3_workspace/little_planet.jpg。最後說明每一步用了什麼方法與結果。"},
    {"qid": "T2", "needs": ["photo-enhancement", "code", "fetch_image"],
     "expected_output": "Outputs/q3_workspace/matterhorn_sketch.jpg",
     "question": "請從網路下載一張馬特洪峰（Matterhorn mountain）的照片，用合適的方法檢查並改善畫質，再把它轉成「鉛筆素描（pencil sketch）」"
                 "風格的黑白圖，存成 Outputs/q3_workspace/matterhorn_sketch.jpg，並註明原照片的作者與授權。"},
]


def check_task(task: dict, res: dict) -> dict:
    cats = [s["category"] for s in res["steps"]]
    loaded = [s["action_input"].get("name") for s in res["steps"]
              if s["action"] == "load_skill" and isinstance(s["action_input"], dict)]
    ran = [s["action_input"].get("skill") for s in res["steps"]
           if s["action"] == "run_skill_script" and isinstance(s["action_input"], dict)]
    out_ok = (ROOT / task["expected_output"]).exists() if task.get("expected_output") else None
    valid = None
    if out_ok:
        valid, why = validate_output(task, ROOT / task["expected_output"])
    code_ok = [s for s in res["steps"] if s["action"] == "write_code" and isinstance(s.get("result"), dict)
               and s["result"].get("returncode") == 0]
    return {"skills_loaded": sorted(set(filter(None, loaded))), "skills_run": sorted(set(filter(None, ran))),
            "functions": sorted({s["action"] for s in res["steps"] if s["category"] == "function"}),
            "n_write_code": cats.count("code"), "n_code_success": len(code_ok), "output_exists": out_ok,
            "output_valid": valid, "validation": why if out_ok else "missing output",
            "success": bool(valid) and len(ran) > 0 and len(code_ok) > 0}


def validate_output(task: dict, path) -> tuple:
    """Content check of the final image (a file that merely exists is not enough).
    T1 little planet: square, and the panorama must be wrapped around the centre -> few empty (black)
       pixels (a panorama just pasted on a square canvas is ~75 % black) and similar colour statistics along
       the ring of radius 0.45 at all angles (rotational structure).
    T2 pencil sketch: (near) grayscale and mostly bright paper with dark strokes."""
    import cv2
    from .tools import imread
    img = imread(path)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if task["qid"] == "T1":
        square = abs(h - w) <= 0.02 * max(h, w)
        black = float((gray < 8).mean())
        cy, cx, r = h / 2, w / 2, 0.45 * min(h, w)
        ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        ring = gray[(cy + r * np.sin(ang)).astype(int).clip(0, h - 1), (cx + r * np.cos(ang)).astype(int).clip(0, w - 1)]
        ring_ok = float((ring >= 8).mean())
        ok = square and black < 0.25 and ring_ok > 0.8
        return ok, f"square={square} black={black:.2f} ring_filled={ring_ok:.2f}"
    b, g, r_ = [c.astype(np.float32) for c in cv2.split(img)]
    colour = float(np.mean(np.abs(b - g)) + np.mean(np.abs(g - r_)))
    bright = float(np.median(gray))
    ok = colour < 6 and bright > 150
    return ok, f"colour_diff={colour:.1f} median_gray={bright:.0f}"


# ----------------------------------------------------------------------------- expanded ReAct (advanced)
def option_space(agent: ReActAgent) -> List[tuple]:
    """All options the agent can choose from at every step: (category, option)."""
    opts = [("skill", n) for n in agent.skills.skills] if agent.skills else []
    opts += [("function", n) for n in agent.tool_names]
    if agent.sandbox is not None:
        opts += [("code", "write_code")]
    return opts


def chosen_option(step: dict) -> tuple:
    a, ai = step["action"], step["action_input"]
    if a in ("load_skill", "run_skill_script"):
        name = (ai or {}).get("name") or (ai or {}).get("skill") if isinstance(ai, dict) else str(ai)
        return ("skill", name)
    if a == "write_code":
        return ("code", "write_code")
    if a is None:
        return ("final", "Final Answer")
    return ("function", a)


def declared_category(decision: str) -> str:
    d = (decision or "").strip().lower()
    for c in ("skill", "function", "code"):
        if d.startswith(c):
            return c
    for c, keys in (("skill", ["skill"]), ("code", ["code", "程式"]), ("function", ["function", "函數"])):
        if any(k in d[:20] for k in keys):
            return c
    return "-"


def decision_table(agent: ReActAgent, res: dict) -> pd.DataFrame:
    n_opts = len(option_space(agent))
    rows = []
    for s in res["steps"]:
        cat, opt = chosen_option(s)
        dec = declared_category(s.get("decision", ""))
        rows.append({"step": s["step"], "options_available": n_opts if cat != "final" else "-",
                     "declared (Decision)": dec, "actual category": cat,
                     "consistent": (dec == cat) if cat in ("skill", "function", "code") else None,
                     "chosen": f"{s['action']}({opt})" if s["action"] in ("load_skill", "run_skill_script") else opt,
                     "reason (Decision line)": (s.get("decision") or "")[:110],
                     "result": "REPEAT (blocked)" if s.get("repeated") else ("OK" if isinstance(s.get("result"), dict) and "error" not in s["result"]
                                and s["result"].get("returncode", 0) == 0 else
                                "ERROR" if s["action"] else "") if cat != "final" else "final answer"})
    return pd.DataFrame(rows)


def plot_decision_matrix(agent: ReActAgent, res: dict, name: str, show: bool = True):
    """Rows = ReAct steps, columns = the 14 options (2 skills | 11 functions | write_code); the chosen one is
    highlighted -> every step is a choice among the same option set."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    set_style()
    opts = option_space(agent)
    steps = [s for s in res["steps"]]
    M = np.zeros((len(steps), len(opts)))
    colors = {"skill": "#8172B3", "function": "#4C72B0", "code": "#C44E52"}
    fig, ax = plt.subplots(figsize=(0.62 * len(opts) + 3.5, 0.48 * len(steps) + 2.2))
    for i, s in enumerate(steps):
        cat, opt = chosen_option(s)
        for j, (c, o) in enumerate(opts):
            hit = (c == cat and o == opt)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=colors[c] if hit else "#f2f2f2",
                                   edgecolor="white", lw=1.5, alpha=1 if hit else 0.9))
            if hit:
                lab = {"load_skill": "load", "run_skill_script": "run"}.get(s["action"], "✔")
                ax.text(j, i, lab, ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if cat == "final":
            ax.text(len(opts) / 2 - 0.5, i, "Final Answer", ha="center", va="center", fontsize=9, color="#2a7")
        elif s["category"] == "format_error":
            ax.text(len(opts) / 2 - 0.5, i, "format error -> retry", ha="center", va="center", fontsize=9, color="#c33")
    ax.set_xlim(-0.5, len(opts) - 0.5)
    ax.set_ylim(len(steps) - 0.5, -0.5)
    ax.set_xticks(range(len(opts)), [o for _, o in opts], rotation=60, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(steps)), [f"step {s['step']}" for s in steps])
    ax.grid(False)
    n_s = sum(1 for c, _ in opts if c == "skill")
    n_f = sum(1 for c, _ in opts if c == "function")
    for x in (n_s - 0.5, n_s + n_f - 0.5):
        ax.axvline(x, color="black", lw=1.2)
    for x0, x1, lab, c in ((0, n_s, f"{n_s} Skills", "skill"), (n_s, n_s + n_f, f"{n_f} Functions", "function"),
                           (n_s + n_f, len(opts), "write code", "code")):
        ax.text((x0 + x1 - 1) / 2, -1.0, lab, ha="center", va="bottom", fontsize=10, color=colors[c], fontweight="bold")
    ax.set_title(f"Expanded ReAct - option chosen at every step ({res.get('qid', '')})", pad=28)
    fig.tight_layout()
    return save_fig(name, fig, show=show)


def show_outputs(paths: List[str], titles: List[str], name: str, show: bool = True):
    import matplotlib.pyplot as plt
    from PIL import Image
    set_style()
    ims = []
    for p in paths:
        im = Image.open(resolve_path(p)).convert("RGB")
        im.thumbnail((1400, 1400))
        ims.append(im)
    widths = [im.width / im.height for im in ims]
    fig, axes = plt.subplots(1, len(ims), figsize=(min(22, 3.4 * sum(widths) + 1), 3.8),
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    for ax, im, t in zip(axes[0], ims, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    return save_fig(name, fig, show=show)


def generated_code_cards(sandbox: CodeSandbox, name: str, show: bool = True):
    cards = []
    for h in sandbox.history:
        p = ROOT / h["script"]
        code = p.read_text("utf-8") if p.exists() else ""
        body = code + f"\n# ---- returncode={h.get('returncode')}  new_files={h.get('new_files')}"
        if h.get("stderr"):
            body += "\n# stderr: " + h["stderr"][-400:]
        cards.append((h["script"], body))
    if cards:
        return render_cards(cards, name, width=110, max_lines=40, show=show)


def save_all(rows: List[dict], runs: List[dict]):
    save_runs(runs, OUT_DIR / "q3_runs.json")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "q3_summary.csv", index=False)
    print("[saved] Outputs/q3_summary.csv")
    return df


def plot_decision_counts(runs: List[dict], show: bool = True):
    """Per run: how many steps chose a Skill / a Function / write_code, and how often the declared Decision
    matched the action actually taken."""
    import matplotlib.pyplot as plt
    set_style()
    labels, rows = [], []
    for r in runs:
        cats = [s["category"] for s in r["steps"]]
        dec = [declared_category(s.get("decision", "")) for s in r["steps"] if s["category"] in ("skill", "function", "code")]
        act = [s["category"] for s in r["steps"] if s["category"] in ("skill", "function", "code")]
        cons = np.mean([d == a for d, a in zip(dec, act)]) if act else np.nan
        rows.append([cats.count("skill"), cats.count("function"), cats.count("code"), cons])
        labels.append(f"{r.get('qid', '')}\n{r['model']}")
    M = np.array(rows, dtype=float)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(runs)), 4))
    x = np.arange(len(runs))
    bottom = np.zeros(len(runs))
    for k, (name, c) in enumerate((("Skill", "#8172B3"), ("Function", "#4C72B0"), ("write_code", "#C44E52"))):
        ax.bar(x, M[:, k], bottom=bottom, color=c, label=name)
        bottom += M[:, k]
    for i in range(len(runs)):
        ax.text(i, bottom[i] + 0.2, f"Decision match\n{M[i, 3]:.0%}" if not np.isnan(M[i, 3]) else "", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("number of steps")
    ax.set_ylim(0, bottom.max() + 2.5)
    ax.legend(fontsize=8)
    ax.set_title("Quiz 3: what the agent chose at each step (Skill / Function / own code)")
    return save_fig("Q3_decision_counts", fig, show=show)
