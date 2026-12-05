"""A from-scratch ReAct (Reason + Act) engine shared by Quiz 1-3.

Loop (Yao et al., 2023):
    Thought  -> the model reasons about what to do next
    Action   -> one of the registered functions (or load_skill / run_skill_script / write_code in Quiz 3)
    Action Input -> JSON arguments (write_code: a ```python block)
    Observation  -> the engine runs the action and feeds the result back (+ images for a VLM brain)
    ... until "Final Answer:".

The engine is backend-agnostic (Qwen2.5-7B / Qwen2.5-VL-7B / Qwen3-VL / Gemini all expose .chat()) and records a
full trace per step (thought, action, observation, latency, tokens, cache hits, decision category),
which the notebooks use for the tables, figures and the "expanded ReAct" analysis.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common import extract_json, render_cards, resolve_path
from .tools import TOOLS, AgentCache, call_tool, get_tools

STOP = ["Observation:", "Observation：", "\nObservation"]
STYLES = ("zero_shot", "few_shot", "plan_reflect")
STYLE_LABEL = {"zero_shot": "Zero-shot ReAct", "few_shot": "Few-shot ReAct", "plan_reflect": "Plan + Reflect ReAct"}

# ----------------------------------------------------------------------------- prompts
FORMAT_RULES = """請嚴格使用以下格式（英文關鍵字不可翻譯）：
Thought: 思考目前已知什麼、下一步要做什麼
{decision_line}Action: 要呼叫的動作名稱（必須是上面列出的其中一個）
Action Input: 動作參數，必須是一個 JSON 物件{code_hint}
之後系統會回覆「Observation: 執行結果」。Thought / Action / Action Input / Observation 可以重複多次。
當資訊足夠時輸出：
Thought: 我已經有足夠資訊
Final Answer: 給使用者的完整回答（繁體中文）

規則：
0. 每一步都必須以「Thought:」開頭寫出推理，不可省略。
1. 每次只輸出一組 Thought / Action / Action Input，然後停止，等待 Observation；絕對不要自己編造 Observation。
2. 只能使用 Observation 中的事實與數字回答，不可憑記憶捏造即時資訊（天氣、匯率、時間、圖片內容等）。
3. 任何數字運算（換算、相減、倍數、時差推算）都必須呼叫 calculator，不要心算。
4. 若 Observation 回傳 error，閱讀錯誤訊息並修正參數後重試，或改用其他動作。
5. Final Answer 要直接回答使用者的每一個子問題，並附上關鍵數字與來源（函數名稱）。"""

FEW_SHOT_GENERAL = """以下是一個完整示範（與本次任務無關，只示範格式與思考方式）：
Question: 大阪後天會下雨嗎？另外 100 美金可以換多少台幣？
Thought: 這個問題有兩個子問題：天氣與換匯。先查大阪後天的天氣。
Action: get_weather
Action Input: {"city": "大阪", "date": "後天"}
Observation: {"city": "大阪市", "date": "2026-01-03", "weather": "小雨", "temp_max_c": 9.5, "temp_min_c": 3.1, "precip_probability_pct": 80, "precip_mm": 4.2}
Thought: 大阪後天小雨、降雨機率 80%。接著查美金換台幣。
Action: convert_currency
Action Input: {"amount": 100, "from_currency": "USD", "to_currency": "TWD"}
Observation: {"amount": 100, "from": "USD", "to": "TWD", "rate": 31.5, "converted": 3150.0}
Thought: 兩個子問題都有答案了，可以回答。
Final Answer: 大阪後天（2026-01-03）預報小雨，降雨機率 80%，氣溫 3.1–9.5°C，建議帶傘（get_weather）。100 美金約可換 3,150 新台幣，匯率 31.5（convert_currency）。"""

FEW_SHOT_IMAGE = """以下是一個影像任務的示範（檔案為虛構，只示範格式）：
Question: 請檢查 Data/example/a.jpg 是不是太暗，太暗的話幫我調亮。
Thought: 先分析圖片亮度。
Action: analyze_image
Action Input: {"path": "Data/example/a.jpg"}
Observation: {"width": 1200, "height": 800, "brightness_mean": 52.3, "contrast_std": 38.0, "assessment": ["偏暗", "對比偏低", "清晰"]}
Thought: 平均亮度 52.3 偏暗，用 gamma < 1 提亮。
Action: edit_image
Action Input: {"path": "Data/example/a.jpg", "operation": "gamma", "options": {"gamma": 0.6}}
Observation: {"output": "Outputs/agent_work/a_gamma.jpg", "metrics_after": {"brightness_mean": 101.7}}
Thought: 亮度提升到 101.7，屬正常範圍，可以回答。
Final Answer: 原圖平均亮度 52.3（偏暗），已用 gamma 0.6 提亮到 101.7，結果存於 Outputs/agent_work/a_gamma.jpg。"""

PLAN_REFLECT = """解題策略（Plan-and-Solve + Self-Reflection）：
A. 第一個 Thought 必須以「Plan:」開頭，把問題拆成編號子任務，並寫出每個子任務要用哪個動作。
B. 每拿到一個 Observation，在下一個 Thought 先檢查結果是否合理、計畫是否需要調整。
C. 輸出 Final Answer 之前，最後一個 Thought 必須以「Check:」開頭，逐一確認：每個子問題都已回答、每個數字都來自 Observation。"""

SYSTEM_TMPL = """你是一個會使用工具的 AI 助理，使用 ReAct（Reasoning + Acting）流程解決使用者的問題。

你可以使用以下 {n_actions} 個動作：
{tool_docs}
{extra}
{format_rules}
{style_block}"""


def _tool_docs(tool_names: List[str]) -> str:
    return "\n".join(f"{i + 1}. {t.doc()}" for i, t in enumerate(get_tools(tool_names)))


# ----------------------------------------------------------------------------- parsing
ACTION_RE = re.compile(r"Action\s*[:：]\s*`?([A-Za-z_][\w\-]*)`?")
INPUT_RE = re.compile(r"Action Input\s*[:：]\s*(.*)", re.S)
FINAL_RE = re.compile(r"Final Answer\s*[:：]\s*(.*)", re.S)
THOUGHT_RE = re.compile(r"Thought\s*[:：]\s*(.*?)(?=\n\s*(?:Decision|Action|Final Answer)\s*[:：]|\Z)", re.S)
DECISION_RE = re.compile(r"Decision\s*[:：]\s*(.*)")
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def parse_step(text: str) -> Dict[str, Any]:
    """-> {thought, decision, action, input, final, error}"""
    out = {"thought": "", "decision": "", "action": None, "input": None, "final": None, "error": None}
    m = THOUGHT_RE.search(text)
    out["thought"] = m.group(1).strip() if m else ""
    m = DECISION_RE.search(text)
    out["decision"] = m.group(1).strip() if m else ""
    am, fm = ACTION_RE.search(text), FINAL_RE.search(text)
    if am and (not fm or am.start() < fm.start()):
        out["action"] = am.group(1).strip()
        rest = text[am.end():]
        im = INPUT_RE.search(rest)
        raw = im.group(1).strip() if im else ""
        if out["action"] == "write_code":
            cm = CODE_RE.search(rest)
            if cm:
                out["input"] = {"code": cm.group(1)}
            else:
                j = extract_json(raw)
                out["input"] = j if isinstance(j, dict) and "code" in j else None
                if out["input"] is None:
                    out["error"] = "write_code 需要在 Action Input 後面放一個 ```python 程式碼區塊"
        else:
            if not raw:
                out["input"] = {}
            else:
                j = extract_json(raw)
                if isinstance(j, dict):
                    out["input"] = j
                elif j is not None:
                    out["input"] = j
                else:
                    first = raw.splitlines()[0].strip().strip("'\"")
                    out["input"] = first if first else {}
        return out
    if fm:
        out["final"] = fm.group(1).strip()
        return out
    out["error"] = "格式錯誤：沒有找到 'Action:' + 'Action Input:'，也沒有 'Final Answer:'"
    return out


def categorize(action: Optional[str]) -> str:
    if action is None:
        return "final"
    if action in ("load_skill", "run_skill_script"):
        return "skill"
    if action == "write_code":
        return "code"
    return "function"


# ----------------------------------------------------------------------------- engine
def _sig(action, args) -> tuple:
    """Action + arguments + content hash of every input file named in the arguments: re-running a call
    after its input files changed (e.g. re-split with a larger overlap) is a new attempt, not a repeat."""
    from .tools import ToolCache
    try:
        files = ToolCache._fingerprints(args)
    except Exception:
        files = []
    return action, json.dumps(args, ensure_ascii=False, sort_keys=True, default=str), json.dumps(files)


_PATH_KEYS = {"path", "paths", "output_name", "input", "out", "audio_path"}


def _sig_no_path(action, args) -> tuple:
    """Signature that ignores file names: catches 'apply the same edit to its own output again and again'."""
    a = {k: v for k, v in args.items() if k not in _PATH_KEYS} if isinstance(args, dict) else args
    return action, json.dumps(a, ensure_ascii=False, sort_keys=True, default=str)


class ReActAgent:
    def __init__(self, llm, tool_names: Optional[List[str]] = None, style: str = "zero_shot",
                 cache: Optional[AgentCache] = None, max_steps: int = 10, skills=None, sandbox=None,
                 attach_images: bool = True, max_new_tokens: int = 512, verbose: bool = True,
                 extra_instructions: str = "", remind: bool = False):
        assert style in STYLES, style
        self.llm = llm
        self.tool_names = list(tool_names or TOOLS)
        self.style = style
        self.cache = cache
        self.max_steps = max_steps
        self.skills = skills
        self.sandbox = sandbox
        self.attach_images = attach_images and getattr(llm, "vision", False)
        self.max_new_tokens = max_new_tokens if sandbox is None else max(max_new_tokens, 1200)
        self.verbose = verbose
        self.extra_instructions = extra_instructions
        self.remind = remind          # restate the task in every Observation (helps 7B models with long contexts)
        self.history: List[dict] = []

    # ---------------------------------------------------------------- prompt
    @property
    def action_names(self) -> List[str]:
        names = list(self.tool_names)
        if self.skills is not None:
            names += ["load_skill", "run_skill_script"]
        if self.sandbox is not None:
            names += ["write_code"]
        return names

    def system_prompt(self) -> str:
        docs = _tool_docs(self.tool_names)
        extra = ""
        n = len(self.tool_names)
        if self.skills is not None or self.sandbox is not None:
            docs = "【Functions（共 %d 個）】\n" % len(self.tool_names) + docs
        if self.skills is not None:
            extra += "\n" + self.skills.prompt_block(start=n + 1)
            n += 2
        if self.sandbox is not None:
            extra += "\n" + self.sandbox.prompt_block(index=n + 1)
            n += 1
        decision_line = ""
        if self.skills is not None or self.sandbox is not None:
            decision_line = ("Decision: skill | function | code —— 說明這一步從「Skills / Functions / 自行撰寫程式碼」"
                             "三類中選哪一類，以及為什麼不選另外兩類\n")
        code_hint = "（write_code 例外：Action Input 後面接一個 ```python 程式碼區塊）" if self.sandbox is not None else ""
        style_block = ""
        if self.style == "few_shot":
            has_img = any(t in self.tool_names for t in ("analyze_image", "edit_image"))
            style_block = "\n" + (FEW_SHOT_IMAGE if has_img else FEW_SHOT_GENERAL)
            if self.skills is not None and hasattr(self.skills, "few_shot"):
                style_block = "\n" + self.skills.few_shot()
        elif self.style == "plan_reflect":
            style_block = "\n" + PLAN_REFLECT
        if self.extra_instructions:
            style_block += "\n" + self.extra_instructions
        return SYSTEM_TMPL.format(n_actions=n, tool_docs=docs, extra=extra,
                                  format_rules=FORMAT_RULES.format(decision_line=decision_line, code_hint=code_hint),
                                  style_block=style_block).strip()

    # ---------------------------------------------------------------- helpers
    def _llm(self, messages):
        label = getattr(self.llm, "label", type(self.llm).__name__)
        lc = self.cache.llm if self.cache is not None else None
        if lc is not None:
            hit = lc.get(label, messages, STOP)
            if hit is not None:
                return hit["text"], {**hit["info"], "latency": 0.0, "cached": True}
        text, info = self.llm.chat(messages, stop=STOP, max_new_tokens=self.max_new_tokens)
        if lc is not None:
            lc.put(label, messages, STOP, text, info)
        return text, {**info, "cached": False}

    def _load_images(self, paths: List[str], max_side: int = 768):
        from PIL import Image
        out = []
        for p in paths[:2]:
            try:
                im = Image.open(resolve_path(p)).convert("RGB")
                im.thumbnail((max_side, max_side))
                out.append(im)
            except Exception:
                pass
        return out

    def _execute(self, action: str, args) -> tuple:
        if action == "load_skill" and self.skills is not None:
            t0 = time.perf_counter()
            return self.skills.load(args), {"latency": time.perf_counter() - t0, "cached": False}
        if action == "run_skill_script" and self.skills is not None:
            t0 = time.perf_counter()
            return self.skills.run(args), {"latency": time.perf_counter() - t0, "cached": False}
        if action == "write_code" and self.sandbox is not None:
            t0 = time.perf_counter()
            return self.sandbox.run(args), {"latency": time.perf_counter() - t0, "cached": False}
        return call_tool(action, args, self.cache, allowed=self.tool_names)

    # timing fields change on every run; leaving them in the Observation would make the next prompt differ
    # and defeat the LLM-response cache (they stay in the trace for analysis)
    VOLATILE_KEYS = {"_images", "seconds", "synth_seconds", "asr_seconds"}

    @classmethod
    def _obs_text(cls, result) -> str:
        if isinstance(result, dict):
            shown = {k: v for k, v in result.items() if k not in cls.VOLATILE_KEYS}
            if isinstance(shown.get("stdout_json"), dict):
                shown["stdout_json"] = {k: v for k, v in shown["stdout_json"].items() if k not in cls.VOLATILE_KEYS}
        else:
            shown = result
        s = json.dumps(shown, ensure_ascii=False, default=str)
        return s if len(s) <= 2200 else s[:2200] + " …(truncated)"

    def _messages(self, question: str, steps: List[dict], force_final: bool = False) -> List[dict]:
        msgs = [{"role": "system", "content": self.system_prompt()}]
        for h in self.history[-6:]:
            msgs.append(h)
        msgs.append({"role": "user", "content": f"Question: {question}"})
        img_steps = [i for i, s in enumerate(steps) if s.get("images")][-2:]     # keep the last 2 image observations
        for i, s in enumerate(steps):
            msgs.append({"role": "assistant", "content": s["raw"]})
            obs = f"Observation: {s['observation']}"
            if s.get("images") and i in img_steps and self.attach_images:
                parts = [{"type": "text", "text": obs + "\n（以下附上相關圖片）"}]
                parts += [{"type": "image", "image": im} for im in s["images"]]
                msgs.append({"role": "user", "content": parts})
            else:
                msgs.append({"role": "user", "content": obs})
        if force_final:
            msgs.append({"role": "user", "content": "已達步數上限。請根據目前的 Observation 直接輸出 Thought 與 Final Answer。"})
        return msgs

    def _log(self, *a):
        if self.verbose:
            print(*a)

    # ---------------------------------------------------------------- main loop
    def run(self, question: str, keep_history: bool = False) -> Dict[str, Any]:
        t_start = time.perf_counter()
        steps: List[dict] = []
        final, finished = None, False
        n_format_err = n_invalid = n_repeat = 0
        self._log(f"❓ Question: {question}")
        for k in range(self.max_steps + 1):
            force = k == self.max_steps
            msgs = self._messages(question, steps, force_final=force)
            text, info = self._llm(msgs)
            p = parse_step(text)
            step = {"step": len(steps) + 1, "raw": text, "thought": p["thought"], "decision": p["decision"],
                    "action": p["action"], "action_input": p["input"], "llm_latency": info.get("latency", 0.0),
                    "llm_cached": info.get("cached", False), "prompt_tokens": info.get("prompt_tokens", 0),
                    "completion_tokens": info.get("completion_tokens", 0), "category": categorize(p["action"]),
                    "llm_model": info.get("model"),
                    "tool_latency": 0.0, "tool_cached": False, "images": [], "image_paths": []}
            self._log(f"\n── step {step['step']} ({step['llm_latency']:.1f}s{' cached' if step['llm_cached'] else ''})")
            if p["thought"]:
                self._log(f"🧠 Thought: {p['thought'][:600]}")
            if p["decision"]:
                self._log(f"🧭 Decision: {p['decision'][:200]}")
            if p["final"] is not None and p["action"] is None:
                final, finished = p["final"], True
                step["category"] = "final"
                step["observation"] = ""
                steps.append(step)
                self._log(f"✅ Final Answer: {final}")
                break
            if p["error"] or p["action"] is None:
                n_format_err += 1
                step["category"] = "format_error"
                step["observation"] = (f"{p['error'] or '格式錯誤'}。請依照格式輸出：Thought / Action / Action Input，"
                                       f"或 Thought / Final Answer。可用動作：{self.action_names}")
                steps.append(step)
                self._log(f"⚠️ {step['observation'][:200]}")
                if n_format_err >= 3 and text.strip():
                    final = text.strip()
                    break
                continue
            if p["action"] not in self.action_names:
                n_invalid += 1
            self._log(f"🔧 Action: {p['action']}  {json.dumps(p['input'], ensure_ascii=False)[:400]}")
            sig = _sig(p["action"], p["input"])
            done = [s for s in steps if s["action"] and not s.get("repeated")]
            step["sig"] = sig                       # stored now: input files may change later
            same = [s for s in done if s.get("sig") == sig]
            failed_before = any(isinstance(s.get("result"), dict) and "error" in s["result"] for s in same)
            core = {k: v for k, v in p["input"].items() if k not in _PATH_KEYS} if isinstance(p["input"], dict) else {}
            chain = bool(core) and len(done) >= 2 and all(_sig_no_path(s["action"], s["action_input"]) == _sig_no_path(p["action"], p["input"])
                                           for s in done[-2:])
            if chain or (same and (same[-1] is done[-1] or failed_before or len(same) >= 2)):
                # repeat guard: (a) identical to the previous action, (b) the same call already failed
                # (deterministic -> it will fail again), or (c) a cycle such as A, B, A, B -> do not execute
                n_repeat += 1
                step["repeated"] = True
                if chain and not same:
                    step["observation"] = ("⚠️ 你已經連續對前一個輸出重複同一個操作（相同參數）好幾次，效果會遞減甚至變差。"
                                           "請先用 analyze_image 量測目前結果，或改用別的操作；若已達目標，請輸出 Final Answer。")
                elif failed_before:
                    step["observation"] = ("⚠️ 這個動作（相同參數）先前已經失敗過，再做一次也會得到同樣的錯誤。"
                                           "請換一個方法：改用其他 Function / Skill、修正參數，或用 write_code 自己寫程式；"
                                           "若真的無法完成，請在 Final Answer 說明卡在哪裡。")
                else:
                    step["observation"] = ("⚠️ 這個動作（相同參數）已經執行過，結果就在前面的 Observation，不需要重做。"
                                           "請檢查原始問題中還有哪些子任務尚未完成，進行下一個子任務；若全部完成，請輸出 Final Answer。")
                steps.append(step)
                self._log(f"🔁 repeat blocked ({n_repeat})")
                if n_repeat >= 3:
                    msgs = self._messages(question, steps, force_final=True)
                    text, info = self._llm(msgs)
                    final = parse_step(text)["final"] or text.strip()
                    steps.append({**step, "step": len(steps) + 1, "raw": text, "thought": parse_step(text)["thought"],
                                  "action": None, "action_input": None, "category": "final", "observation": "",
                                  "llm_latency": info.get("latency", 0.0), "repeated": False,
                                  "llm_model": info.get("model")})
                    break
                continue
            result, tinfo = self._execute(p["action"], p["input"])
            step["result"] = result
            step["observation"] = self._obs_text(result)
            if self.remind:
                step["observation"] += (f"\n[提醒] 原始問題：{question[:260]}\n請確認哪些子任務已完成，接著做下一個尚未完成的子任務"
                                        f"（不要重複已成功的動作）；全部完成就輸出 Final Answer。")
            step["tool_latency"] = tinfo["latency"]
            step["tool_cached"] = tinfo["cached"]
            if isinstance(result, dict) and result.get("_images"):
                step["image_paths"] = list(result["_images"])[:2]
                if self.attach_images:
                    step["images"] = self._load_images(step["image_paths"])
            self._log(f"👀 Observation ({tinfo['latency']:.2f}s{' cached' if tinfo['cached'] else ''}): "
                      f"{step['observation'][:500]}")
            steps.append(step)
        total = time.perf_counter() - t_start
        if keep_history and final:
            self.history += [{"role": "user", "content": f"Question: {question}"},
                             {"role": "assistant", "content": f"Final Answer: {final}"}]
        actions = [s["action"] for s in steps if s["action"]]
        used = [s["llm_model"] for s in steps if s.get("llm_model")]
        models_used = sorted(set(used), key=used.index)
        # label with the model that actually answered (Gemini may have switched after a quota error)
        label = " + ".join(models_used) if models_used else getattr(self.llm, "label", "?")
        res = {"question": question, "style": self.style, "model": label, "models_used": models_used,
               "final_answer": final or "", "finished": finished, "steps": steps, "n_steps": len(steps),
               "n_actions": len(actions), "actions": actions, "tools_used": sorted(set(actions)),
               "format_errors": n_format_err, "invalid_actions": n_invalid, "repeats_blocked": n_repeat,
               "tool_errors": sum(1 for s in steps if isinstance(s.get("result"), dict) and "error" in s["result"]),
               "total_time": total, "llm_time": sum(s["llm_latency"] for s in steps),
               "tool_time": sum(s["tool_latency"] for s in steps),
               "prompt_tokens": sum(s["prompt_tokens"] for s in steps),
               "completion_tokens": sum(s["completion_tokens"] for s in steps),
               "llm_cache_hits": sum(s["llm_cached"] for s in steps),
               "tool_cache_hits": sum(s["tool_cached"] for s in steps)}
        self._log(f"\n⏱ total {total:.1f}s | LLM {res['llm_time']:.1f}s | tools {res['tool_time']:.1f}s | "
                  f"steps {res['n_steps']} | actions {actions}")
        return res

    def chat(self, question: str) -> Dict[str, Any]:
        """Multi-turn: previous questions + final answers are kept as context."""
        return self.run(question, keep_history=True)

    def reset(self):
        self.history = []


# ----------------------------------------------------------------------------- reporting
def strip_images(res: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-safe copy of a run (PIL images removed)."""
    out = dict(res)
    out["steps"] = [{k: v for k, v in s.items() if k not in ("images", "sig")} for s in res["steps"]]
    return out


def save_runs(runs: List[Dict[str, Any]], path: Path) -> None:
    Path(path).write_text(json.dumps([strip_images(r) for r in runs], ensure_ascii=False, indent=1, default=str),
                          "utf-8")
    print(f"[saved] {path}")


def trace_table(res: Dict[str, Any]):
    import pandas as pd
    rows = []
    for s in res["steps"]:
        rows.append({"step": s["step"], "category": s["category"], "decision": (s.get("decision") or "")[:60],
                     "thought": s["thought"][:120], "action": s["action"] or ("Final Answer" if s["category"] == "final" else "-"),
                     "action_input": json.dumps(s["action_input"], ensure_ascii=False)[:120] if s["action_input"] is not None else "",
                     "observation": (s.get("observation") or "")[:140],
                     "llm_s": round(s["llm_latency"], 2), "tool_s": round(s["tool_latency"], 2),
                     "llm_cached": s["llm_cached"], "tool_cached": s["tool_cached"]})
    return pd.DataFrame(rows)


def plot_trace(res: Dict[str, Any], name: str, width: int = 120, show: bool = True):
    """Render a ReAct trace as terminal-style cards (one per step)."""
    cards = [("Question", res["question"])]
    for s in res["steps"]:
        tag = f"Step {s['step']}  [{s['category']}]  LLM {s['llm_latency']:.1f}s" + \
              (f" | tool {s['tool_latency']:.2f}s" if s["action"] else "")
        body = f"Thought: {s['thought']}"
        if s.get("decision"):
            body += f"\nDecision: {s['decision']}"
        if s["action"]:
            ai = s["action_input"]
            if isinstance(ai, dict) and "code" in ai:
                body += f"\nAction: {s['action']}\nAction Input: <python code, {len(ai['code'].splitlines())} lines>\n" + \
                        "\n".join("    " + ln for ln in ai["code"].splitlines()[:14])
            else:
                body += f"\nAction: {s['action']}\nAction Input: {json.dumps(ai, ensure_ascii=False)}"
            obs = s.get("observation", "")
            body += f"\nObservation: {obs[:700]}{' …' if len(obs) > 700 else ''}"
        elif s["category"] == "final":
            body += f"\nFinal Answer: {res['final_answer']}"
        else:
            body += f"\n{s.get('observation', '')[:300]}"
        cards.append((tag, body))
    return render_cards(cards, name, width=width, max_lines=30, show=show)
