"""Quiz 2 - multimodal AI agent (Qwen2.5-VL-7B brain + image functions).

* image functions #6-8 (analyze_image / edit_image / stitch_images) -> the agent sees 8 functions and can do
  image stitching; #9 fetch_image (Wikimedia Commons) -> a web photo task
* advanced: two-level cache (LLM response cache + tool result cache) with/without comparison;
  #10 text_to_speech + #11 speech_to_text -> spoken multi-turn conversation (+ optional Gradio UI)
"""
from __future__ import annotations

import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .common import DATA_DIR, OUT_DIR, ROOT, pretty, rel, render_cards, resolve_path, save_fig, set_style
from .react import ReActAgent, plot_trace, save_runs, trace_table
from .tools import (ALL_TOOL_NAMES_11, IMAGE_TOOL_NAMES, Q2_TOOL_NAMES_8, Q2_TOOL_NAMES_9, AgentCache, WORK_DIR,
                    call_tool, imread, tool_table)

STITCH_DIR = DATA_DIR / "q2_stitch"
SRC_DIR = STITCH_DIR / "src"
BOAT_DIR = STITCH_DIR / "boat_set"
MAP_DIR = STITCH_DIR / "map_set"
VOICE_DIR = DATA_DIR / "q2_voice"
OPENCV_RAW = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/"


# ----------------------------------------------------------------------------- data
def prepare_stitch_data(seed: int = 7) -> Dict[str, dict]:
    """Download OpenCV's stitching test photos (real hand-held shots) and build two agent test sets:
    boat_set: boat1-6 + 1 unrelated photo (newspaper1) shuffled and renamed shot_1..shot_7
    map_set : budapest1-4 (flat scans of a paper map, 2x2 grid) shuffled and renamed scan_1..scan_4
    The answer key (true order + distractor) is saved but never shown to the agent."""
    import requests
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    names = [f"boat{i}" for i in range(1, 7)] + [f"budapest{i}" for i in range(1, 5)] + ["newspaper1"]
    for n in names:
        p = SRC_DIR / f"{n}.jpg"
        if not p.exists():
            r = requests.get(OPENCV_RAW + f"{n}.jpg", timeout=60)
            r.raise_for_status()
            p.write_bytes(r.content)
    rng = random.Random(seed)
    keys = {}
    for folder, members, prefix in ((BOAT_DIR, [f"boat{i}" for i in range(1, 7)] + ["newspaper1"], "shot"),
                                    (MAP_DIR, [f"budapest{i}" for i in range(1, 5)], "scan")):
        folder.mkdir(parents=True, exist_ok=True)
        order = members[:]
        rng.shuffle(order)
        key = {}
        for i, src in enumerate(order, 1):
            dst = folder / f"{prefix}_{i}.jpg"
            if not dst.exists():
                shutil.copy(SRC_DIR / f"{src}.jpg", dst)
            key[dst.name] = src
        keys[folder.name] = key
        (folder / "_answer_key.json").write_text(json.dumps(key, indent=1), "utf-8")
    return keys


def boat_paths() -> List[str]:
    return [rel(p) for p in sorted(BOAT_DIR.glob("shot_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))]


def map_paths() -> List[str]:
    return [rel(p) for p in sorted(MAP_DIR.glob("scan_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))]


def plot_inputs(paths: List[str], name: str, title: str, key: Optional[dict] = None, show: bool = True):
    import matplotlib.pyplot as plt
    from PIL import Image
    set_style()
    n = len(paths)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, p in zip(axes.ravel(), paths):
        im = Image.open(resolve_path(p))
        im.thumbnail((640, 640))
        ax.imshow(im)
        t = Path(p).name
        if key:
            t += f"  ({key.get(Path(p).name, '?')})"
        ax.set_title(t, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return save_fig(name, fig, show=show)


def show_images(paths: List[str], titles: List[str], name: str, suptitle: str = "", show: bool = True,
                widths: Optional[List[float]] = None):
    import matplotlib.pyplot as plt
    from PIL import Image
    set_style()
    ims = []
    for p in paths:
        im = Image.open(resolve_path(p)).convert("RGB")
        im.thumbnail((1600, 1600))
        ims.append(im)
    widths = widths or [im.width / im.height for im in ims]
    fig, axes = plt.subplots(1, len(ims), figsize=(min(22, 3.2 * sum(widths) + 1), 3.6),
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    for ax, im, t in zip(axes[0], ims, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return save_fig(name, fig, show=show)


# ----------------------------------------------------------------------------- function demo
def demo_image_functions(show: bool = True) -> pd.DataFrame:
    """Call the 3 image functions directly and render their returns (+ the images they produce)."""
    boats = boat_paths()
    calls = [
        ("analyze_image", {"path": boats[0]}, "量化畫質（亮度/對比/清晰度/雜訊/黑邊）並讓 VLM 直接看到圖片"),
        ("edit_image", {"path": boats[0], "operation": "enhance_contrast", "options": {"clip": 2.5},
                        "output_name": "demo_clahe.jpg"}, "影像編修 11 種操作（此處 CLAHE 對比增強），回傳前後指標"),
        ("stitch_images", {"paths": boats, "output_name": "demo_panorama.jpg"},
         "SIFT 匹配 → 剔除無關照片 → 估計順序 → Stitcher 拼接 → 自動裁黑邊"),
    ]
    rows, cards, results = [], [], {}
    for name, args, purpose in calls:
        res, info = call_tool(name, args)
        results[name] = res
        shown = {k: v for k, v in res.items() if k != "_images"}
        print(f"■ {name}  [{info['latency']:.2f}s]\n  用途：{purpose}\n{pretty(shown, 1800)}\n")
        cards.append((f"{name}({json.dumps(args, ensure_ascii=False)[:150]})   # {purpose}", pretty(shown, 1600)))
        rows.append({"function": name, "purpose": purpose, "latency_s": round(info["latency"], 2),
                     "ok": "error" not in res})
    render_cards(cards, "Q2_image_function_returns", width=110, max_lines=26, show=show)
    st = results["stitch_images"]
    if "output" in st:
        show_images([boats[0], results["edit_image"]["output"], st["output"]],
                    ["input shot_1", "edit_image: enhance_contrast", f"stitch_images: {st['size']}"],
                    "Q2_image_function_visuals", "Outputs of the 3 image functions", show=show, widths=[1.4, 1.4, 4])
        plot_pair_matrix(st, "Q2_pair_inliers", show=show)
    return pd.DataFrame(rows)


def plot_pair_matrix(stitch_result: dict, name: str, show: bool = True):
    import matplotlib.pyplot as plt
    set_style()
    pairs = stitch_result.get("pair_inliers", {})
    names = sorted({n for k in pairs for n in k.split("<->")}, key=lambda s: (len(s), s))
    M = np.zeros((len(names), len(names)))
    for k, v in pairs.items():
        a, b = k.split("<->")
        i, j = names.index(a), names.index(b)
        M[i, j] = M[j, i] = v
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(M, cmap="viridis")
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < M.max() * 0.6 else "black")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="RANSAC inliers")
    ex = [Path(e["path"]).name for e in stitch_result.get("excluded", [])]
    ax.set_title(f"Pairwise SIFT+RANSAC inliers (excluded: {ex or 'none'})")
    return save_fig(name, fig, show=show)


# ----------------------------------------------------------------------------- agent tasks
WORKSPACE_NOTE = ("工作區已有的圖片：Data/q2_stitch/boat_set/shot_1.jpg ~ shot_7.jpg（港口/船隻場景的連拍，可能混入無關照片）、"
                  "Data/q2_stitch/map_set/scan_1.jpg ~ scan_4.jpg（同一張紙本地圖分 4 次掃描）。")

STITCH_TASKS = [
    {"qid": "S1-A", "kind": "stitch_boat",
     "question": "Data/q2_stitch/boat_set/ 資料夾裡有 7 張照片（shot_1.jpg ~ shot_7.jpg），其中可能混入一張不相關的照片。"
                 "請把能拼接的照片拼成一張全景圖，告訴我：用了哪些照片、排除了哪一張、全景圖的尺寸與清晰度，並描述全景圖的畫面內容。"},
    {"qid": "S1-B", "kind": "stitch_boat",
     "question": "幫我把 boat_set 那 7 張照片（Data/q2_stitch/boat_set/shot_1.jpg 到 shot_7.jpg）接成一張全景，順便評估一下結果品質好不好。"},
    {"qid": "S2", "kind": "stitch_map",
     "question": "Data/q2_stitch/map_set/scan_1.jpg ~ scan_4.jpg 是同一張紙本地圖分 4 次用掃描器掃描的結果，請拼接成一張完整的地圖，並說明你使用的拼接模式與原因。"},
]

FETCH_TASKS = [
    {"qid": "F1", "kind": "fetch_split_stitch",
     "question": "請上網找一張香港維多利亞港（Victoria Harbour Hong Kong）的全景照片。先分析它的畫質，然後把它切成 3 張有重疊的視角"
                 "（模擬拿相機橫移拍攝），再把這 3 張拼回全景，最後比較拼回來的全景與原圖的尺寸與清晰度，並註明照片的作者與授權。"},
    {"qid": "F2", "kind": "fetch_enhance",
     "question": "幫我從網路下載一張台北 101 夜景（Taipei 101 night）的照片，檢查它會不會太暗或對比不足，必要時幫我改善，告訴我改善前後的亮度與對比數值。"},
]


def make_agent(llm, tool_names=Q2_TOOL_NAMES_8, style: str = "few_shot", cache=None, verbose=True,
               max_steps: int = 10, note: str = WORKSPACE_NOTE) -> ReActAgent:
    return ReActAgent(llm, tool_names, style=style, cache=cache, verbose=verbose, max_steps=max_steps,
                      extra_instructions=note, remind=True)


def _answer_key() -> dict:
    p = BOAT_DIR / "_answer_key.json"
    return json.loads(p.read_text()) if p.exists() else {}


def check_stitch(task: dict, res: dict) -> dict:
    """Automatic check: a stitch call succeeded, the distractor was excluded, the answer names it."""
    stitches = [s.get("result", {}) for s in res["steps"] if s.get("action") == "stitch_images"]
    ok = [r for r in stitches if isinstance(r, dict) and r.get("status") == "OK"]
    out = {"stitched": bool(ok), "output": ok[-1]["output"] if ok else None}
    ans = res.get("final_answer", "")
    if task["kind"] == "stitch_boat":
        key = _answer_key()
        distractor = next((k for k, v in key.items() if v.startswith("newspaper")), None)
        excluded = {Path(e["path"]).name for r in ok for e in r.get("excluded", [])}
        used = {Path(p).name for r in ok for p in r.get("used_order", [])}
        out["distractor"] = distractor
        out["distractor_excluded"] = distractor in excluded or (bool(used) and distractor not in used)
        out["all_boats_used"] = all(k in used for k, v in key.items() if v.startswith("boat"))
        out["answer_mentions_distractor"] = bool(distractor) and Path(distractor).stem in ans
        out["success"] = out["stitched"] and out["distractor_excluded"] and out["all_boats_used"]
        if "品質" in task["question"]:
            # a quality verdict must come from a measurement of the stitched file, not from the model's imagination
            outs = {Path(r["output"]).name for r in ok}
            out["quality_measured"] = any(s.get("action") == "analyze_image" and isinstance(s.get("action_input"), dict)
                                          and Path(str(s["action_input"].get("path", ""))).name in outs
                                          for s in res["steps"])
            out["success"] = out["success"] and out["quality_measured"]
    elif task["kind"] == "stitch_map":
        out["mode"] = ok[-1].get("mode_used") if ok else None
        out["success"] = bool(ok) and str(out["mode"]).startswith("scans")
    return out


def check_fetch(task: dict, res: dict) -> dict:
    acts = res["actions"]
    out = {"fetched": "fetch_image" in acts}
    if task["kind"] == "fetch_split_stitch":
        out["split"] = any(s.get("action") == "edit_image" and isinstance(s.get("action_input"), dict)
                           and "split" in str(s["action_input"].get("operation", "")) for s in res["steps"])
        out["stitched"] = any(s.get("action") == "stitch_images" and s.get("result", {}).get("status") == "OK"
                              for s in res["steps"])
        out["license_cited"] = bool(re.search(r"CC|授權|license|作者", res.get("final_answer", ""), re.I))
        # the re-stitched panorama must cover most of the original width (re-splitting a single view does not count)
        fetched = [s["result"] for s in res["steps"] if s.get("action") == "fetch_image"
                   and isinstance(s.get("result"), dict) and "width" in s["result"]]
        pano = [s["result"] for s in res["steps"] if s.get("action") == "stitch_images"
                and isinstance(s.get("result"), dict) and s["result"].get("status") == "OK"]
        out["width_ratio_vs_original"] = round(pano[-1]["size"][0] / fetched[0]["width"], 2) if pano and fetched else None
        out["analyzed"] = "analyze_image" in acts          # the question asks to analyse quality first
        out["success"] = (out["fetched"] and out["split"] and out["stitched"] and out["analyzed"]
                          and (out["width_ratio_vs_original"] or 0) >= 0.6)
    else:
        out["analyzed"] = "analyze_image" in acts
        edits = [s["result"] for s in res["steps"] if s.get("action") == "edit_image" and isinstance(s.get("result"), dict)
                 and "metrics_after" in s["result"]]
        first = next((s["result"] for s in res["steps"] if s.get("action") == "analyze_image"
                      and isinstance(s.get("result"), dict) and "brightness_mean" in s["result"]), None)
        dark = bool(first) and (first["brightness_mean"] < 80 or first["contrast_std"] < 40)
        if edits and first:
            last = edits[-1]["metrics_after"]
            out["brightness_before_after"] = [first["brightness_mean"], last["brightness_mean"]]
            out["contrast_before_after"] = [first["contrast_std"], last["contrast_std"]]
            out["improved"] = last["brightness_mean"] > first["brightness_mean"] or last["contrast_std"] > first["contrast_std"] + 2
        else:
            out["improved"] = not dark
        out["success"] = out["fetched"] and out["analyzed"] and out["improved"]
    return out


# ----------------------------------------------------------------------------- cache experiment
CACHE_Q = FETCH_TASKS[0]["question"]
CACHE_Q_PARAPHRASE = ("上網抓一張香港維多利亞港（Victoria Harbour Hong Kong）的全景照，分析畫質後切成 3 張有重疊的照片模擬相機橫移，"
                      "再拼回全景，比較拼接結果和原圖的尺寸、清晰度，並寫出作者與授權。")


def run_cache_experiment(llm, n_nocache: int = 2, style: str = "few_shot", tool_names=Q2_TOOL_NAMES_9) -> tuple:
    """Same question under: no cache (x n) -> cache cold -> cache warm -> paraphrased question (warm tools)."""
    rows, runs = [], []
    cache = AgentCache("q2_cache_experiment")
    cache.clear()

    def one(label, cache_obj, q):
        agent = make_agent(llm, tool_names, style=style, cache=cache_obj, verbose=False)
        if cache_obj is not None:
            cache_obj.reset_stats()
        r = agent.run(q)
        runs.append({**r, "condition": label})
        row = {"condition": label, "total_s": r["total_time"], "llm_s": r["llm_time"], "tool_s": r["tool_time"],
               "steps": r["n_steps"], "llm_calls_cached": r["llm_cache_hits"],
               "tool_calls_cached": r["tool_cache_hits"], "n_actions": r["n_actions"],
               "success": check_fetch(FETCH_TASKS[0], r)["success"], "final_answer": r["final_answer"]}
        rows.append(row)
        print(f"[{label:22s}] total {row['total_s']:6.1f}s | LLM {row['llm_s']:6.1f}s | tools {row['tool_s']:5.1f}s | "
              f"steps {row['steps']} | cached LLM {row['llm_calls_cached']}/{row['steps']} "
              f"tools {row['tool_calls_cached']}/{row['n_actions']} | success {row['success']}")
    for i in range(n_nocache):
        one(f"no cache #{i + 1}", None, CACHE_Q)
    one("cache (cold)", cache, CACHE_Q)
    one("cache (warm)", cache, CACHE_Q)
    one("paraphrase (warm tools)", cache, CACHE_Q_PARAPHRASE)
    df = pd.DataFrame(rows)
    base = df[df["condition"].str.startswith("no cache")]["final_answer"].iloc[0]
    df["same_answer_as_no_cache"] = df["final_answer"] == base
    return df, runs


def cache_invalidation_demo() -> pd.DataFrame:
    """Tool-cache correctness: hit on repeat, miss after the input file changes, TTL for live data."""
    cache = AgentCache("q2_invalidation", use_llm=False)
    cache.clear()
    tmp = WORK_DIR / "cache_probe.jpg"
    shutil.copy(resolve_path(boat_paths()[0]), tmp)
    rows = []

    def call(label, name, args):
        r, info = call_tool(name, args, cache)
        rows.append({"step": label, "function": name, "latency_s": round(info["latency"], 3), "cache_hit": info["cached"],
                     "brightness": r.get("brightness_mean") if isinstance(r, dict) else None})
    call("1st call", "analyze_image", {"path": rel(tmp)})
    call("same call again", "analyze_image", {"path": rel(tmp)})
    img = imread(tmp)
    from .tools import imwrite
    time.sleep(1.1)
    imwrite(tmp, (img * 0.6).astype(np.uint8))                      # the file content changes
    call("after file changed", "analyze_image", {"path": rel(tmp)})
    call("again (new version)", "analyze_image", {"path": rel(tmp)})
    call("live data, 1st", "get_local_time", {"city": "倫敦"})
    call("live data, again", "get_local_time", {"city": "倫敦"})
    return pd.DataFrame(rows)


def plot_cache(df: pd.DataFrame, show: bool = True):
    import matplotlib.pyplot as plt
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [2, 1.2]})
    ax = axes[0]
    y = np.arange(len(df))
    ax.barh(y, df["llm_s"], color="#4C72B0", label="LLM reasoning")
    ax.barh(y, df["tool_s"], left=df["llm_s"], color="#55A868", label="function execution")
    other = (df["total_s"] - df["llm_s"] - df["tool_s"]).clip(lower=0)
    ax.barh(y, other, left=df["llm_s"] + df["tool_s"], color="#BBBBBB", label="other (prompt build, image load)")
    for i, r in df.iterrows():
        ax.text(r["total_s"] + 0.5, i, f"{r['total_s']:.1f}s  (LLM hits {r['llm_calls_cached']}/{r['steps']}, "
                                       f"tool hits {r['tool_calls_cached']}/{r['n_actions']})", va="center", fontsize=8.5)
    ax.set_yticks(y, df["condition"])
    ax.invert_yaxis()
    ax.set_xlabel("seconds")
    ax.set_xlim(0, df["total_s"].max() * 1.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)   # below the axis: never covers a bar label
    ax.set_title("Same task with / without cache")
    ax = axes[1]
    base = df[df["condition"].str.startswith("no cache")]["total_s"].mean()
    sp = base / df["total_s"].clip(lower=1e-3)
    b = ax.bar(range(len(df)), sp, color=["#999999" if c.startswith("no cache") else "#DD8452" for c in df["condition"]])
    ax.bar_label(b, fmt="%.1fx", fontsize=8)
    ax.set_xticks(range(len(df)), [c.replace(" (", "\n(") for c in df["condition"]], fontsize=8)
    ax.set_title("Speed-up vs. mean no-cache time")
    return save_fig("Q2_cache_comparison", fig, show=show)


# ----------------------------------------------------------------------------- voice conversation
def speakable(text: str, limit: int = 220) -> str:
    """Make an answer suitable for TTS: drop markdown, file paths, URLs and long JSON-ish parts."""
    t = re.sub(r"https?://\S+", "", text or "")
    # drop the whole clause that contains a file path ("…，現存於 Outputs/x.jpg。" -> "…。")
    t = re.sub(r"[^。，,；;！!？?\n]*(?:Outputs|Data)/[\w/\-.]+[^。，,；;！!？?\n]*[。，,；;]?", "", t)
    t = re.sub(r"[，,；;]\s*$", "。", t.strip())
    t = re.sub(r"[，,；;]\s*(?=[。.!！])", "", t)
    t = re.sub(r"[*#`>|_]+", "", t)
    t = re.sub(r"\$[^$]*\$", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > limit:
        cut = max(t.rfind("。", 0, limit), t.rfind("，", 0, limit))
        t = t[:cut + 1 if cut > 40 else limit] + "（詳細內容請看文字回覆）"
    return t


class VoiceAgent:
    """Spoken multi-turn conversation: audio -> speech_to_text (#11) -> ReAct agent (11 functions)
    -> text_to_speech (#10) -> audio.  The agent keeps the conversation history."""

    def __init__(self, llm, style: str = "few_shot", cache=None, voice: str = "zh-TW-HsiaoChenNeural",
                 verbose: bool = True):
        self.agent = ReActAgent(llm, ALL_TOOL_NAMES_11, style=style, cache=cache, verbose=verbose, max_steps=10,
                                extra_instructions=WORKSPACE_NOTE + "\n這是語音對話：Final Answer 要口語化、簡短（3 句以內），"
                                                                     "不要列出檔案路徑或 Markdown 格式。", remind=True)
        self.voice = voice
        self.turns: List[dict] = []

    def turn(self, audio_path: Optional[str] = None, text: Optional[str] = None) -> dict:
        t0 = time.perf_counter()
        stt = None
        if audio_path:
            stt, _ = call_tool("speech_to_text", {"audio_path": audio_path})
            text = stt.get("text", "")
            print(f"🎤 (speech_to_text {stt.get('asr_seconds', 0)}s) 使用者說：{text}")
        res = self.agent.chat(text)
        say = speakable(res["final_answer"])
        tts, _ = call_tool("text_to_speech", {"text": say, "voice": self.voice,
                                              "output_name": f"reply_{len(self.turns) + 1}_{int(time.time())}"})
        print(f"🔊 (text_to_speech) 助理說：{say}")
        rec = {"turn": len(self.turns) + 1, "user_audio": audio_path, "transcript": text, "answer": res["final_answer"],
               "spoken": say, "reply_audio": tts.get("audio_path"), "actions": res["actions"],
               "seconds": time.perf_counter() - t0, "run": res}
        self.turns.append(rec)
        return rec

    def reset(self):
        self.agent.reset()
        self.turns = []


USER_TURNS = [
    "你好，請幫我把船的那組照片拼成一張全景圖。",
    "拼好的那張全景清不清楚？如果對比不夠，就幫我增強一下。",
    "謝謝！順便問一下，台北明天會下雨嗎？",
]


def synthesize_user_turns(texts=USER_TURNS, voice: str = "zh-TW-HsiaoYuNeural") -> List[str]:
    """Simulated user speech (a different voice) so the demo is reproducible without a microphone."""
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, t in enumerate(texts, 1):
        r, _ = call_tool("text_to_speech", {"text": t, "voice": voice, "output_name": f"user_turn_{i}"})
        if "audio_path" not in r:
            raise RuntimeError(f"text_to_speech failed: {r}")
        dst = VOICE_DIR / f"user_turn_{i}.mp3"
        shutil.copy(resolve_path(r["audio_path"]), dst)
        paths.append(rel(dst))
    return paths


def plot_voice_conversation(turns: List[dict], show: bool = True):
    cards = []
    for t in turns:
        body = (f"🎤 user audio : {t['user_audio']}\n📝 transcript (speech_to_text): {t['transcript']}\n"
                f"🔧 functions   : {' -> '.join(t['actions'])}\n💬 answer      : {t['answer']}\n"
                f"🔊 reply audio (text_to_speech): {t['reply_audio']}\n⏱ {t['seconds']:.1f}s")
        cards.append((f"Turn {t['turn']}", body))
    return render_cards(cards, "Q2_voice_conversation", width=115, max_lines=14, show=show)


def launch_voice_ui(voice_agent: VoiceAgent, port: int = 7871, share: bool = False):
    """Gradio UI: talk to the agent with the microphone (or type)."""
    import gradio as gr

    def respond(audio, text, history):
        history = history or []
        rec = voice_agent.turn(audio_path=audio if audio else None, text=None if audio else text)
        history += [{"role": "user", "content": rec["transcript"]},
                    {"role": "assistant", "content": rec["answer"]}]
        img = None
        for s in reversed(rec["run"]["steps"]):
            if s.get("image_paths"):
                img = str(resolve_path(s["image_paths"][0]))
                break
        return history, str(resolve_path(rec["reply_audio"])), img, None, ""

    with gr.Blocks(title="Week 12 multimodal voice agent") as demo:
        gr.Markdown("## 多模態語音 Agent（STT → ReAct + 11 functions → TTS）")
        with gr.Row():
            with gr.Column(scale=3):
                try:
                    chat = gr.Chatbot(type="messages", height=420)
                except TypeError:
                    chat = gr.Chatbot(height=420)
                mic = gr.Audio(sources=["microphone", "upload"], type="filepath", label="說話 / 上傳音檔")
                txt = gr.Textbox(label="或直接輸入文字")
                btn = gr.Button("送出", variant="primary")
            with gr.Column(scale=2):
                out_audio = gr.Audio(label="助理語音回覆", autoplay=True)
                out_img = gr.Image(label="最近一次觀看/產生的圖片")
        btn.click(respond, [mic, txt, chat], [chat, out_audio, out_img, mic, txt])
    demo.launch(server_port=port, share=share, inline=False, prevent_thread_lock=True)
    print(f"Voice UI: http://127.0.0.1:{port}")
    return demo


def save_all(rows: List[dict], runs: List[dict]):
    save_runs(runs, OUT_DIR / "q2_runs.json")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "q2_summary.csv", index=False)
    print("[saved] Outputs/q2_summary.csv")
    return df
