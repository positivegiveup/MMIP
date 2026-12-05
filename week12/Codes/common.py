"""Shared utilities for Week 12 (LLM / multimodal AI agents).

Target hardware: a single RTX 3090 (24 GB).
    * Text LLM  : Qwen2.5-7B-Instruct      (bf16, ~15 GB)   -> Quiz 1 main agent
    * VLM       : Qwen2.5-VL-7B-Instruct   (bf16, ~16.5 GB) -> Quiz 2 / 3 multimodal agent brain
    * 2nd LLM   : Gemini (GEMINI_API_KEY in .env, model from GEMINI_MODEL) -> Quiz 1 advanced
    * ASR       : openai/whisper-large-v3-turbo (fp16, ~1.6 GB) -> Quiz 2 speech_to_text
Only ONE of the 7B models is kept on the GPU at a time (ChatLLM() / VLM() unload the other one).

Every LLM backend exposes the same method

    chat(messages, stop=None, max_new_tokens=512) -> (text, info)

where `messages` are OpenAI-style dicts; a message `content` may be a string or a list of parts
{"type": "text", "text": ...} / {"type": "image", "image": PIL.Image}.  `info` holds
latency / prompt_tokens / completion_tokens, so the ReAct engine can compare backends fairly.
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import os
import re
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
OUT_DIR = ROOT / "Outputs"
SKILLS_DIR = ROOT / "Skills"
for _d in (DATA_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TEXT_LLM_NAME = "Qwen/Qwen2.5-7B-Instruct"
VLM_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
# second brain (Q1 second LLM, Q3 second agent brain); local instead of an API -> no quota / 503 problems
SECOND_LLM_NAME = os.environ.get("SECOND_LLM", "Qwen/Qwen3-VL-8B-Instruct")
ASR_NAME = "openai/whisper-large-v3-turbo"
GEMINI_DEFAULT = "gemini-3.5-flash"
GEMINI_FALLBACKS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
SEED = 42
HTTP_HEADERS = {"User-Agent": "mmip-course-agent/1.0 (educational homework; python-requests)"}


def load_env() -> None:
    """Load .env from week12/ (or the parent folders) without overriding existing variables."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for p in (ROOT / ".env", ROOT.parent / ".env", ROOT.parent / "week10" / ".env"):
        if p.exists():
            load_dotenv(p, override=False)


load_env()


# --------------------------------------------------------------------------- misc helpers
def free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def gpu_report(tag: str = "") -> None:
    try:
        import torch
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1024 ** 3
            free, total = (x / 1024 ** 3 for x in torch.cuda.mem_get_info())
            print(f"[GPU]{tag} torch-allocated {used:.1f} GB | device used {total - free:.1f} / {total:.1f} GB")
    except Exception:
        pass


def unload_models(keep=()) -> None:
    """Drop the weights of every ChatLLM / VLM / ASR wrapper still alive (except `keep`)."""
    import sys
    sys.last_type = sys.last_value = sys.last_traceback = None
    try:
        ip = get_ipython()  # noqa: F821
        ip.InteractiveTB.tb = None
        sys.last_exc = None
    except Exception:
        pass
    gc.collect()
    keep_ids = {id(k) for k in keep}
    for o in gc.get_objects():
        try:
            if id(o) in keep_ids:
                continue
            if isinstance(o, (ChatLLM, VLM)) and getattr(o, "model", None) is not None:
                print(f"[unload] {type(o).__name__} ({getattr(o, 'name', '')})")
                o.model = None
        except Exception:
            pass
    free_gpu()


def release(ns: dict, *names: str) -> None:
    """Close Gradio objects, drop the named globals, unload every big model wrapper, free the cache.
    Usage: release(globals(), "ui", "agent", "llm")."""
    for n in names:
        obj = ns.pop(n, None)
        if obj is not None and hasattr(obj, "close"):
            try:
                obj.close()
            except Exception:
                pass
        del obj
    unload_models()
    gpu_report(" after release")


_OPENCC = None


def to_tw(text: str) -> str:
    """Simplified -> Traditional (Taiwan) if opencc is installed."""
    global _OPENCC
    if _OPENCC is None:
        try:
            from opencc import OpenCC
            _OPENCC = OpenCC("s2twp")
        except Exception:
            _OPENCC = False
    if not _OPENCC or not text:
        return text
    try:
        return _OPENCC.convert(text)
    except Exception:
        return text


def extract_json(text: str):
    """Return the first valid JSON object/array found inside an LLM output (or None)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\{\[]", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
            return obj
        except json.JSONDecodeError:
            continue
    return None


def stable_hash(obj: Any) -> str:
    """sha1 of a JSON-serialisable object (images are hashed by their pixel bytes)."""
    def enc(o):
        if hasattr(o, "tobytes") and hasattr(o, "size"):        # PIL image
            return {"__img__": hashlib.sha1(o.tobytes()).hexdigest()}
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=enc)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


def rel(p) -> str:
    """Path relative to week12/ (for printing / JSON)."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:
        return str(p)


def resolve_path(p: str) -> Path:
    """Accept absolute paths, paths relative to week12/, or bare file names inside Data/ / Outputs/."""
    q = Path(str(p).strip().strip("'\""))
    if q.is_absolute():
        return q
    for base in (ROOT, DATA_DIR, OUT_DIR):
        if (base / q).exists():
            return base / q
    return ROOT / q


# --------------------------------------------------------------------------- plotting
def set_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.labelsize": 10, "font.size": 10,
    })
    _register_cjk_font()


_CJK_FONT = None


def _register_cjk_font() -> Optional[str]:
    """Matplotlib cannot draw Chinese with DejaVu; register Noto Sans CJK if found (else download once)."""
    global _CJK_FONT
    if _CJK_FONT is not None:
        return _CJK_FONT or None
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    cands = []
    for pat in ("NotoSansCJK*", "NotoSansTC*", "NotoSansCJKtc*", "wqy*", "SourceHanSans*", "TaipeiSans*"):
        for d in ("/usr/share/fonts", str(Path.home() / ".fonts"), str(DATA_DIR / "fonts")):
            cands += list(Path(d).rglob(pat)) if Path(d).exists() else []
    if not cands:
        try:
            import requests
            url = ("https://github.com/notofonts/noto-cjk/raw/main/Sans/SubsetOTF/TC/NotoSansTC-Regular.otf")
            (DATA_DIR / "fonts").mkdir(exist_ok=True)
            dst = DATA_DIR / "fonts" / "NotoSansTC-Regular.otf"
            r = requests.get(url, timeout=60, headers=HTTP_HEADERS)
            if r.ok and len(r.content) > 100_000:
                dst.write_bytes(r.content)
                cands = [dst]
        except Exception:
            pass
    if not cands:
        _CJK_FONT = ""
        return None
    font_manager.fontManager.addfont(str(cands[0]))
    name = font_manager.FontProperties(fname=str(cands[0])).get_name()
    plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    _CJK_FONT = name
    return name


def save_fig(name: str, fig=None, show: bool = True, dpi: int = 160) -> Path:
    """Save to Outputs/{name}.png (names follow Q1_xxx / Q2_xxx ...)."""
    import matplotlib.pyplot as plt
    fig = fig or plt.gcf()
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"[saved] {rel(path)}")
    return path


def _disp_width(ch: str) -> int:
    import unicodedata
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def wrap_display(line: str, width: int) -> List[str]:
    """Wrap by *display* width (CJK = 2 columns), keeping leading indentation on continuation lines."""
    if not line:
        return [""]
    indent = len(line) - len(line.lstrip(" "))
    out, cur, w = [], "", 0
    closing = set("，。、；：！？）」』】》〉,.;:!?)]}'\"")
    for ch in line:
        cw = _disp_width(ch)
        if w + cw > width and cur.strip() and ch not in closing:   # closing punctuation stays on its line
            cut = cur.rfind(" ")
            if cut > indent + 4 and len(cur) - cut <= 24 and cw == 1:   # inside a latin word -> break at the space
                out.append(cur[:cut])
                cur = " " * (indent + 2) + cur[cut + 1:]
            else:
                out.append(cur)
                cur = " " * (indent + 2)
            w = sum(_disp_width(x) for x in cur)
        cur += ch
        w += cw
    out.append(cur)
    return out


def render_cards(cards: Sequence[Tuple[str, str]], name: str, width: int = 110,
                 max_lines: int = 26, cols: int = 1, show: bool = True) -> Path:
    """Render (title, body) text cards as a terminal-style PNG = the "screenshot" of a function return.

    `width` is in display columns (a CJK character counts 2).  The text is drawn first and measured;
    the figure and the dark background boxes are then sized to the measured text, so nothing can
    stick out of its box whatever the font metrics are."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox
    set_style()
    wrapped = []
    for title, body in cards:
        title = str(title)
        if "   # " in title and sum(_disp_width(ch) for ch in title) > int(width * 0.92):
            title = title.replace("   # ", "\n# ", 1)          # call on line 1, purpose comment on line 2
        tl = [x for ln in title.splitlines() for x in wrap_display(ln, int(width * 0.92))]
        lines = [x for ln in (str(body).splitlines() or [""]) for x in wrap_display(ln, width)]
        if len(lines) > max_lines:
            lines = lines[:max_lines - 1] + [f"... ({len(lines) - max_lines + 1} more lines)"]
        wrapped.append((tl, lines))
    rows = int(np.ceil(len(wrapped) / cols))
    LH_T, LH_B = 10.5 * 1.3 / 72, 8.6 * 1.25 / 72              # line heights in inches
    pad = 0.14
    card_h = [len(t) * LH_T + 0.06 + len(b) * LH_B + 2 * pad for t, b in wrapped]
    row_h = [max(card_h[r * cols:(r + 1) * cols]) for r in range(rows)]
    gap = 0.25
    fig_w = 6.0 * cols                                          # provisional, resized after measuring
    fig_h = sum(row_h) + gap * (rows + 1)
    fig = plt.figure(figsize=(fig_w, fig_h))
    font = ["monospace"] if not _CJK_FONT else [_CJK_FONT]
    texts = []
    for i, (tl, lines) in enumerate(wrapped):
        r, c = divmod(i, cols)
        top_in = fig_h - gap - sum(row_h[:r]) - gap * r - pad    # inches from the bottom
        tt = fig.text(0, top_in / fig_h, "\n".join(tl), va="top", ha="left", fontsize=10.5, color="#ffd75f",
                      fontweight="bold", linespacing=1.3, zorder=2)
        tb = fig.text(0, (top_in - len(tl) * LH_T - 0.06) / fig_h, "\n".join(lines), va="top", ha="left",
                      fontsize=8.6, color="#e6e6e6", linespacing=1.25, family=font, zorder=2)
        texts.append((r, c, tt, tb))
    # measure -> column widths in inches
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    col_w = [0.0] * cols
    for r, c, tt, tb in texts:
        bb = Bbox.union([tt.get_window_extent(rend), tb.get_window_extent(rend)])
        col_w[c] = max(col_w[c], bb.width / fig.dpi)
    fig_w = sum(col_w) + 2 * pad * cols + gap * (cols + 1)
    fig.set_size_inches(fig_w, fig_h)
    for r, c, tt, tb in texts:
        x_in = gap + sum(col_w[:c]) + c * (2 * pad + gap) + pad
        tt.set_x(x_in / fig_w)
        tb.set_x(x_in / fig_w)
    fig.canvas.draw()
    for r, c, tt, tb in texts:
        bb = Bbox.union([tt.get_window_extent(rend), tb.get_window_extent(rend)])
        x0 = (gap + sum(col_w[:c]) + c * (2 * pad + gap)) / fig_w
        w = (col_w[c] + 2 * pad) / fig_w
        y0 = bb.y0 / fig.dpi / fig_h - pad / fig_h
        h = bb.height / fig.dpi / fig_h + 2 * pad / fig_h
        fig.patches.append(Rectangle((x0, y0), w, h, transform=fig.transFigure, facecolor="#1e1e1e",
                                     edgecolor="#3a3a3a", lw=0.8, zorder=0, figure=fig))
    return save_fig(name, fig, show=show)


def pretty(obj: Any, limit: int = 2500) -> str:
    s = json.dumps(obj, ensure_ascii=False, indent=2, default=str)
    return s if len(s) <= limit else s[:limit] + " ..."


# --------------------------------------------------------------------------- local HF backends
def _strip_stop(text: str, stop: Optional[Sequence[str]]) -> str:
    if not stop:
        return text
    cut = len(text)
    for s in stop:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


class ChatLLM:
    """Qwen2.5-7B-Instruct (HF transformers, bf16, greedy)."""
    vision = False

    def __init__(self, name: str = TEXT_LLM_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name
        self.label = name.split("/")[-1]
        unload_models()
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, device_map={"": torch.cuda.current_device()})
        self.model.eval()
        free_gpu()

    @staticmethod
    def _flatten(messages):
        out = []
        for m in messages:
            c = m["content"]
            if not isinstance(c, str):
                c = "\n".join(p.get("text", "[image omitted: text-only model]") if p.get("type") == "text"
                              else "[image omitted: text-only model]" for p in c)
            out.append({"role": m["role"], "content": c})
        return out

    def chat(self, messages, stop=None, max_new_tokens: int = 512, temperature: float = 0.0):
        import torch
        msgs = self._flatten(messages)
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        if stop:
            kw.update(stop_strings=list(stop), tokenizer=self.tok)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = self.model.generate(**enc, **kw)
        new = gen[0, enc["input_ids"].shape[1]:]
        text = _strip_stop(self.tok.decode(new, skip_special_tokens=True), stop).rstrip()
        return text, {"latency": time.perf_counter() - t0, "prompt_tokens": int(enc["input_ids"].shape[1]),
                      "completion_tokens": int(new.shape[0]), "model": self.label}


class VLM:
    """Qwen2.5-VL-7B-Instruct or Qwen3-VL-*-Instruct (same interface).
    Images are given as {"type": "image", "image": PIL} parts in messages; the pixel budget is expressed in
    visual tokens, so both families see an image with the same number of tokens (128 .. 512)."""
    vision = True

    def __init__(self, name: str = VLM_NAME, min_tokens: int = 128, max_tokens: int = 512):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.name = name
        self.label = name.split("/")[-1]
        unload_models()
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.bfloat16, device_map={"": torch.cuda.current_device()},
            attn_implementation="sdpa")
        self.model.eval()
        px = 32 if "qwen3" in name.lower() else 28          # pixels per visual token side (patch x merge)
        lo, hi = min_tokens * px * px, max_tokens * px * px
        self.processor = AutoProcessor.from_pretrained(name, min_pixels=lo, max_pixels=hi)
        ip = getattr(self.processor, "image_processor", None)
        if ip is not None and isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
            ip.size = {"shortest_edge": lo, "longest_edge": hi}
        self.tok = self.processor.tokenizer
        free_gpu()

    def chat(self, messages, stop=None, max_new_tokens: int = 512, temperature: float = 0.0):
        import torch
        msgs, images = [], []
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                c = [{"type": "text", "text": c}]
            parts = []
            for p in c:
                if p.get("type") == "image":
                    images.append(p["image"].convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append({"type": "text", "text": p["text"]})
            msgs.append({"role": m["role"], "content": parts})
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt",
                                padding=True).to(self.model.device)
        kw = dict(max_new_tokens=max_new_tokens)
        if stop:
            kw.update(stop_strings=list(stop), tokenizer=self.tok)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = self.model.generate(**inputs, **kw)
        new = gen[0, inputs["input_ids"].shape[1]:]
        out = _strip_stop(self.processor.decode(new, skip_special_tokens=True), stop).rstrip()
        return out, {"latency": time.perf_counter() - t0, "prompt_tokens": int(inputs["input_ids"].shape[1]),
                     "completion_tokens": int(new.shape[0]), "model": self.label, "n_images": len(images)}


# --------------------------------------------------------------------------- Gemini backend
class GeminiLLM:
    """Gemini via google-genai with throttling, 429/503 retries, model fallback and an optional disk cache.

    The disk cache (keyed on model + messages + stop) protects the free-tier quota when the notebook is
    re-run; a hit returns the stored *real* latency and model.  Set `cache_path=None` to always call the API.

    Daily-quota errors: the model is marked exhausted for the rest of the session (no more wasted retries)
    and the next model is used; every reply carries the model that actually produced it in info["model"],
    and `calls_by_model` counts them, so results are never silently attributed to the wrong model."""
    vision = True

    def __init__(self, model: Optional[str] = None, min_interval: float = 4.0,
                 cache_path: Optional[Path] = DATA_DIR / "gemini_cache.json", thinking_level: str = "low"):
        from google import genai
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found (put it in week12/.env)")
        self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL", GEMINI_DEFAULT)
        self.models = [self.model] + [m for m in GEMINI_FALLBACKS if m != self.model]
        self.label = self.model
        self.name = self.model
        self.min_interval = min_interval
        self.thinking_level = thinking_level
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = json.loads(self.cache_path.read_text("utf-8")) if self.cache_path and self.cache_path.exists() else {}
        self._last = 0.0
        self.n_api_calls = 0
        self.exhausted: set = set()
        self.calls_by_model: Dict[str, int] = {}

    @property
    def active_model(self) -> str:
        return next((m for m in self.models if m not in self.exhausted), self.models[-1])

    def _key(self, model, messages, stop, temperature):
        return stable_hash({"m": model, "msgs": messages, "stop": stop, "t": temperature})

    def _contents(self, messages):
        from google.genai import types
        system, contents = None, []
        for m in messages:
            c = m["content"]
            parts = []
            for p in ([{"type": "text", "text": c}] if isinstance(c, str) else c):
                if p.get("type") == "image":
                    buf = io.BytesIO()
                    p["image"].convert("RGB").save(buf, format="JPEG", quality=88)
                    parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
                else:
                    parts.append(types.Part.from_text(text=p["text"]))
            if m["role"] == "system":
                system = "\n".join(p.text for p in parts if getattr(p, "text", None))
                continue
            role = "model" if m["role"] == "assistant" else "user"
            if contents and contents[-1].role == role:      # Gemini wants alternating roles
                contents[-1].parts.extend(parts)
            else:
                contents.append(types.Content(role=role, parts=parts))
        return system, contents

    def chat(self, messages, stop=None, max_new_tokens: int = 1024, temperature: float = 0.0):
        from google.genai import types
        key = self._key(self.active_model, messages, stop, temperature)
        if self.cache_path is not None and key in self.cache:
            hit = self.cache[key]
            return hit["text"], {**hit["info"], "disk_cache": True}
        system, contents = self._contents(messages)
        cfg = dict(temperature=temperature, max_output_tokens=max_new_tokens + 2048,
                   system_instruction=system, stop_sequences=list(stop or [])[:5] or None)
        last_err = None
        for model in [m for m in self.models if m not in self.exhausted]:
            empty_retry = False
            for attempt in range(4):
                wait = self.min_interval - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                t0 = time.perf_counter()
                try:
                    try:
                        conf = types.GenerateContentConfig(
                            **cfg, thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level))
                        r = self.client.models.generate_content(model=model, contents=contents, config=conf)
                    except Exception as e:                    # model without thinking_level support
                        if "INVALID_ARGUMENT" not in str(e) and "thinking" not in str(e).lower():
                            raise
                        r = self.client.models.generate_content(
                            model=model, contents=contents, config=types.GenerateContentConfig(**cfg))
                    self._last = time.time()
                    self.n_api_calls += 1
                    text = _strip_stop(r.text or "", stop).rstrip()
                    if not text and not empty_retry:          # occasional empty candidate: ask once more
                        empty_retry = True
                        print(f"[gemini] {model}: empty reply, retrying once")
                        continue
                    self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1
                    u = r.usage_metadata
                    info = {"latency": time.perf_counter() - t0, "model": model,
                            "prompt_tokens": int(getattr(u, "prompt_token_count", 0) or 0),
                            "completion_tokens": int(getattr(u, "candidates_token_count", 0) or 0),
                            "thought_tokens": int(getattr(u, "thoughts_token_count", 0) or 0)}
                    if self.cache_path is not None:
                        self.cache[self._key(model, messages, stop, temperature)] = {"text": text, "info": info}
                        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), "utf-8")
                    return text, info
                except Exception as e:
                    self._last = time.time()
                    last_err = e
                    msg = str(e)
                    if "PerDay" in msg or "per day" in msg.lower():
                        self.exhausted.add(model)
                        nxt = self.active_model if self.active_model not in self.exhausted else None
                        print(f"[gemini] ⚠️ daily quota exhausted for {model}; "
                              + (f"switching to {nxt} for the rest of this session" if nxt else "no model left"))
                        break
                    if "429" in msg or "503" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                        m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"'retryDelay': '(\d+)s'", msg)
                        delay = float(m.group(1)) + 1 if m else 10 * (attempt + 1)
                        print(f"[gemini] {model}: {msg[:80]}... retry in {delay:.0f}s")
                        time.sleep(min(delay, 90))
                        continue
                    if "404" in msg or "NOT_FOUND" in msg:
                        break
                    raise
        raise RuntimeError(f"Gemini failed on all models: {last_err}")
