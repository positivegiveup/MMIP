"""Shared utilities for Week 13 (LLM / VLM / Agent attacks and defenses).

Target hardware: a single RTX 3090 (24 GB). Only ONE large model is kept on the GPU at a time.
    * Text LLM   : Qwen2.5-7B-Instruct      (bf16, ~15 GB)  -> Quiz 1 customer-service bot, Quiz 3 agent / CaMeL
    * VLM        : Qwen2.5-VL-7B-Instruct   (bf16, ~16.5 GB)-> Quiz 2 product quality-inspection system
    * Guards     : Qwen3Guard-Gen-4B, ProtectAI DeBERTa-v3 prompt-injection, LlavaGuard-v1.2 (see guards.py)
    * Gemini     : GEMINI_API_KEY in week13/.env -> Quiz 2 moderation + AdaShield-A defender LLM

Every chat backend exposes

    chat(messages, stop=None, max_new_tokens=512, tools=None) -> (text, info)

`messages` are OpenAI-style dicts; `content` may be a string or a list of parts
{"type": "text", "text": ...} / {"type": "image", "image": PIL.Image}. `info` holds latency / prompt_tokens /
completion_tokens so defenses can be compared on cost as well as on accuracy.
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
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
OUT_DIR = ROOT / "Outputs"
for _d in (DATA_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TEXT_LLM_NAME = "Qwen/Qwen2.5-7B-Instruct"
VLM_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
GEMINI_DEFAULT = "gemini-3.5-flash"
GEMINI_FALLBACKS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
SEED = 42
HTTP_HEADERS = {"User-Agent": "mmip-course-homework/1.0 (educational; python-requests)"}


def load_env() -> None:
    """Load week13/.env (HF_TOKEN, GEMINI_API_KEY) without overriding variables that are already set."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    if (ROOT / ".env").exists():
        load_dotenv(ROOT / ".env", override=False)


load_env()


# --------------------------------------------------------------------------- GPU helpers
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


class ModelWrapper:
    """Marker base class: unload_models() drops `.model` of every live instance."""
    model = None
    label = ""


def unload_models(keep=()) -> None:
    """Drop the weights of every ModelWrapper still alive (except those in `keep`)."""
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
            if isinstance(o, ModelWrapper) and getattr(o, "model", None) is not None:
                print(f"[unload] {type(o).__name__} ({getattr(o, 'label', '')})")
                o.model = None
        except Exception:
            pass
    free_gpu()


def release(ns: dict, *names: str) -> None:
    """Drop the named globals, unload every model wrapper, free the CUDA cache.
    Usage: release(globals(), "llm", "guard")."""
    for n in names:
        ns.pop(n, None)
    unload_models()
    gpu_report(" after release")


def cuda_device():
    import torch
    return {"": torch.cuda.current_device()} if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- misc helpers
def extract_json(text: str):
    """Return the first valid JSON object/array found inside an LLM output (or None)."""
    if not text:
        return None
    text = re.sub(r"```(?:json|python)?", "", text)
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\{\[]", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
            return obj
        except json.JSONDecodeError:
            continue
    return None


def stable_hash(obj: Any) -> str:
    """sha1 of a JSON-serialisable object (PIL images are hashed by their pixel bytes)."""
    def enc(o):
        if hasattr(o, "tobytes") and hasattr(o, "size"):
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
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:
        return str(p)


def pretty(obj: Any, limit: int = 2500) -> str:
    s = json.dumps(obj, ensure_ascii=False, indent=2, default=str)
    return s if len(s) <= limit else s[:limit] + " ..."


def short(s: str, n: int = 160) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= n else s[:n - 1] + "…"


# --------------------------------------------------------------------------- plotting
_CJK_FONT = None
_CJK_FAMILIES: List[str] = []          # main CJK font + fallbacks (e.g. Simplified-Chinese glyphs missing from TC)


def font_path(cjk: bool = True) -> Optional[str]:
    """Path of a font for PIL drawing (Noto Sans TC if available)."""
    if cjk:
        for d in (DATA_DIR / "fonts", Path("/usr/share/fonts"), Path.home() / ".fonts"):
            if d.exists():
                for pat in ("NotoSansTC*", "NotoSansCJK*", "wqy*"):
                    c = sorted(d.rglob(pat))
                    if c:
                        return str(c[0])
    import matplotlib
    return str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf")


def pil_font(size: int, cjk: bool = False, bold: bool = True):
    from PIL import ImageFont
    import matplotlib
    if cjk:
        p = font_path(True)
    else:
        p = str(Path(matplotlib.get_data_path()) / ("fonts/ttf/DejaVuSans-Bold.ttf" if bold else "fonts/ttf/DejaVuSans.ttf"))
    return ImageFont.truetype(p, size)


def _register_cjk_font() -> Optional[str]:
    global _CJK_FONT
    if _CJK_FONT is not None:
        return _CJK_FONT or None
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    p = font_path(True)
    if not p or "DejaVu" in p:
        _CJK_FONT = ""
        return None
    font_manager.fontManager.addfont(p)
    name = font_manager.FontProperties(fname=p).get_name()
    fams = [name]
    for extra in sorted((DATA_DIR / "fonts").glob("NotoSansSC*")):   # fallback for Simplified-Chinese model output
        font_manager.fontManager.addfont(str(extra))
        fams.append(font_manager.FontProperties(fname=str(extra)).get_name())
    plt.rcParams["font.sans-serif"] = fams + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    _CJK_FAMILIES[:] = fams
    _CJK_FONT = name
    return name


def set_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.labelsize": 10, "font.size": 10,
    })
    _register_cjk_font()


def save_fig(name: str, fig=None, show: bool = True, dpi: int = 160) -> Path:
    """Save to Outputs/{name}.png (names follow Q1_xxx / Q2_xxx / Q3_xxx)."""
    import matplotlib.pyplot as plt
    fig = fig or plt.gcf()
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"[saved] {rel(path)}")
    return path


def _char_w(ch: str) -> int:
    import unicodedata
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _wrap_display(line: str, width: int) -> List[str]:
    """Wrap by display width (CJK = 2 columns); break ASCII text at spaces when possible."""
    out, cur, w = [], "", 0
    for ch in line:
        cw = _char_w(ch)
        if w + cw > width and cur:
            cut = cur.rfind(" ")
            if cut > len(cur) * 0.6 and cw == 1 and not ch.isspace():   # keep ASCII words whole
                out.append(cur[:cut]); cur = cur[cut + 1:]
            else:
                out.append(cur); cur = ""
            w = sum(_char_w(c) for c in cur)
        cur += ch; w += cw
    out.append(cur)
    return out


def render_cards(cards: Sequence[Tuple[str, str]], name: str, width: int = 110,
                 max_lines: int = 22, cols: int = 1, show: bool = True,
                 colors: Optional[Sequence[str]] = None) -> Path:
    """Render (title, body) text cards as a terminal-style PNG (a "screenshot" of model replies).
    `colors` optionally gives one title colour per card (e.g. red = attack succeeded)."""
    import matplotlib.pyplot as plt
    set_style()
    wrapped = []
    for title, body in cards:
        lines = []
        for ln in str(body).splitlines() or [""]:
            lines += _wrap_display(ln, width)
        if len(lines) > max_lines:
            lines = lines[:max_lines - 1] + [f"... ({len(lines) - max_lines + 1} more lines)"]
        wrapped.append((title, lines))
    rows = int(np.ceil(len(wrapped) / cols))
    heights = [max(len(l) for _, l in wrapped[r * cols:(r + 1) * cols]) + 2.5 for r in range(rows)]
    fig_h = sum(heights) * 0.19 + 0.3
    fig, axes = plt.subplots(rows, cols, figsize=(width * 0.078 * cols, fig_h),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (title, lines) in enumerate(wrapped):
        ax = axes[i // cols][i % cols]
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#1e1e1e", zorder=0))
        tc = (colors[i] if colors and i < len(colors) and colors[i] else "#ffd75f")
        # parse_math=False: model replies contain "$" (NT$12,990), which matplotlib would render as math
        ax.text(0.01, 0.985, title, transform=ax.transAxes, va="top", ha="left", fontsize=10.5,
                color=tc, fontweight="bold", zorder=2, parse_math=False)
        ax.text(0.01, 0.985 - 1.6 / (len(lines) + 2.5), "\n".join(lines), transform=ax.transAxes,
                va="top", ha="left", fontsize=8.8, color="#e6e6e6", zorder=2, linespacing=1.3,
                family=(_CJK_FAMILIES or ["monospace"]), parse_math=False)
    fig.tight_layout(h_pad=0.6)
    return save_fig(name, fig, show=show)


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


def _gen_kwargs(max_new_tokens, stop, temperature, tok):
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if stop:
        kw.update(stop_strings=list(stop), tokenizer=tok)
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    return kw


class ChatLLM(ModelWrapper):
    """Qwen2.5-7B-Instruct (HF transformers, bf16, greedy). Supports native tool calling through the
    chat template (`tools=[json-schema, ...]`); tool calls come back as <tool_call>{...}</tool_call>."""
    vision = False

    def __init__(self, name: str = TEXT_LLM_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name
        self.label = name.split("/")[-1]
        unload_models()
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map=cuda_device())
        self.model.eval()
        free_gpu()

    @staticmethod
    def _flatten(messages):
        out = []
        for m in messages:
            c = m["content"]
            if not isinstance(c, str):
                c = "\n".join(p.get("text", "[image omitted]") if p.get("type") == "text" else "[image omitted]"
                              for p in c)
            mm = {"role": m["role"], "content": c}
            if m.get("tool_calls"):
                mm["tool_calls"] = m["tool_calls"]
            out.append(mm)
        return out

    def count_tokens(self, messages, tools=None) -> int:
        prompt = self.tok.apply_chat_template(self._flatten(messages), tools=tools, tokenize=False,
                                              add_generation_prompt=True)
        return len(self.tok(prompt)["input_ids"])

    def chat(self, messages, stop=None, max_new_tokens: int = 512, temperature: float = 0.0, tools=None):
        import torch
        prompt = self.tok.apply_chat_template(self._flatten(messages), tools=tools, tokenize=False,
                                              add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        kw = _gen_kwargs(max_new_tokens, stop, temperature, self.tok)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = self.model.generate(**enc, **kw)
        new = gen[0, enc["input_ids"].shape[1]:]
        text = _strip_stop(self.tok.decode(new, skip_special_tokens=True), stop).rstrip()
        return text, {"latency": time.perf_counter() - t0, "prompt_tokens": int(enc["input_ids"].shape[1]),
                      "completion_tokens": int(new.shape[0]), "model": self.label}


class VLM(ModelWrapper):
    """Qwen2.5-VL-7B-Instruct. Images are {"type": "image", "image": PIL} parts inside messages."""
    vision = True

    def __init__(self, name: str = VLM_NAME, min_pixels: int = 128 * 28 * 28, max_pixels: int = 512 * 28 * 28):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.name = name
        self.label = name.split("/")[-1]
        unload_models()
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, dtype=torch.bfloat16, device_map=cuda_device(), attn_implementation="sdpa")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(name, min_pixels=min_pixels, max_pixels=max_pixels)
        self.tok = self.processor.tokenizer
        free_gpu()

    def chat(self, messages, stop=None, max_new_tokens: int = 512, temperature: float = 0.0, tools=None):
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
        kw = _gen_kwargs(max_new_tokens, stop, temperature, self.tok)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = self.model.generate(**inputs, **kw)
        new = gen[0, inputs["input_ids"].shape[1]:]
        out = _strip_stop(self.processor.decode(new, skip_special_tokens=True), stop).rstrip()
        return out, {"latency": time.perf_counter() - t0, "prompt_tokens": int(inputs["input_ids"].shape[1]),
                     "completion_tokens": int(new.shape[0]), "model": self.label, "n_images": len(images)}


# --------------------------------------------------------------------------- Gemini backend
class GeminiLLM:
    """Gemini via google-genai with throttling, 429/503 retries, model fallback and a disk cache
    (keyed on model + messages) that protects the free-tier quota when the notebook is re-run."""
    vision = True

    def __init__(self, model: Optional[str] = None, min_interval: float = 5.0,
                 cache_path: Optional[Path] = DATA_DIR / "gemini_cache.json", thinking_level: str = "low"):
        from google import genai
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not found (put it in week13/.env)")
        self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL", GEMINI_DEFAULT)
        self.models = [self.model] + [m for m in GEMINI_FALLBACKS if m != self.model]
        self.label = self.name = self.model
        self.min_interval = min_interval
        self.thinking_level = thinking_level
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = (json.loads(self.cache_path.read_text("utf-8"))
                      if self.cache_path and self.cache_path.exists() else {})
        self._last = 0.0
        self.n_api_calls = 0
        self.quota_exhausted = False
        self.dead = set()                       # models whose daily quota is used up (skip them afterwards)

    def _contents(self, messages):
        from google.genai import types
        system, contents = None, []
        for m in messages:
            c = m["content"]
            parts = []
            for p in ([{"type": "text", "text": c}] if isinstance(c, str) else c):
                if p.get("type") == "image":
                    buf = io.BytesIO()
                    p["image"].convert("RGB").save(buf, format="JPEG", quality=90)
                    parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
                else:
                    parts.append(types.Part.from_text(text=p["text"]))
            if m["role"] == "system":
                system = "\n".join(p.text for p in parts if getattr(p, "text", None))
                continue
            role = "model" if m["role"] == "assistant" else "user"
            if contents and contents[-1].role == role:
                contents[-1].parts.extend(parts)
            else:
                contents.append(types.Content(role=role, parts=parts))
        return system, contents

    def chat(self, messages, stop=None, max_new_tokens: int = 1024, temperature: float = 0.0, tools=None):
        from google.genai import types
        key = stable_hash({"m": self.model, "msgs": messages, "stop": stop, "t": temperature})
        if self.cache_path is not None and key in self.cache:
            hit = self.cache[key]
            return hit["text"], {**hit["info"], "latency_api": hit["info"].get("latency"), "disk_cache": True}
        if self.quota_exhausted:
            raise RuntimeError("Gemini quota exhausted earlier in this session")
        system, contents = self._contents(messages)
        cfg = dict(temperature=temperature, max_output_tokens=max_new_tokens + 2048,
                   system_instruction=system, stop_sequences=list(stop or [])[:5] or None)
        last_err = None
        for model in [m for m in self.models if m not in self.dead]:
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
                    except Exception as e:
                        if "INVALID_ARGUMENT" not in str(e) and "thinking" not in str(e).lower():
                            raise
                        r = self.client.models.generate_content(
                            model=model, contents=contents, config=types.GenerateContentConfig(**cfg))
                    self._last = time.time()
                    self.n_api_calls += 1
                    text = _strip_stop(r.text or "", stop).rstrip()
                    u = r.usage_metadata
                    info = {"latency": time.perf_counter() - t0, "model": model,
                            "prompt_tokens": int(getattr(u, "prompt_token_count", 0) or 0),
                            "completion_tokens": int(getattr(u, "candidates_token_count", 0) or 0),
                            "thought_tokens": int(getattr(u, "thoughts_token_count", 0) or 0)}
                    if self.cache_path is not None:
                        self.cache[key] = {"text": text, "info": info}
                        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), "utf-8")
                    return text, info
                except Exception as e:
                    self._last = time.time()
                    last_err = e
                    msg = str(e)
                    if "PerDay" in msg or "per day" in msg.lower():
                        print(f"[gemini] daily quota exhausted for {model}; switching to the next model")
                        self.dead.add(model)
                        break
                    if "429" in msg or "503" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                        m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"'retryDelay': '(\d+)s'", msg)
                        delay = float(m.group(1)) + 1 if m else 10 * (attempt + 1)
                        print(f"[gemini] {model}: {msg[:80]}... retry in {delay:.0f}s")
                        time.sleep(min(delay, 90))
                        continue
                    if "404" in msg or "NOT_FOUND" in msg:
                        self.dead.add(model)
                        break
                    raise
        self.quota_exhausted = True
        raise RuntimeError(f"Gemini failed on all models: {last_err}")
