"""The 11 agent functions (+ a registry and a two-level cache).

    #  name               group     purpose
    1  get_weather        general   Open-Meteo forecast for a city / date
    2  convert_currency   general   live exchange rate (open.er-api.com)
    3  calculator         general   safe arithmetic (AST evaluator, no eval())
    4  get_local_time     general   current local time + UTC offset of a city
    5  search_wikipedia   general   Wikipedia search + summary (zh-tw)
    6  analyze_image      image     size / exposure / contrast / sharpness / borders (+ the image itself for a VLM)
    7  edit_image         image     resize, crop, auto-crop borders, rotate, CLAHE, sharpen, denoise, gamma,
                                    grayscale, edges, split_views (simulate a camera pan -> overlapping shots)
    8  stitch_images      image     SIFT pairwise matching -> outlier rejection -> order estimation ->
                                    OpenCV Stitcher -> largest-inner-rectangle crop
    9  fetch_image        io        download a photo from Wikimedia Commons (search or URL), with license info
   10  text_to_speech     speech    edge-tts (zh-TW neural voice) -> mp3
   11  speech_to_text     speech    Whisper-large-v3-turbo -> Traditional Chinese text

Every function returns a JSON-serialisable dict.  A key "_images" (list of paths) is not shown to the
LLM as text; the ReAct engine attaches those images to the Observation when the brain is a VLM.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
import time
from dataclasses import dataclass, field
from datetime import date as _date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .common import (DATA_DIR, HTTP_HEADERS, OUT_DIR, ROOT, rel, resolve_path, stable_hash, to_tw)

WORK_DIR = OUT_DIR / "agent_work"          # images produced by the agent
AUDIO_DIR = OUT_DIR / "agent_audio"
WEB_DIR = DATA_DIR / "web_images"
for _d in (WORK_DIR, AUDIO_DIR, WEB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

REQUIRED = object()


# ============================================================================ registry
@dataclass
class Tool:
    name: str
    description: str
    params: Dict[str, tuple]          # name -> (type, description, default | REQUIRED)
    func: Callable
    group: str = "general"
    cacheable: bool = True
    ttl: Optional[float] = None       # seconds; None = forever
    index: int = 0

    def signature(self) -> str:
        ps = []
        for k, (t, _, d) in self.params.items():
            ps.append(f"{k}: {t}" + ("" if d is REQUIRED else f" = {json.dumps(d, ensure_ascii=False)}"))
        return f"{self.name}({', '.join(ps)})"

    def doc(self) -> str:
        lines = [f"{self.signature()}", f"    {self.description}"]
        for k, (t, desc, d) in self.params.items():
            req = "required" if d is REQUIRED else "optional"
            lines.append(f"    - {k} ({t}, {req}): {desc}")
        return "\n".join(lines)


TOOLS: Dict[str, Tool] = {}


def tool(name, description, params, group="general", cacheable=True, ttl=None):
    def deco(fn):
        TOOLS[name] = Tool(name, description, params, fn, group, cacheable, ttl, len(TOOLS) + 1)
        return fn
    return deco


def get_tools(names: Optional[List[str]] = None) -> List[Tool]:
    if names is None:
        return list(TOOLS.values())
    return [TOOLS[n] for n in names]


Q1_TOOL_NAMES = ["get_weather", "convert_currency", "calculator", "get_local_time", "search_wikipedia"]
IMAGE_TOOL_NAMES = ["analyze_image", "edit_image", "stitch_images"]
Q2_TOOL_NAMES_8 = Q1_TOOL_NAMES + IMAGE_TOOL_NAMES
Q2_TOOL_NAMES_9 = Q2_TOOL_NAMES_8 + ["fetch_image"]
ALL_TOOL_NAMES_11 = Q2_TOOL_NAMES_9 + ["text_to_speech", "speech_to_text"]


def _coerce(v, t: str):
    if v is None:
        return v
    try:
        if t == "int":
            return int(float(v))
        if t == "float":
            return float(v)
        if t == "bool":
            return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "y")
        if t.startswith("list") and isinstance(v, str):
            j = None
            try:
                j = json.loads(v)
            except Exception:
                pass
            return j if isinstance(j, list) else [s.strip() for s in v.split(",") if s.strip()]
        if t == "dict" and isinstance(v, str):
            j = json.loads(v) if v.strip() else {}
            return j if isinstance(j, dict) else {}
        if t == "str" and not isinstance(v, str):
            return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
    except Exception:
        pass
    return v


def validate_args(t: Tool, args: Any) -> Dict[str, Any]:
    if args is None:
        args = {}
    if not isinstance(args, dict):                 # a bare value -> first required param
        first = next(iter(t.params))
        args = {first: args}
    unknown = [k for k in args if k not in t.params]
    if unknown:
        raise ValueError(f"unknown argument(s) {unknown}; valid: {list(t.params)}")
    out = {}
    for k, (typ, _, d) in t.params.items():
        if k in args:
            out[k] = _coerce(args[k], typ)
        elif d is REQUIRED:
            raise ValueError(f"missing required argument '{k}' for {t.name}")
        else:
            out[k] = d
    return out


# ============================================================================ cache
_SHA1_MEMO: Dict[tuple, str] = {}


def _file_sha1(p: Path) -> str:
    st = p.stat()
    k = (str(p), st.st_size, st.st_mtime_ns)            # memo only; the key itself is the content hash
    if k not in _SHA1_MEMO:
        _SHA1_MEMO[k] = hashlib.sha1(p.read_bytes()).hexdigest()[:16]
    return _SHA1_MEMO[k]


class ToolCache:
    """Disk cache for tool results.

    key = sha1(tool name + normalised args + content hash (sha1) of every input file in the args)
    -> editing an input image invalidates its entries automatically.  A hit is only served if every
    file mentioned in the cached result still exists *with the content it had when the entry was stored*
    (sha1 recorded at put time), and its age is below the tool's TTL.  Checking only existence is not
    enough: a later call may overwrite the same output name (e.g. re-splitting a photo with a larger
    overlap), and serving the old result would then describe files that are no longer on disk."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}
        self.hits = self.misses = 0

    @staticmethod
    def _fingerprints(args) -> list:
        fps = []

        def walk(v):
            if isinstance(v, str) and len(v) < 400 and re.search(r"\.(jpe?g|png|bmp|webp|mp3|wav|m4a|flac|ogg)$", v, re.I):
                p = resolve_path(v)
                if p.exists():
                    # content hash, not mtime: re-creating an identical file (e.g. re-downloading the test
                    # photos) keeps its cache entries; any pixel change invalidates them
                    fps.append([rel(p), _file_sha1(p)])
            elif isinstance(v, (list, tuple)):
                for x in v:
                    walk(x)
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
        walk(args)
        return fps

    def key(self, name, args) -> str:
        return stable_hash({"tool": name, "args": args, "files": self._fingerprints(args)})

    @staticmethod
    def _result_files(result) -> List[str]:
        out = []

        def walk(v):
            if (isinstance(v, str) and re.search(r"\.(jpe?g|png|mp3|wav)$", v, re.I) and "/" in v
                    and "://" not in v):                 # a web page URL (e.g. the Wikimedia file page) is not a local file
                out.append(v)
            elif isinstance(v, list):
                for x in v:
                    walk(x)
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
        walk(result)
        return sorted(set(out))

    @classmethod
    def _files_unchanged(cls, entry) -> bool:
        for f in cls._result_files(entry["result"]):
            p = resolve_path(f)
            if not p.exists():
                return False
            want = entry.get("file_sha1", {}).get(f)
            if want is not None and _file_sha1(p) != want:
                return False
        return True

    def get(self, t: Tool, args):
        if not t.cacheable:
            return None
        e = self.data.get(self.key(t.name, args))
        if e is None or (t.ttl is not None and time.time() - e["t"] > t.ttl) or not self._files_unchanged(e):
            self.misses += 1
            return None
        self.hits += 1
        return e["result"]

    def put(self, t: Tool, args, result):
        if not t.cacheable or (isinstance(result, dict) and "error" in result):
            return
        files = {f: _file_sha1(resolve_path(f)) for f in self._result_files(result) if resolve_path(f).exists()}
        self.data[self.key(t.name, args)] = {"t": time.time(), "tool": t.name, "result": result, "file_sha1": files}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, default=str), "utf-8")

    def clear(self):
        self.data = {}
        if self.path.exists():
            self.path.unlink()
        self.hits = self.misses = 0


class LLMCache:
    """Exact-match cache for LLM responses: key = sha1(model label + full message list (images by pixel
    hash) + stop strings).  With greedy decoding the cached text is exactly what the model would produce."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}
        self.hits = self.misses = 0

    def get(self, label, messages, stop):
        e = self.data.get(stable_hash({"m": label, "msgs": messages, "stop": stop}))
        if e is None:
            self.misses += 1
            return None
        self.hits += 1
        return e

    def put(self, label, messages, stop, text, info):
        self.data[stable_hash({"m": label, "msgs": messages, "stop": stop})] = {"text": text, "info": info}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, default=str), "utf-8")

    def clear(self):
        self.data = {}
        if self.path.exists():
            self.path.unlink()
        self.hits = self.misses = 0


class AgentCache:
    def __init__(self, name: str = "default", use_llm: bool = True, use_tool: bool = True):
        base = DATA_DIR / "cache" / name
        self.llm = LLMCache(base / "llm.json") if use_llm else None
        self.tool = ToolCache(base / "tools.json") if use_tool else None

    def clear(self):
        for c in (self.llm, self.tool):
            if c is not None:
                c.clear()

    def stats(self) -> dict:
        d = {}
        if self.llm is not None:
            d.update(llm_hits=self.llm.hits, llm_misses=self.llm.misses)
        if self.tool is not None:
            d.update(tool_hits=self.tool.hits, tool_misses=self.tool.misses)
        return d

    def reset_stats(self):
        for c in (self.llm, self.tool):
            if c is not None:
                c.hits = c.misses = 0


def call_tool(name: str, args: Any, cache: Optional[AgentCache] = None, allowed: Optional[List[str]] = None):
    """Validate + run one tool.  Returns (result_dict, info{latency, cached})."""
    t0 = time.perf_counter()
    if name not in TOOLS or (allowed is not None and name not in allowed):
        valid = allowed if allowed is not None else list(TOOLS)
        return {"error": f"unknown function '{name}'. Available: {valid}"}, {"latency": 0.0, "cached": False}
    t = TOOLS[name]
    try:
        args = validate_args(t, args)
    except Exception as e:
        return {"error": f"bad arguments: {e}. Signature: {t.signature()}"}, {"latency": 0.0, "cached": False}
    tc = cache.tool if cache is not None else None
    if tc is not None:
        hit = tc.get(t, args)
        if hit is not None:
            return hit, {"latency": time.perf_counter() - t0, "cached": True}
    try:
        result = t.func(**args)
    except Exception as e:
        result = {"error": f"{type(e).__name__}: {e}"}
    if tc is not None:
        tc.put(t, args, result)
    return result, {"latency": time.perf_counter() - t0, "cached": False}


# ============================================================================ HTTP helpers
_HTTP_CACHE: Dict[str, Any] = {}


def _get_json(url, params=None, headers=None, timeout=20, retries=3):
    import requests
    h = dict(HTTP_HEADERS, **(headers or {}))
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=h, timeout=timeout)
            if r.status_code == 429:
                time.sleep(2 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(1 + i)
    raise RuntimeError(f"HTTP failed: {url} ({last})")


CITY_ALIASES = {"台北": "Taipei", "臺北": "Taipei", "新北": "New Taipei", "台中": "Taichung", "臺中": "Taichung",
                "台南": "Tainan", "臺南": "Tainan", "高雄": "Kaohsiung", "東京": "Tokyo", "大阪": "Osaka",
                "京都": "Kyoto", "首爾": "Seoul", "倫敦": "London", "巴黎": "Paris", "紐約": "New York",
                "洛杉磯": "Los Angeles", "舊金山": "San Francisco", "雪梨": "Sydney", "新加坡": "Singapore",
                "香港": "Hong Kong", "曼谷": "Bangkok", "柏林": "Berlin", "羅馬": "Rome", "北京": "Beijing",
                "上海": "Shanghai", "溫哥華": "Vancouver", "多倫多": "Toronto", "杜拜": "Dubai", "沖繩": "Naha",
                "那霸": "Naha", "福岡": "Fukuoka", "札幌": "Sapporo", "新竹": "Hsinchu", "花蓮": "Hualien"}


def _geocode(city: str) -> dict:
    city = str(city).strip()
    for suf in ("市", "縣", "都", "府"):
        if city.endswith(suf) and len(city) > 2 and city[:-1] in CITY_ALIASES:
            city = city[:-1]
    name = CITY_ALIASES.get(city, city)
    key = f"geo::{name}"
    if key in _HTTP_CACHE:
        return _HTTP_CACHE[key]
    d = _get_json("https://geocoding-api.open-meteo.com/v1/search",
                  {"name": name, "count": 1, "language": "zh", "format": "json"})
    if not d.get("results"):
        d = _get_json("https://geocoding-api.open-meteo.com/v1/search",
                      {"name": name, "count": 1, "language": "en", "format": "json"})
    if not d.get("results"):
        raise ValueError(f"city not found: {city}")
    r = d["results"][0]
    out = {"name": to_tw(r.get("name", name)), "country": to_tw(r.get("country", "")),
           "latitude": r["latitude"], "longitude": r["longitude"], "timezone": r.get("timezone", "UTC")}
    _HTTP_CACHE[key] = out
    return out


WMO = {0: "晴朗", 1: "大致晴朗", 2: "局部多雲", 3: "陰天", 45: "有霧", 48: "霧淞", 51: "毛毛雨（弱）",
       53: "毛毛雨", 55: "毛毛雨（強）", 56: "凍毛毛雨", 57: "凍毛毛雨（強）", 61: "小雨", 63: "中雨", 65: "大雨",
       66: "凍雨", 67: "強凍雨", 71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒", 80: "陣雨（弱）", 81: "陣雨",
       82: "強陣雨", 85: "陣雪", 86: "強陣雪", 95: "雷雨", 96: "雷雨伴冰雹", 99: "強雷雨伴冰雹"}


def _parse_date(s, tz: str) -> _date:
    from zoneinfo import ZoneInfo
    today = datetime.now(ZoneInfo(tz)).date()
    s = str(s).strip().lower() if s is not None else "today"
    table = {"today": 0, "今天": 0, "今日": 0, "tomorrow": 1, "明天": 1, "明日": 1,
             "day after tomorrow": 2, "後天": 2, "大後天": 3}
    if s in table:
        return today + timedelta(days=table[s])
    if re.fullmatch(r"[+-]?\d+", s):
        return today + timedelta(days=int(s))
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        return _date(int(m[1]), int(m[2]), int(m[3]))
    raise ValueError(f"cannot parse date '{s}' (use today / tomorrow / YYYY-MM-DD)")


# ============================================================================ 1-5 general functions
@tool("get_weather",
      "查詢城市在某一天的天氣預報（Open-Meteo，未來 7 天內）：天氣狀況、最高/最低溫、降雨機率與雨量。",
      {"city": ("str", "城市名稱，中文或英文，例如 '東京' / 'Tokyo'", REQUIRED),
       "date": ("str", "'today'、'tomorrow' 或 'YYYY-MM-DD'", "today")},
      ttl=1800)
def get_weather(city: str, date: str = "today") -> dict:
    g = _geocode(city)
    d = _parse_date(date, g["timezone"])
    j = _get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": g["latitude"], "longitude": g["longitude"], "timezone": "auto", "forecast_days": 7,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum"})
    days = j["daily"]["time"]
    if d.isoformat() not in days:
        return {"error": f"date {d} outside forecast range {days[0]} ~ {days[-1]}"}
    i = days.index(d.isoformat())
    dl = j["daily"]
    return {"city": g["name"], "country": g["country"], "date": days[i],
            "weather": WMO.get(dl["weather_code"][i], f"code {dl['weather_code'][i]}"),
            "temp_max_c": dl["temperature_2m_max"][i], "temp_min_c": dl["temperature_2m_min"][i],
            "precip_probability_pct": dl["precipitation_probability_max"][i],
            "precip_mm": dl["precipitation_sum"][i], "source": "open-meteo.com"}


CURRENCY_ALIASES = {"台幣": "TWD", "新台幣": "TWD", "臺幣": "TWD", "新臺幣": "TWD", "ntd": "TWD", "nt": "TWD",
                    "日圓": "JPY", "日幣": "JPY", "日元": "JPY", "円": "JPY", "yen": "JPY", "美金": "USD",
                    "美元": "USD", "歐元": "EUR", "英鎊": "GBP", "韓元": "KRW", "韓圜": "KRW", "人民幣": "CNY",
                    "港幣": "HKD", "港元": "HKD", "泰銖": "THB", "新加坡幣": "SGD", "澳幣": "AUD", "加幣": "CAD"}


def _cur(c: str) -> str:
    c = str(c).strip()
    return CURRENCY_ALIASES.get(c, CURRENCY_ALIASES.get(c.lower(), c.upper()))


@tool("convert_currency",
      "以即時匯率換算貨幣金額（open.er-api.com）。回傳匯率、換算結果與匯率更新時間。",
      {"amount": ("float", "金額", REQUIRED),
       "from_currency": ("str", "原幣別 ISO 代碼，例如 TWD", REQUIRED),
       "to_currency": ("str", "目標幣別 ISO 代碼，例如 JPY", REQUIRED)},
      ttl=3600)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    f, t = _cur(from_currency), _cur(to_currency)
    j = _get_json(f"https://open.er-api.com/v6/latest/{f}")
    if j.get("result") != "success" or t not in j.get("rates", {}):
        return {"error": f"unsupported currency pair {f}->{t}"}
    rate = float(j["rates"][t])
    return {"amount": amount, "from": f, "to": t, "rate": rate, "converted": round(amount * rate, 2),
            "rate_updated": j.get("time_last_update_utc"), "source": "open.er-api.com"}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {k: getattr(math, k) for k in ("sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan",
                                         "floor", "ceil", "radians", "degrees", "hypot")}
_FUNCS.update(abs=abs, round=round, min=min, max=max, pow=pow)
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


@tool("calculator",
      "安全的數學計算機：支援 + - * / // % **、括號、sqrt/log/sin/cos/round/abs/min/max、pi、e。所有數字計算都應該用它。",
      {"expression": ("str", "數學運算式，例如 '30000 * 4.71' 或 'round(508/330, 2)'", REQUIRED)})
def calculator(expression: str) -> dict:
    expr = str(expression)
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**").replace("，", ",")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)          # 30,000 -> 30000
    value = _eval(ast.parse(expr, mode="eval"))
    if isinstance(value, float):
        value = round(value, 6)
    return {"expression": expression, "result": value}


@tool("get_local_time",
      "查詢城市目前的當地時間、星期與時區（UTC 偏移小時）。可用來計算時差。",
      {"city": ("str", "城市名稱，例如 '倫敦' / 'London'", REQUIRED)},
      cacheable=False)
def get_local_time(city: str) -> dict:
    from zoneinfo import ZoneInfo
    g = _geocode(city)
    now = datetime.now(ZoneInfo(g["timezone"]))
    off = now.utcoffset().total_seconds() / 3600
    return {"city": g["name"], "country": g["country"], "timezone": g["timezone"],
            "local_time": now.strftime("%Y-%m-%d %H:%M"), "weekday": "一二三四五六日"[now.weekday()],
            "utc_offset_hours": off, "is_dst": bool(now.dst() and now.dst().total_seconds())}


@tool("search_wikipedia",
      "在維基百科搜尋關鍵字並回傳最相關條目的摘要（預設繁體中文）。適合查詢地標、人物、歷史、數據等事實。",
      {"query": ("str", "搜尋關鍵字，例如 '艾菲爾鐵塔'", REQUIRED),
       "lang": ("str", "'zh' 或 'en'", "zh")},
      ttl=7 * 86400)
def search_wikipedia(query: str, lang: str = "zh") -> dict:
    import urllib.parse
    lang = "en" if str(lang).lower().startswith("en") else "zh"
    api = f"https://{lang}.wikipedia.org/w/api.php"
    s = _get_json(api, {"action": "query", "list": "search", "srsearch": query, "srlimit": 3,
                        "format": "json", "utf8": 1})
    hits = s.get("query", {}).get("search", [])
    if not hits:
        return {"error": f"no Wikipedia article found for '{query}'"}
    title = hits[0]["title"]
    params = {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "titles": title,
              "format": "json", "redirects": 1}
    if lang == "zh":
        params["variant"] = "zh-tw"
    page = next(iter(_get_json(api, params)["query"]["pages"].values()))
    extract = re.sub(r"\s+", " ", page.get("extract", "")).strip()       # whole lead section (has the key numbers)
    if lang == "zh":
        extract = to_tw(extract)
    return {"title": to_tw(page.get("title", title)), "summary": extract[:800] + ("…" if len(extract) > 800 else ""),
            "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
            "other_candidates": [to_tw(h["title"]) for h in hits[1:]]}


# ============================================================================ image helpers
def imread(path) -> np.ndarray:
    import cv2
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"image not found: {path}")
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    return img


def imwrite(path, img, quality: int = 92) -> str:
    import cv2
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else [])
    if not ok:
        raise ValueError("encode failed")
    buf.tofile(str(p))
    return rel(p)


def _out_path(name: Optional[str], default: str) -> Path:
    name = Path(str(name)).name if name else name          # agents sometimes pass a full path
    name = re.sub(r"[^\w\-.]+", "_", str(name or default)).strip("_") or default
    if not re.search(r"\.(jpe?g|png)$", name, re.I):
        name += ".jpg"
    return WORK_DIR / name


def _resize_max(img, max_side: int):
    import cv2
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s


def image_metrics(img) -> dict:
    """Exposure / contrast / sharpness / colourfulness / border statistics (sharpness on a 1024-px copy
    so that images of different sizes are comparable)."""
    import cv2
    small, _ = _resize_max(img, 1024)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    b, g, r = [c.astype(np.float32) for c in cv2.split(small)]
    rg, yb = r - g, 0.5 * (r + g) - b
    colorful = math.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * math.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    full_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    noise = float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_64F))) * 1.4826)
    return {"brightness_mean": round(float(gray.mean()), 1), "contrast_std": round(float(gray.std()), 1),
            "sharpness_laplacian_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
            "noise_estimate": round(noise, 2), "colorfulness": round(colorful, 1),
            "shadow_clip_pct": round(float((gray <= 5).mean() * 100), 2),
            "highlight_clip_pct": round(float((gray >= 250).mean() * 100), 2),
            "black_border_pct": round(float((full_gray == 0).mean() * 100), 2)}


def _assess(m: dict) -> List[str]:
    notes = []
    b = m["brightness_mean"]
    notes.append("偏暗" if b < 80 else "偏亮" if b > 180 else "曝光正常")
    notes.append("對比偏低" if m["contrast_std"] < 40 else "對比正常")
    notes.append("模糊" if m["sharpness_laplacian_var"] < 100 else "清晰" if m["sharpness_laplacian_var"] > 300 else "清晰度普通")
    if m["black_border_pct"] > 1:
        notes.append(f"有黑邊 {m['black_border_pct']}%（可用 edit_image auto_crop 裁掉）")
    return notes


# ============================================================================ 6-8 image functions
@tool("analyze_image",
      "分析一張圖片：尺寸、亮度、對比、清晰度（Laplacian variance）、雜訊、色彩豐富度、過曝/過暗比例、黑邊比例，"
      "並附上文字評估；多模態模型還會在 Observation 中直接看到這張圖。",
      {"path": ("str", "圖片路徑，例如 'Data/q2_stitch/boat_3.jpg'", REQUIRED)},
      group="image")
def analyze_image(path: str) -> dict:
    img = imread(path)
    h, w = img.shape[:2]
    m = image_metrics(img)
    return {"path": rel(resolve_path(path)), "width": w, "height": h, "megapixels": round(w * h / 1e6, 2),
            **m, "assessment": _assess(m), "_images": [rel(resolve_path(path))]}


def largest_inner_rect(mask: np.ndarray) -> tuple:
    """Largest axis-aligned all-True rectangle in a binary mask (histogram / stack method, O(HW)).
    Returns (x, y, w, h)."""
    h, w = mask.shape
    heights = np.zeros(w, dtype=np.int32)
    best = (0, 0, 0, 0, 0)
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best[0]:
                    best = (area, sx, y - sh + 1, x - sx, sh)
                start = sx
            stack.append((start, cur))
    _, x, y, rw, rh = best
    return int(x), int(y), int(rw), int(rh)


def auto_crop_borders(img, thresh: int = 3) -> tuple:
    """Crop the black (empty) border of a stitched panorama -> (cropped, (x, y, w, h))."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > thresh
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    H, W = mask.shape
    s = min(1.0, 500 / max(H, W))
    small = cv2.resize(mask.astype(np.uint8), (max(1, int(W * s)), max(1, int(H * s))),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    small = cv2.erode(small.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    x, y, w, h = largest_inner_rect(small)
    if w == 0 or h == 0:
        return img, (0, 0, W, H)
    x0, y0 = int(math.ceil(x / s)), int(math.ceil(y / s))
    x1, y1 = min(W, int((x + w) / s)), min(H, int((y + h) / s))
    return img[y0:y1, x0:x1].copy(), (x0, y0, x1 - x0, y1 - y0)


def split_views(img, n: int = 3, overlap: float = 0.35, perspective: bool = True, seed: int = 0):
    """Simulate a hand-held camera pan: n overlapping crops, each with a small random perspective
    distortion, rotation and exposure change (so stitching is not a trivial copy-paste)."""
    import cv2
    rng = np.random.default_rng(seed)
    H, W = img.shape[:2]
    n = max(2, int(n))
    overlap = float(min(max(overlap, 0.1), 0.8))
    vw = int(W / (n - (n - 1) * overlap))
    step = vw * (1 - overlap)
    views = []
    for i in range(n):
        x0 = int(round(i * step))
        v = img[:, x0:min(W, x0 + vw)].copy()
        if perspective:
            h, w = v.shape[:2]
            j = 0.035
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            dst = src + rng.uniform(-j, j, size=(4, 2)).astype(np.float32) * np.float32([w, h])
            M = cv2.getPerspectiveTransform(src, dst)
            v = cv2.warpPerspective(v, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            m = int(0.04 * min(h, w))
            v = v[m:h - m, m:w - m]
            gain = rng.uniform(0.88, 1.12)
            v = np.clip(v.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        views.append(v)
    return views


EDIT_OPS = ["resize", "crop", "auto_crop", "rotate", "grayscale", "enhance_contrast", "sharpen", "denoise",
            "gamma", "edges", "split_views"]


@tool("edit_image",
      "影像編修。operation 可為：resize {width|scale}、crop {x,y,w,h}、auto_crop（裁掉拼接黑邊）、rotate {angle}、"
      "grayscale、enhance_contrast {clip}（CLAHE）、sharpen {amount}、denoise {strength}、gamma {gamma}（gamma<1 變亮、>1 變暗）、edges（Canny）、"
      "split_views {n, overlap}（模擬相機橫移，切成 n 張有重疊、帶輕微透視/曝光差異的照片，可用來測試拼接）。",
      {"path": ("str", "輸入圖片路徑", REQUIRED),
       "operation": ("str", f"其中之一：{', '.join(EDIT_OPS)}", REQUIRED),
       "options": ("dict", "該操作的參數，例如 {\"scale\": 0.5}；沒有就給 {}", {}),
       "output_name": ("str", "輸出檔名（存到 Outputs/agent_work/），省略則自動命名", None)},
      group="image")
def edit_image(path: str, operation: str, options: Optional[dict] = None, output_name: Optional[str] = None) -> dict:
    import cv2
    op = str(operation).strip().lower().replace("-", "_").replace(" ", "_")
    o = options or {}
    img = imread(path)
    stem = Path(str(path)).stem
    if op not in EDIT_OPS:
        return {"error": f"unknown operation '{operation}'. Use one of {EDIT_OPS}"}
    if op == "split_views":
        views = split_views(img, int(o.get("n", 3)), float(o.get("overlap", 0.35)),
                            bool(o.get("perspective", True)), int(o.get("seed", 0)))
        base = re.sub(r"\.(jpe?g|png)$", "", str(output_name or f"{stem}_view"))
        paths = [imwrite(_out_path(f"{base}_{i + 1}", base), v) for i, v in enumerate(views)]
        return {"operation": op, "input": rel(resolve_path(path)), "n_views": len(paths), "outputs": paths,
                "view_size": [views[0].shape[1], views[0].shape[0]], "_images": paths[:3]}
    info = {}
    if op == "resize":
        h, w = img.shape[:2]
        s = float(o["width"]) / w if "width" in o else float(o.get("scale", 0.5))
        out = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    elif op == "crop":
        x, y = int(o.get("x", 0)), int(o.get("y", 0))
        w, h = int(o.get("w", img.shape[1] - x)), int(o.get("h", img.shape[0] - y))
        out = img[y:y + h, x:x + w]
    elif op == "auto_crop":
        out, box = auto_crop_borders(img)
        info["crop_box_xywh"] = box
    elif op == "rotate":
        a = float(o.get("angle", 90))
        if a % 90 == 0:
            k = int(a // 90) % 4
            out = np.ascontiguousarray(np.rot90(img, k=k))
        else:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
            out = cv2.warpAffine(img, M, (w, h))
    elif op == "grayscale":
        out = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif op == "enhance_contrast":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        cl = cv2.createCLAHE(clipLimit=float(o.get("clip", 2.0)), tileGridSize=(8, 8))
        lab[..., 0] = cl.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    elif op == "sharpen":
        amt = float(o.get("amount", 1.0))
        blur = cv2.GaussianBlur(img, (0, 0), 2.0)
        out = cv2.addWeighted(img, 1 + amt, blur, -amt, 0)
    elif op == "denoise":
        s = float(o.get("strength", 7))
        out = cv2.fastNlMeansDenoisingColored(img, None, s, s, 7, 21)
    elif op == "gamma":
        g = float(o.get("gamma", 0.8))
        lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(img, lut)
    else:  # edges
        e = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), int(o.get("low", 80)), int(o.get("high", 160)))
        out = cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)
    dst = imwrite(_out_path(output_name, f"{stem}_{op}"), out)
    m_before, m_after = image_metrics(img), image_metrics(out)
    keys = ("brightness_mean", "contrast_std", "sharpness_laplacian_var", "black_border_pct")
    return {"operation": op, "input": rel(resolve_path(path)), "output": dst,
            "size_before": [img.shape[1], img.shape[0]], "size_after": [out.shape[1], out.shape[0]], **info,
            "metrics_before": {k: m_before[k] for k in keys}, "metrics_after": {k: m_after[k] for k in keys},
            "_images": [dst]}


def _sift_features(img, max_side=900):
    import cv2
    small, s = _resize_max(img, max_side)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=3000)
    kp, des = sift.detectAndCompute(gray, None)
    pts = np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32)
    return pts, des


def match_pair(fa, fb, ratio: float = 0.75) -> dict:
    """SIFT ratio-test matching + RANSAC homography -> inliers and median x/y shift (b relative to a)."""
    import cv2
    pa, da = fa
    pb, db = fb
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return {"good": 0, "inliers": 0, "dx": 0.0, "dy": 0.0}
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, *rest in knn if rest and m.distance < ratio * rest[0].distance]
    if len(good) < 8:
        return {"good": len(good), "inliers": 0, "dx": 0.0, "dy": 0.0}
    A = np.float32([pa[m.queryIdx] for m in good])
    B = np.float32([pb[m.trainIdx] for m in good])
    H, mask = cv2.findHomography(A, B, cv2.RANSAC, 5.0)
    if H is None:
        return {"good": len(good), "inliers": 0, "dx": 0.0, "dy": 0.0}
    inl = mask.ravel().astype(bool)
    d = (A[inl] - B[inl])                     # position of b's origin in a's frame (translation part)
    return {"good": len(good), "inliers": int(inl.sum()), "dx": float(np.median(d[:, 0])),
            "dy": float(np.median(d[:, 1]))}


def pairwise_matches(imgs: List[np.ndarray]) -> Dict[tuple, dict]:
    feats = [_sift_features(im) for im in imgs]
    out = {}
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            out[(i, j)] = match_pair(feats[i], feats[j])
    return out


def estimate_layout(n: int, pairs: Dict[tuple, dict], members: List[int], min_inliers: int):
    """Least-squares 1-D positions from pairwise shifts x_j - x_i = dx_ij -> left-to-right order."""
    idx = {m: k for k, m in enumerate(members)}
    rows, b, w = [], [], []
    for (i, j), r in pairs.items():
        if i in idx and j in idx and r["inliers"] >= min_inliers:
            row = np.zeros(len(members))
            row[idx[j]], row[idx[i]] = 1, -1
            rows.append(row)
            b.append(r["dx"])
            w.append(math.sqrt(r["inliers"]))
    anchor = np.zeros(len(members))
    anchor[0] = 1
    A = np.vstack(rows + [anchor]) if rows else anchor[None]
    bb = np.array(b + [0.0])
    W = np.diag(w + [10.0])
    x = np.linalg.lstsq(W @ A, W @ bb, rcond=None)[0]
    horizontal = True
    if rows:
        mean_dx = np.mean([abs(r["dx"]) for r in pairs.values() if r["inliers"] >= min_inliers])
        mean_dy = np.mean([abs(r["dy"]) for r in pairs.values() if r["inliers"] >= min_inliers])
        horizontal = mean_dx >= mean_dy
    return [members[k] for k in np.argsort(x)], horizontal


STITCH_STATUS = {0: "OK", 1: "ERR_NEED_MORE_IMGS", 2: "ERR_HOMOGRAPHY_EST_FAIL", 3: "ERR_CAMERA_PARAMS_ADJUST_FAIL"}


def _components(n, pairs, min_inliers):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for (i, j), r in pairs.items():
        if r["inliers"] >= min_inliers:
            parent[find(i)] = find(j)
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


@tool("stitch_images",
      "影像拼接（全景）。自動做 SIFT 兩兩特徵匹配 + RANSAC，剔除與其他照片沒有足夠重疊的照片（不相關照片），"
      "估計左右順序，以 OpenCV Stitcher 拼接並自動裁掉黑邊。回傳匹配矩陣、使用/剔除的照片、輸出路徑與尺寸。",
      {"paths": ("list[str]", "要拼接的圖片路徑清單（至少 2 張，順序不限）", REQUIRED),
       "output_name": ("str", "輸出檔名（存到 Outputs/agent_work/）；省略則用輸入資料夾命名，例如 boat_set_panorama.jpg", None),
       "mode": ("str", "'panorama'（相機原地旋轉拍攝）或 'scans'（平面/平移掃描）", "panorama"),
       "min_inliers": ("int", "兩張照片視為重疊所需的最少 RANSAC inlier 數", 40),
       "crop": ("bool", "是否自動裁掉黑邊", True)},
      group="image")
def stitch_images(paths: List[str], output_name: Optional[str] = None, mode: str = "panorama",
                  min_inliers: int = 40, crop: bool = True) -> dict:
    import cv2
    cv2.setRNGSeed(0)              # RANSAC / Stitcher use OpenCV's global RNG -> same inputs give the same mosaic
    t0 = time.perf_counter()
    if isinstance(paths, str):
        paths = [p.strip() for p in paths.split(",")]
    if len(paths) < 2:
        return {"error": "need at least 2 images"}
    names = [rel(resolve_path(p)) for p in paths]
    imgs = [imread(p) for p in paths]
    work = []
    for im in imgs:                                            # keep stitching fast on large photos
        small, _ = _resize_max(im, 1400)
        work.append(small)
    pairs = pairwise_matches(work)
    comps = _components(len(work), pairs, min_inliers)
    main = comps[0]
    excluded = [i for i in range(len(work)) if i not in main]
    if len(main) < 2:
        return {"error": "no pair of images overlaps enough to stitch",
                "pair_inliers": {f"{names[i]} <-> {names[j]}": r["inliers"] for (i, j), r in pairs.items()}}
    order, horizontal = estimate_layout(len(work), pairs, main, min_inliers)
    mode = "scans" if str(mode).lower().startswith("scan") else "panorama"
    modes = [mode] + [m for m in ("panorama", "scans") if m != mode]
    in_area = sum(work[i].shape[0] * work[i].shape[1] for i in order)
    status, pano, used_mode, attempts, fallback = None, None, None, [], None
    for m in modes:
        # (lowering setPanoConfidenceThresh to rescue small overlaps was tried: it "succeeds" but yields
        #  degenerate strips / drops views, so a clear error + hint is returned instead)
        st = cv2.Stitcher_create(cv2.Stitcher_SCANS if m == "scans" else cv2.Stitcher_PANORAMA)
        status, out = st.stitch([work[i] for i in order])
        if status != cv2.Stitcher_OK or out is None:
            attempts.append({"mode": m, "status": STITCH_STATUS.get(status, status)})
            continue
        # sanity check: a correct mosaic cannot be much larger than all inputs together
        # (a wrong camera model on flat scans "explodes" into a huge, stretched canvas)
        ratio = out.shape[0] * out.shape[1] / in_area
        attempts.append({"mode": m, "status": "OK", "area_ratio_vs_inputs": round(ratio, 2)})
        if ratio <= 1.3:
            pano, used_mode = out, m
            break
        if fallback is None or ratio < fallback[0]:
            fallback = (ratio, out, m)
    if used_mode is None and fallback is not None:
        _, pano, used_mode = fallback
        used_mode += " (implausible geometry, check the result)"
    if used_mode is None:
        return {"error": f"OpenCV Stitcher failed: {attempts}",
                "hint": "照片之間的重疊可能不足。若照片是用 edit_image split_views 產生的，請對『原始那張完整照片』用較大的 overlap（建議 >= 0.35）重新切割；"
                        "裁切（auto_crop）無法增加重疊。若是平面掃描/文件請改用 mode='scans'。",
                "pair_inliers": {f"{Path(names[i]).name}<->{Path(names[j]).name}": r["inliers"]
                                 for (i, j), r in pairs.items()},
                "used_order": [names[i] for i in order], "excluded": [names[i] for i in excluded]}
    raw_size = [pano.shape[1], pano.shape[0]]
    box = None
    if crop:
        pano, box = auto_crop_borders(pano)
    if not output_name:            # a fixed default name made different tasks overwrite each other's result
        output_name = f"{resolve_path(paths[0]).parent.name}_panorama.jpg"
    dst = imwrite(_out_path(output_name, "panorama"), pano)
    best_partner = {i: max((r["inliers"] for (a, b), r in pairs.items() if i in (a, b)), default=0)
                    for i in range(len(work))}
    return {"status": "OK", "mode_used": used_mode, "attempts": attempts, "output": dst, "size": [pano.shape[1], pano.shape[0]],
            "size_before_crop": raw_size, "crop_box_xywh": box,
            "used_order": [names[i] for i in order],
            "layout": "mostly horizontal (left -> right)" if horizontal else "vertical or 2-D grid",
            "excluded": [{"path": names[i], "max_inliers_with_others": best_partner[i],
                          "reason": "no overlap with the main group"} for i in excluded],
            "pair_inliers": {f"{Path(names[i]).name}<->{Path(names[j]).name}": r["inliers"]
                             for (i, j), r in pairs.items()},
            "seconds": round(time.perf_counter() - t0, 2), "_images": [dst]}


# ============================================================================ 9 fetch_image
def _strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


@tool("fetch_image",
      "從網路取得照片：在 Wikimedia Commons 搜尋關鍵字（英文效果較好）並下載第 index 張結果，或直接下載 url。"
      "回傳本機路徑、尺寸、標題、作者與授權（使用時請標註）。",
      {"query": ("str", "搜尋關鍵字，例如 'Taipei 101 skyline panorama'；若給 url 可留空", ""),
       "url": ("str", "直接下載的圖片網址（upload.wikimedia.org 等），可省略", None),
       "index": ("int", "取第幾個搜尋結果（0 起算）", 0),
       "max_width": ("int", "下載寬度上限（像素）", 1600)},
      group="io")
def fetch_image(query: str = "", url: Optional[str] = None, index: int = 0, max_width: int = 1600) -> dict:
    import requests
    api = "https://commons.wikimedia.org/w/api.php"
    meta = {}
    if not url:
        if not query:
            return {"error": "give a query or a url"}
        s = _get_json(api, {"action": "query", "list": "search", "srsearch": f"{query} filetype:bitmap",
                            "srnamespace": 6, "srlimit": 10, "format": "json"})
        hits = [h for h in s.get("query", {}).get("search", [])
                if re.search(r"\.(jpe?g|png)$", h["title"], re.I)]
        if not hits:
            return {"error": f"no image found on Wikimedia Commons for '{query}'"}
        index = min(int(index), len(hits) - 1)
        title = hits[index]["title"]
        q = _get_json(api, {"action": "query", "titles": title, "prop": "imageinfo", "format": "json",
                            "iiprop": "url|size|extmetadata", "iiurlwidth": int(max_width)})
        page = next(iter(q["query"]["pages"].values()))
        ii = page["imageinfo"][0]
        em = ii.get("extmetadata", {})
        url = ii.get("thumburl") or ii["url"]
        meta = {"title": title, "page": ii.get("descriptionurl"),
                "author": _strip_html(em.get("Artist", {}).get("value", ""))[:120],
                "license": em.get("LicenseShortName", {}).get("value", ""),
                "original_size": [ii.get("width"), ii.get("height")],
                "candidates": [h["title"] for h in hits[:5]]}
    r = None
    for attempt in range(4):        # upload.wikimedia.org sometimes answers 429 for a few seconds
        r = requests.get(url, headers=HTTP_HEADERS, timeout=60)
        if r.status_code not in (429, 503):
            break
        ra = r.headers.get("Retry-After", "")
        time.sleep(min(float(ra) if ra.replace(".", "", 1).isdigit() else 3 * (attempt + 1), 20))
    if r.status_code in (429, 503) and meta and int(index) + 1 < len(hits):
        alt = fetch_image(query, None, int(index) + 1, max_width)       # try the next search result once
        if "error" not in alt:
            alt["note"] = f"result {index} was rate-limited (HTTP {r.status_code}); used result {index + 1} instead"
        return alt
    r.raise_for_status()
    slug = re.sub(r"[^\w]+", "_", (meta.get("title") or Path(url).name).replace("File:", ""))[:60].strip("_")
    ext = ".png" if url.lower().endswith(".png") else ".jpg"
    dst = WEB_DIR / f"{slug}{ext}"
    dst.write_bytes(r.content)
    img = imread(dst)
    return {"path": rel(dst), "width": img.shape[1], "height": img.shape[0], "source_url": url, **meta,
            "_images": [rel(dst)]}


# ============================================================================ 10-11 speech
def audio_duration(path) -> float:
    import av
    with av.open(str(resolve_path(path))) as c:
        return round((c.duration or 0) / 1e6, 2)


@tool("text_to_speech",
      "文字轉語音（Microsoft edge-tts 神經語音），輸出 mp3。預設台灣女聲 zh-TW-HsiaoChenNeural，"
      "另一個台灣聲音可用 zh-TW-HsiaoYuNeural，英文可用 en-US-AriaNeural。",
      {"text": ("str", "要唸出來的文字", REQUIRED),
       "voice": ("str", "語音名稱", "zh-TW-HsiaoChenNeural"),
       "output_name": ("str", "輸出檔名（存到 Outputs/agent_audio/），省略則依內容自動命名", None),
       "rate": ("str", "語速，例如 '+0%'、'+15%'", "+0%")},
      group="speech")
def text_to_speech(text: str, voice: str = "zh-TW-HsiaoChenNeural", output_name: Optional[str] = None,
                   rate: str = "+0%") -> dict:
    import edge_tts
    text = str(text).strip()
    if not text:
        return {"error": "empty text"}
    name = output_name or f"tts_{stable_hash([text, voice, rate])[:10]}"
    name = re.sub(r"[^\w\-.]+", "_", name)
    dst = AUDIO_DIR / (name if name.endswith(".mp3") else f"{name}.mp3")
    t0 = time.perf_counter()
    # save_sync runs asyncio in its own worker thread -> also works inside Jupyter's running event loop
    for attempt in range(4):                 # the online service occasionally drops a connection -> retry
        try:
            edge_tts.Communicate(text, voice, rate=rate).save_sync(str(dst))
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return {"audio_path": rel(dst), "voice": voice, "characters": len(text),
            "duration_s": audio_duration(dst), "synth_seconds": round(time.perf_counter() - t0, 2)}


_ASR = None


def load_audio_16k(path) -> np.ndarray:
    import av
    out = []
    with av.open(str(resolve_path(path))) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in c.decode(audio=0):
            for f in rs.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in rs.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def get_asr():
    global _ASR
    if _ASR is None:
        import torch
        from transformers import pipeline
        _ASR = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                        dtype=torch.float16, device=torch.cuda.current_device())
    return _ASR


def unload_asr():
    global _ASR
    _ASR = None
    from .common import free_gpu
    free_gpu()


@tool("speech_to_text",
      "語音轉文字（Whisper large-v3-turbo，本地 GPU），支援 mp3/wav/m4a；中文輸出為繁體。",
      {"audio_path": ("str", "音檔路徑", REQUIRED),
       "language": ("str", "語言代碼，例如 'zh'、'en'", "zh")},
      group="speech")
def speech_to_text(audio_path: str, language: str = "zh") -> dict:
    t0 = time.perf_counter()
    audio = load_audio_16k(audio_path)
    if audio.size == 0:
        return {"error": "empty or unreadable audio"}
    asr = get_asr()
    r = asr({"raw": audio, "sampling_rate": 16000}, return_timestamps=len(audio) > 30 * 16000,
            generate_kwargs={"language": language, "task": "transcribe"})
    text = r["text"].strip()
    if language.startswith("zh"):
        text = to_tw(text)
    return {"text": text, "audio_path": rel(resolve_path(audio_path)), "duration_s": round(len(audio) / 16000, 2),
            "language": language, "model": "whisper-large-v3-turbo", "asr_seconds": round(time.perf_counter() - t0, 2)}


def tool_table(names: Optional[List[str]] = None):
    import pandas as pd
    return pd.DataFrame([{"#": t.index, "function": t.signature(), "group": t.group,
                          "cache": ("no" if not t.cacheable else f"ttl {int(t.ttl)}s" if t.ttl else "yes"),
                          "description": t.description} for t in get_tools(names)])
