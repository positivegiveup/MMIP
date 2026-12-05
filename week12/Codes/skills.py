"""Agent Skills (Anthropic SKILL.md format) + a code-writing sandbox for the ReAct agent (Quiz 3).

Skill = folder with SKILL.md (YAML front matter: name, description; body: instructions) + scripts/.
Progressive disclosure, as in Claude Code: the system prompt only lists name + description; the agent must
`load_skill` to read the full SKILL.md, then `run_skill_script` to execute one of its scripts.
If neither a skill script nor one of the 11 functions can do the job, the agent uses `write_code`:
the Python code is statically screened, saved to Outputs/q3_workspace/gen_XX.py and run in a separate
process with a timeout; stdout / stderr / new files come back as the Observation.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from .common import OUT_DIR, ROOT, SKILLS_DIR, extract_json, rel

WORKSPACE = OUT_DIR / "q3_workspace"
WORKSPACE.mkdir(parents=True, exist_ok=True)
IMG_RE = re.compile(r"\.(jpe?g|png|gif|bmp|webp)$", re.I)


def parse_skill_md(path: Path) -> Dict[str, str]:
    text = Path(path).read_text("utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    meta, body = {}, text
    if m:
        body = m.group(2)
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return {"name": meta.get("name", Path(path).parent.name), "description": meta.get("description", ""),
            "body": body.strip(), "dir": Path(path).parent}


def _images_in(obj) -> List[str]:
    out = []

    def walk(v):
        if isinstance(v, str) and IMG_RE.search(v) and (ROOT / v).exists():
            out.append(v)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for k, x in v.items():
                if k in ("output", "out", "outputs", "result_image"):
                    walk(x)
    walk(obj)
    return out


class SkillLibrary:
    def __init__(self, root: Path = SKILLS_DIR):
        self.root = Path(root)
        self.skills = {}
        for p in sorted(self.root.glob("*/SKILL.md")):
            s = parse_skill_md(p)
            self.skills[s["name"]] = s
        self.loaded: List[str] = []

    # ------------------------------------------------------------------ prompt
    def prompt_block(self, start: int) -> str:
        lines = [f"【Agent Skills（共 {len(self.skills)} 個；這裡只列名稱與描述，要使用前必須先 load_skill 閱讀完整 SKILL.md）】"]
        for s in self.skills.values():
            lines.append(f"- {s['name']}: {s['description']}")
        lines.append(f"{start}. load_skill(name: str)\n    讀取某個 Skill 的完整說明 SKILL.md 與它附帶的 scripts 清單。")
        lines.append(f"{start + 1}. run_skill_script(skill: str, script: str, args: list[str])\n"
                     f"    執行 Skill 內的腳本：等同在 week12/ 下執行 `python Skills/<skill>/scripts/<script> <args...>`，"
                     f"回傳腳本輸出的 JSON。args 是命令列參數字串清單，例如 [\"--input\", \"a.jpg\", \"--out\", \"b.jpg\"]。")
        return "\n".join(lines)

    def few_shot(self) -> str:
        return FEW_SHOT_Q3

    # ------------------------------------------------------------------ actions
    def _get(self, name) -> Optional[dict]:
        name = str(name or "").strip()
        if name in self.skills:
            return self.skills[name]
        for k in self.skills:
            if k.replace("-", "") == name.replace("-", "").replace("_", "").lower():
                return self.skills[k]
        return None

    def load(self, args) -> dict:
        name = args.get("name") if isinstance(args, dict) else args
        s = self._get(name)
        if s is None:
            return {"error": f"unknown skill '{name}'. Available: {list(self.skills)}"}
        self.loaded.append(s["name"])
        scripts = []
        for p in sorted((s["dir"] / "scripts").glob("*.py")):
            if p.name.startswith("_"):
                continue
            doc = re.search(r'^"""(.*?)"""', p.read_text("utf-8"), re.S)
            scripts.append({"script": p.name, "doc": (doc.group(1).strip() if doc else "")[:400]})
        return {"skill": s["name"], "path": rel(s["dir"]), "instructions": s["body"], "scripts": scripts}

    def run(self, args, timeout: int = 300) -> dict:
        if not isinstance(args, dict):
            return {"error": "run_skill_script needs a JSON object {skill, script, args}"}
        s = self._get(args.get("skill"))
        if s is None:
            return {"error": f"unknown skill '{args.get('skill')}'. Available: {list(self.skills)}"}
        script = Path(str(args.get("script", ""))).name
        if not script.endswith(".py"):
            script += ".py"
        path = s["dir"] / "scripts" / script
        if not path.exists() or script.startswith("_"):
            return {"error": f"script '{script}' not found in {s['name']}",
                    "available": [p.name for p in (s["dir"] / "scripts").glob("*.py") if not p.name.startswith("_")]}
        cli = args.get("args", [])
        if isinstance(cli, str):
            import shlex
            cli = shlex.split(cli)
        cli = [str(c) for c in cli]
        cli = _expand_globs(cli)
        t0 = time.perf_counter()
        try:
            p = subprocess.run([sys.executable, str(path), *cli], cwd=ROOT, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"error": f"script timed out after {timeout}s"}
        out = extract_json(p.stdout)
        res = {"skill": s["name"], "script": script, "returncode": p.returncode,
               "seconds": round(time.perf_counter() - t0, 2)}
        if isinstance(out, dict):
            res["stdout_json"] = out
        else:
            res["stdout"] = p.stdout[-1500:]
        if p.returncode != 0 or (p.stderr and not out):
            res["stderr"] = p.stderr[-1500:]
        imgs = _images_in(out) if isinstance(out, dict) else []
        if imgs:
            res["_images"] = imgs[:1]
        return res


def _expand_globs(cli: List[str]) -> List[str]:
    out = []
    for c in cli:
        if any(ch in c for ch in "*?") and not c.startswith("-"):
            hits = sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(c))
            out += hits or [c]
        else:
            out.append(c)
    return out


# ============================================================================ code sandbox
DENY = [
    (r"\bsubprocess\b|os\.system|os\.popen|os\.exec|os\.spawn", "starting processes"),
    (r"shutil\.rmtree|os\.remove|os\.unlink|os\.rmdir|\.unlink\(|\.rmdir\(", "deleting files"),
    (r"\bsocket\b|\brequests\b|urllib|http\.client|ftplib|smtplib", "network access"),
    (r"(?<![\w.])(eval|exec|compile)\s*\(|__import__", "dynamic code execution"),
    (r"os\.environ|os\.getenv|['\"][^'\"]*\.env['\"]|getpass", "reading secrets / environment"),
]


class CodeSandbox:
    """Runs agent-written Python in a separate process (cwd = week12/, timeout, static deny-list).
    Not a security boundary - it prevents accidents (deleting files, network, shell), not a determined attacker."""

    def __init__(self, workspace: Path = WORKSPACE, timeout: int = 120):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.n = 0
        self.history: List[dict] = []

    def prompt_block(self, index: int) -> str:
        return (f"【自行撰寫程式碼】\n{index}. write_code\n"
                f"    當 Skills 與 Functions 都沒有合適的現成程式時，自行撰寫 Python 程式並執行。"
                f"Action Input 後面直接接一個 ```python 程式碼區塊```。\n"
                f"    程式在 week12/ 目錄下以獨立 process 執行（逾時 {self.timeout} 秒）；可用套件：cv2, numpy, PIL, "
                f"matplotlib, math, json；輸入檔用相對路徑；輸出檔請存到 Outputs/q3_workspace/；"
                f"最後用 print(json.dumps({{...}})) 印出結果（例如輸出路徑與尺寸）。\n"
                f"    禁止：刪除檔案、連網、呼叫 shell / subprocess、讀取環境變數。若執行出錯，閱讀 stderr 的 traceback 修正後再 write_code。")

    def screen(self, code: str) -> Optional[str]:
        for pat, why in DENY:
            if re.search(pat, code):
                return why
        return None

    def run(self, args) -> dict:
        code = args.get("code") if isinstance(args, dict) else str(args)
        if not code or not code.strip():
            return {"error": "empty code"}
        why = self.screen(code)
        self.n += 1
        path = self.workspace / f"gen_{self.n:02d}.py"
        path.write_text(code, "utf-8")
        if why:
            rec = {"script": rel(path), "returncode": -1, "error": f"code rejected by the sandbox: {why}"}
            self.history.append(rec)
            return rec
        before = {p: p.stat().st_mtime for p in self.workspace.rglob("*") if p.is_file()}
        t0 = time.perf_counter()
        try:
            p = subprocess.run([sys.executable, str(path)], cwd=ROOT, capture_output=True, text=True,
                               timeout=self.timeout)
            rc, so, se = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            rc, so, se = -9, "", f"TimeoutExpired: killed after {self.timeout}s"
        new = [rel(p) for p in self.workspace.rglob("*") if p.is_file() and p != path
               and (p not in before or p.stat().st_mtime > before[p])]
        rec = {"script": rel(path), "returncode": rc, "seconds": round(time.perf_counter() - t0, 2),
               "stdout": so[-1500:], "new_files": sorted(new)}
        if rc != 0:
            rec["stderr"] = se[-1800:]
        imgs = [f for f in sorted(new) if IMG_RE.search(f) and not f.endswith(".gif")]
        if imgs:
            rec["_images"] = imgs[:1]
        self.history.append({k: v for k, v in rec.items() if k != "_images"})
        return rec


# ============================================================================ few-shot (Quiz 3)
FEW_SHOT_Q3 = """以下是一個完整示範（檔案為虛構，只示範「每一步都在 Skills / Functions / 自行撰寫程式碼 之間做選擇」的方式）：
Question: 把 Data/demo/a.jpg 和 Data/demo/b.jpg 拼成全景，再在全景上每 100 像素畫一條網格線。
Thought: 第一個子任務是拼接。Skills 清單裡 panorama-stitching 的描述符合，先讀它的完整說明。
Decision: skill —— panorama-stitching 涵蓋拼接且流程較完整（含重疊檢查）；function stitch_images 也能拼，但 Skill 優先；目前還不需要自己寫程式。
Action: load_skill
Action Input: {"name": "panorama-stitching"}
Observation: {"skill": "panorama-stitching", "instructions": "... python Skills/panorama-stitching/scripts/stitch_panorama.py --inputs IMG1 IMG2 --out OUT ...  ## What this skill does NOT do: ... drawing / annotation ...", "scripts": [{"script": "check_overlap.py"}, {"script": "stitch_panorama.py"}]}
Thought: SKILL.md 提供 stitch_panorama.py，照它的用法執行。
Decision: skill —— Skill 有現成腳本可直接完成拼接。
Action: run_skill_script
Action Input: {"skill": "panorama-stitching", "script": "stitch_panorama.py", "args": ["--inputs", "Data/demo/a.jpg", "Data/demo/b.jpg", "--out", "Outputs/q3_workspace/demo_pano.jpg"]}
Observation: {"returncode": 0, "stdout_json": {"status": "OK", "output": "Outputs/q3_workspace/demo_pano.jpg", "size": [2000, 700]}}
Thought: 拼接完成。下一個子任務是畫網格線：panorama-stitching 的 SKILL.md 寫明不含繪圖；photo-enhancement 只做畫質修正；11 個 functions 中 edit_image 也沒有繪圖操作。沒有合適的現成程式碼，只能自己寫。
Decision: code —— 兩個 Skill 與 11 個 Functions 都沒有「畫網格線」的功能。
Action: write_code
Action Input:
```python
import cv2, json
img = cv2.imread("Outputs/q3_workspace/demo_pano.jpg")
h, w = img.shape[:2]
for x in range(0, w, 100):
    cv2.line(img, (x, 0), (x, h - 1), (0, 255, 255), 1)
for y in range(0, h, 100):
    cv2.line(img, (0, y), (w - 1, y), (0, 255, 255), 1)
cv2.imwrite("Outputs/q3_workspace/demo_grid.jpg", img)
print(json.dumps({"output": "Outputs/q3_workspace/demo_grid.jpg", "size": [w, h]}))
```
Observation: {"returncode": 0, "stdout": "{\\"output\\": \\"Outputs/q3_workspace/demo_grid.jpg\\", \\"size\\": [2000, 700]}", "new_files": ["Outputs/q3_workspace/demo_grid.jpg"]}
Thought: 我已經有足夠資訊
Final Answer: 已用 panorama-stitching Skill 拼出 2000×700 全景，並自行撰寫程式畫上每 100 像素的網格線，結果存於 Outputs/q3_workspace/demo_grid.jpg。"""


def install_for_claude_code(target: Path = ROOT / ".claude" / "skills") -> List[str]:
    """Copy Skills/* to week12/.claude/skills/ so Claude Code (commercial agent) can discover them when
    started inside week12/.  Returns the installed skill folders."""
    target.mkdir(parents=True, exist_ok=True)
    out = []
    for d in sorted(SKILLS_DIR.iterdir()):
        if (d / "SKILL.md").exists():
            dst = target / d.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(d, dst, ignore=shutil.ignore_patterns("__pycache__"))
            out.append(rel(dst))
    return out
