"""Draft revisions of statements with a local LLM, anchored to what the panel said.

The model sees the statement, its vote distribution and numbered excerpts of the discussion
([E1], [E2] ...) and must return JSON that cites the excerpts behind each proposed change.
Citations are checked against the excerpts actually sent, and every call is appended to an
audit log (prompt, raw answer, parsed answer, model, time) so each wording can be traced.

A model is any callable ``model(system, prompt) -> str``; :class:`OllamaModel` talks to a local
Ollama server, so recordings and transcripts never leave the machine.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SYSTEM = """You assist the steering committee of a Delphi consensus panel{topic}.
You revise statements that the panel did not endorse, using only the panel's votes and what
panellists said in the meeting. Keep the clinical meaning unless panellists asked to change it.
Write the revised statement in the language of the original statement, in precise scientific
style, as one sentence or two that can be rated on a Likert scale.
Base every change on the numbered discussion excerpts and cite them by id. If the discussion
gives no reason to change the statement, return it unchanged and say so.
Answer with one JSON object only."""

PROMPT = """STATEMENT {code}
"{text}"

VOTES (n = {n}, scale {lo}-{hi})
agreement (>= {agree_min}): {agree_pct:.0%}, required {threshold:.0%}
median {median:g}, IQR {q1:g}-{q3:g}
distribution: {distribution}

DISCUSSION EXCERPTS
{excerpts}

Return:
{{
  "concerns": ["objections raised by panellists, each with its excerpt ids"],
  "changes": [{{"change": "what you changed", "evidence": ["E1"]}}],
  "revised_statement": "the new wording",
  "major_revision": true or false,
  "rationale": "two or three sentences"
}}"""


@dataclass
class OllamaModel:
    name: str = "qwen3:14b"
    url: str = "http://localhost:11434"
    temperature: float = 0.0
    seed: int = 42
    timeout: float = 600
    options: dict = field(default_factory=dict)

    def __call__(self, system: str, prompt: str, retries: int = 3) -> str:
        import requests

        body = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": 8192,
                "num_predict": 1200,
                **self.options,
            },
        }
        for attempt in range(retries):
            try:
                r = requests.post(f"{self.url}/api/chat", json=body, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json().get("message", {}).get("content", "")
            except requests.RequestException:
                pass
            if attempt < retries - 1:
                time.sleep(2**attempt)
        return ""


def first_json_object(text: str) -> dict | None:
    """First balanced ``{...}`` in ``text`` that parses as JSON (braces inside strings ignored)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "{}":
                depth += 1 if ch == "{" else -1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def format_excerpts(excerpts: list[dict]) -> tuple[str, dict[str, dict]]:
    if not excerpts:
        return "(no discussion of this statement was found in the transcripts)", {}
    ids = {f"E{i}": e for i, e in enumerate(excerpts, start=1)}
    lines = [
        f"[{k}] ({e.get('source') or 'meeting'} {int(e['start'] // 60):02d}:{int(e['start'] % 60):02d}) {e['text']}"
        for k, e in ids.items()
    ]
    return "\n".join(lines), ids


def build_prompt(code, text, stats, excerpts, threshold=0.75, agree_min=4, scale=(1, 5)):
    lo, hi = scale
    body, ids = format_excerpts(excerpts)
    dist = ", ".join(f"{k}: {int(stats.get(f'n_{k}', 0))}" for k in range(lo, hi + 1))
    prompt = PROMPT.format(
        code=code,
        text=text,
        n=int(stats["n"]),
        lo=lo,
        hi=hi,
        agree_min=agree_min,
        agree_pct=stats["agree_pct"],
        threshold=threshold,
        median=stats["median"],
        q1=stats["q1"],
        q3=stats["q3"],
        distribution=dist,
        excerpts=body,
    )
    return prompt, ids


def check_evidence(answer: dict, ids: dict) -> list[str]:
    """Excerpt ids cited by the model that were never sent to it."""
    cited = re.findall(
        r"\bE\d+\b", json.dumps(answer.get("changes", [])) + json.dumps(answer.get("concerns", []))
    )
    return sorted(set(cited) - set(ids), key=lambda s: int(s[1:]))


class Reviser:
    """Revise statements one at a time, with a per-statement checkpoint and an audit log.

    The checkpoint key includes a hash of the prompt: if votes, excerpts or wording change,
    the statement is revised again instead of reusing a stale answer.
    """

    def __init__(self, model, out_dir: str | Path, topic: str = "", max_attempts: int = 2):
        self.model, self.max_attempts = model, max_attempts
        self.system = SYSTEM.format(topic=f" on {topic}" if topic else "")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = self.out_dir / "revisions.json"
        self.audit_path = self.out_dir / "audit_log.jsonl"
        self.done = (
            json.loads(self.ckpt_path.read_text(encoding="utf-8"))
            if self.ckpt_path.exists()
            else {}
        )

    def revise(self, code, text, stats, excerpts, **prompt_kw) -> dict:
        prompt, ids = build_prompt(code, text, stats, excerpts, **prompt_kw)
        key = hashlib.sha1((self.system + prompt).encode()).hexdigest()[:12]
        if self.done.get(code, {}).get("key") == key:
            return self.done[code]
        answer, raw = None, ""
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.time()
            raw = self.model(self.system, prompt)
            answer = first_json_object(raw)
            self._audit(code, attempt, prompt, raw, answer, time.time() - t0)
            if answer and str(answer.get("revised_statement", "")).strip():
                break
            answer = None
        result = {
            "code": code,
            "key": key,
            "original": text,
            "ok": answer is not None,
            "answer": answer or {},
            "excerpts": list(ids.values()),
            "excerpt_ids": list(ids),
            "unknown_evidence": check_evidence(answer or {}, ids),
            "model": getattr(self.model, "name", type(self.model).__name__),
        }
        if not result["ok"]:
            result["raw"] = raw
        self.done[code] = result
        self.ckpt_path.write_text(
            json.dumps(self.done, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return result

    def _audit(self, code, attempt, prompt, raw, parsed, seconds):
        rec = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "code": code,
            "attempt": attempt,
            "model": getattr(self.model, "name", type(self.model).__name__),
            "seconds": round(seconds, 2),
            "system": self.system,
            "prompt": prompt,
            "raw": raw,
            "parsed": parsed,
        }
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
