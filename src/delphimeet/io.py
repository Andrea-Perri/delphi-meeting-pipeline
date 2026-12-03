"""Reading statements, votes and transcripts from the files a Delphi usually produces."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

CODE_RE = re.compile(r"^[A-Z]{0,3}\d{1,3}$")


def read_statements(path: str | Path) -> dict[str, str]:
    """Statements as ``{code: text}`` from a CSV (``code,text``), a JSON object or a .docx.

    In a .docx each statement is a paragraph holding only its code (``A1``, ``S3``...)
    followed by the paragraph with its text (``pip install .[docx]``).
    """
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path, dtype=str)
        return dict(zip(df["code"].str.strip(), df["text"].str.strip(), strict=True))
    if path.suffix == ".json":
        return {str(k): str(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    if path.suffix == ".docx":
        import docx

        paras = [p.text.strip() for p in docx.Document(str(path)).paragraphs if p.text.strip()]
        return {
            paras[i]: paras[i + 1]
            for i in range(len(paras) - 1)
            if CODE_RE.match(paras[i]) and not CODE_RE.match(paras[i + 1])
        }
    raise ValueError(f"unsupported statements file: {path.suffix}")


def read_votes(
    path: str | Path, codes: list[str] | None = None, rename: dict | None = None
) -> pd.DataFrame:
    """Votes from a CSV or a Google Forms / Microsoft Forms export (.xlsx).

    Column headers are reduced to the statement code they start with (``"A1 — vote"`` ->
    ``A1``); columns without a code (timestamp, e-mail, comments) are dropped. ``rename``
    fixes codes that differ between the form and the statement document, e.g. ``{"C4": "C3"}``.
    ``codes`` keeps only those statements, in that order.
    """
    path = Path(path)
    df = pd.read_excel(path) if path.suffix in (".xlsx", ".xls") else pd.read_csv(path)
    keep = {}
    for col in df.columns:
        m = re.match(r"^\s*([A-Z]{0,3}\d{1,3})\b", str(col))
        if m and m.group(1) not in keep.values():
            keep[col] = m.group(1)
    out = df[list(keep)].rename(columns=keep).rename(columns=rename or {})
    out = out.apply(pd.to_numeric, errors="coerce")
    return out[codes] if codes else out


def read_segments(path: str | Path) -> list[dict]:
    """Transcript segments (``start``, ``end``, ``text``) from our JSON or an .srt file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
        return data["segments"] if isinstance(data, dict) else data
    if path.suffix == ".srt":
        segs = []
        for block in re.split(r"\n\s*\n", text.strip()):
            lines = block.strip().splitlines()
            m = re.match(r"(\S+) --> (\S+)", lines[1]) if len(lines) > 2 else None
            if m:
                segs.append(
                    {
                        "start": _srt_seconds(m[1]),
                        "end": _srt_seconds(m[2]),
                        "text": " ".join(lines[2:]),
                    }
                )
        return segs
    raise ValueError(f"unsupported transcript file: {path.suffix}")


def _srt_seconds(ts: str) -> float:
    h, m, s = ts.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)
