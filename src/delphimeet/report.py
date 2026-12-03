"""Markdown report for the steering committee: votes, proposed wording, and its evidence."""

from __future__ import annotations

import difflib
import re

import pandas as pd


def word_diff(old: str, new: str) -> str:
    """Markdown word diff: ~~removed~~ and **added**."""
    a, b = old.split(), new.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op in ("delete", "replace"):
            out.append("~~" + " ".join(a[i1:i2]) + "~~")
        if op in ("insert", "replace"):
            out.append("**" + " ".join(b[j1:j2]) + "**")
        if op == "equal":
            out.append(" ".join(a[i1:i2]))
    return " ".join(out)


def _mmss(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def _cell(text: str, width: int = 90) -> str:
    text = text.replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def build_report(
    title: str,
    statements: dict[str, str],
    table: pd.DataFrame,
    revisions: dict[str, dict],
    threshold: float = 0.75,
    meta: dict | None = None,
    pending: list[str] | None = None,
) -> str:
    """``pending`` lists statements that need revision but were not sent to a model."""
    L = [f"# {title}", ""]
    for k, v in (meta or {}).items():
        L.append(f"- **{k}**: {v}")
    reached = int(table["consensus"].sum())
    L += [
        f"- **Consensus**: {reached} of {len(table)} statements reached {threshold:.0%} agreement",
        "",
        "## Agreement",
        "",
        "| Code | n | Agreement | Median (IQR) | Consensus | Statement |",
        "|---|---|---|---|---|---|",
    ]
    for code, r in table.iterrows():
        L.append(
            f"| {code} | {r['n']} | {r['agree_pct']:.0%} | {r['median']:g} ({r['q1']:g}–{r['q3']:g}) "
            f"| {'yes' if r['consensus'] else '**no**'} | {_cell(statements.get(code, ''))} |"
        )
    L += ["", "## Proposed revisions", ""]
    if pending:
        L.append(f"No reviser model was run. Prompts for {', '.join(pending)} are in `prompts/`.")
    elif not revisions:
        L.append("No statement needed revision.")
    for code, rev in revisions.items():
        ans = rev.get("answer", {})
        r = table.loc[code]
        L += [f"### {code}", "", f"Agreement {r['agree_pct']:.0%} (n = {r['n']}).", ""]
        L += [f"**Original.** {rev['original']}", ""]
        if not rev.get("ok"):
            L += ["The model returned no usable answer; see `audit_log.jsonl`.", ""]
            continue
        new = str(ans.get("revised_statement", "")).strip()
        kind = "major" if ans.get("major_revision") else "minor"
        L += [
            f"**Proposed ({kind}).** {new}",
            "",
            f"**Changes.** {word_diff(rev['original'], new)}",
            "",
        ]
        if ans.get("concerns"):
            L += ["**Concerns raised**", ""] + [f"- {c}" for c in ans["concerns"]] + [""]
        if ans.get("changes"):
            L += ["**Each change and its evidence**", ""]
            for ch in ans["changes"]:
                if isinstance(ch, dict):
                    ev = ", ".join(ch.get("evidence", []) or []) or "none cited"
                    L.append(f"- {ch.get('change', '')} — *{ev}*")
                else:
                    L.append(f"- {ch}")
            L.append("")
        if ans.get("rationale"):
            L += [f"**Rationale.** {ans['rationale']}", ""]
        if rev.get("unknown_evidence"):
            L += [
                f"> Cited excerpts that do not exist: {', '.join(rev['unknown_evidence'])}. "
                "Treat those changes as unsupported.",
                "",
            ]
        cited = set(
            re.findall(r"\bE\d+\b", str(ans.get("changes", "")) + str(ans.get("concerns", "")))
        )
        shown = [
            (k, e) for k, e in zip(rev["excerpt_ids"], rev["excerpts"], strict=True) if k in cited
        ]
        if shown:
            L += ["<details><summary>Excerpts cited</summary>", ""]
            L += [
                f"- **{k}** ({e.get('source') or 'meeting'} {_mmss(e['start'])}): {e['text']}"
                for k, e in shown
            ]
            L += ["", "</details>", ""]
    return "\n".join(L)
