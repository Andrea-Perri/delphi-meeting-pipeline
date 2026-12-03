"""End-to-end run: votes -> (transcription) -> mapping -> revision -> report."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .io import read_segments, read_statements, read_votes
from .mapping import build_turns, excerpts_for, map_discussion
from .report import build_report
from .revise import Reviser
from .votes import agreement_table


def run(
    statements_path,
    votes_path,
    out_dir,
    *,
    recordings=(),
    transcripts=(),
    model=None,
    embed=None,
    rename=None,
    threshold=0.75,
    agree_min=4,
    iqr_max=None,
    revise_all=False,
    topic="",
    title="Delphi round report",
    whisper_model="large-v3",
    language="it",
    max_excerpt_chars=3000,
) -> dict:
    """Run the pipeline and write everything under ``out_dir``.

    ``recordings`` (audio/video) are transcribed locally; ``transcripts`` (.json or .srt) are
    used as they are. Several recordings of the same meeting are mapped one by one and their
    excerpts pooled. With ``model=None`` no LLM is called and the report covers votes only;
    the prompts that would be sent are still written to ``prompts/`` for inspection.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    statements = read_statements(statements_path)
    votes = read_votes(votes_path, rename=rename)
    missing = [c for c in statements if c not in votes.columns]
    if missing:
        raise KeyError(f"statements without votes: {missing}; use rename= to align codes")
    votes = votes[list(statements)]
    table = agreement_table(votes, threshold=threshold, agree_min=agree_min, iqr_max=iqr_max)
    table.to_csv(out / "agreement.csv")

    sources = [(Path(p).stem, read_segments(p)) for p in transcripts]
    if recordings:
        from .transcribe import extract_audio, transcribe

        for rec in recordings:
            wav = extract_audio(rec, out / "audio")
            segs = transcribe(
                wav,
                out / "transcripts" / f"{wav.stem}.json",
                model_size=whisper_model,
                language=language,
            )
            sources.append((wav.stem, segs))

    mapped = []
    for name, segs in sources:
        mapped += map_discussion(
            build_turns(segs, codes=list(statements), source=name), statements, embed=embed
        )
    pd.DataFrame(mapped).to_csv(out / "discussion_map.csv", index=False)

    todo = list(table.index) if revise_all else list(table.index[~table["consensus"]])
    revisions = {}
    if model is not None:
        reviser = Reviser(model, out, topic=topic)
        for code in todo:
            revisions[code] = reviser.revise(
                code,
                statements[code],
                table.loc[code],
                excerpts_for(mapped, code, max_excerpt_chars),
                threshold=threshold,
                agree_min=agree_min,
            )
    else:
        from .revise import SYSTEM, build_prompt

        (out / "prompts").mkdir(exist_ok=True)
        for code in todo:
            prompt, _ = build_prompt(
                code,
                statements[code],
                table.loc[code],
                excerpts_for(mapped, code, max_excerpt_chars),
                threshold=threshold,
                agree_min=agree_min,
            )
            (out / "prompts" / f"{code}.txt").write_text(
                SYSTEM.format(topic=f" on {topic}" if topic else "") + "\n\n" + prompt,
                encoding="utf-8",
            )

    meta = {
        "Panellists": int(len(votes)),
        "Statements": len(statements),
        "Recordings": ", ".join(n for n, _ in sources) or "none",
        "Reviser model": getattr(model, "name", "none (votes only)"),
    }
    report = build_report(
        title,
        statements,
        table,
        revisions,
        threshold,
        meta,
        pending=todo if model is None else None,
    )
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "below_threshold": list(table.index[~table["consensus"]]),
                "revised": [c for c, r in revisions.items() if r.get("ok")],
                "failed": [c for c, r in revisions.items() if not r.get("ok")],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return {"table": table, "mapped": mapped, "revisions": revisions, "report": report}
