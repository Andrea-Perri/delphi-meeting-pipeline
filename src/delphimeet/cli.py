"""Command line: ``delphimeet statements.csv votes.xlsx -o out/ --recording meeting.mp4``."""

from __future__ import annotations

import argparse


def main(argv=None):
    p = argparse.ArgumentParser(prog="delphimeet", description=__doc__)
    p.add_argument("statements", help="statements: .csv (code,text), .json or .docx")
    p.add_argument("votes", help="votes: .csv or a Forms .xlsx export")
    p.add_argument("-o", "--out", default="delphi_output")
    p.add_argument("--recording", action="append", default=[], help="audio/video file, repeatable")
    p.add_argument("--transcript", action="append", default=[], help=".json or .srt, repeatable")
    p.add_argument("--model", default="qwen3:14b", help="Ollama model; 'none' for votes only")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--threshold", type=float, default=0.75)
    p.add_argument("--agree-min", type=int, default=4)
    p.add_argument("--iqr-max", type=float, default=None)
    p.add_argument(
        "--all", action="store_true", help="revise every statement, not only those below threshold"
    )
    p.add_argument(
        "--rename",
        action="append",
        default=[],
        metavar="FORM=DOC",
        help="map a form code to a statement code, e.g. C4=C3",
    )
    p.add_argument(
        "--embeddings", action="store_true", help="multilingual sentence embeddings for mapping"
    )
    p.add_argument("--whisper", default="large-v3")
    p.add_argument("--language", default="it")
    p.add_argument("--topic", default="")
    p.add_argument("--title", default="Delphi round report")
    a = p.parse_args(argv)

    from .pipeline import run
    from .revise import OllamaModel

    embed = None
    if a.embeddings:
        from .mapping import sentence_transformer

        embed = sentence_transformer()
    res = run(
        a.statements,
        a.votes,
        a.out,
        recordings=a.recording,
        transcripts=a.transcript,
        model=None if a.model == "none" else OllamaModel(a.model, url=a.ollama_url),
        embed=embed,
        rename=dict(r.split("=", 1) for r in a.rename),
        threshold=a.threshold,
        agree_min=a.agree_min,
        iqr_max=a.iqr_max,
        revise_all=a.all,
        topic=a.topic,
        title=a.title,
        whisper_model=a.whisper,
        language=a.language,
    )
    t = res["table"]
    print(
        f"{int(t['consensus'].sum())}/{len(t)} statements reached consensus; "
        f"{len(res['revisions'])} revised. Report: {a.out}/report.md"
    )


if __name__ == "__main__":
    main()
