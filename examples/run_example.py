"""Run the pipeline on the invented example (6 statements, 20 panellists, one meeting transcript).

With Ollama running and `ollama pull qwen3:14b` done, the two statements below 75% agreement
are revised; otherwise only votes and prompts are produced.

    python examples/run_example.py
"""

from pathlib import Path

import requests

import delphimeet as dm

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

try:
    requests.get("http://localhost:11434/api/tags", timeout=2).raise_for_status()
    model = dm.OllamaModel("qwen3:14b")
except requests.RequestException:
    model = None
    print("Ollama not reachable: votes and prompts only")

res = dm.run(
    DATA / "statements.csv",
    DATA / "votes.csv",
    HERE / "output",
    transcripts=[DATA / "meeting_transcript.json"],
    model=model,
    topic="asthma management at school",
    title="Example Delphi: asthma at school, round 1",
)
print(res["table"][["n", "agree_pct", "median", "iqr", "consensus"]])
print("report:", HERE / "output" / "report.md")
