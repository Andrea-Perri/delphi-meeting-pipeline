import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd

import delphimeet as dm
from delphimeet.cli import main

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"

GOOD = {
    "concerns": ["Updating at every visit is not feasible [E1]"],
    "changes": [
        {"change": "every visit -> yearly and when therapy changes", "evidence": ["E1", "E7"]}
    ],
    "revised_statement": "Il piano va aggiornato almeno una volta l'anno e a ogni cambio di terapia.",
    "major_revision": False,
    "rationale": "Panellists objected to the frequency.",
}


class FakeModel:
    name = "fake"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, system, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else json.dumps(GOOD)


def stats():
    return dm.agreement_table(pd.DataFrame({"A2": [4, 5, 2, 3]})).loc["A2"]


def test_first_json_object():
    assert dm.first_json_object('<think>{"no": 1}</think> text {"a": "x}"} tail') == {"a": "x}"}
    assert dm.first_json_object('broken {"a": } then {"b": 2}') == {"b": 2}
    assert dm.first_json_object('{"a": "say \\"hi\\" {"}') == {"a": 'say "hi" {'}
    assert dm.first_json_object("nothing") is None


def test_reviser_retry_audit_checkpoint_and_evidence(tmp_path):
    model = FakeModel(["not json", json.dumps(GOOD)])
    excerpts = [{"source": "rec", "start": 160.0, "end": 170.0, "text": "ogni visita è troppo"}]
    rev = dm.Reviser(model, tmp_path, topic="school asthma plans")
    r = rev.revise("A2", "Il piano va aggiornato a ogni visita.", stats(), excerpts)
    assert r["ok"] and r["answer"]["revised_statement"].startswith("Il piano")
    assert r["unknown_evidence"] == ["E7"]  # only E1 was sent
    assert "[E1] (rec 02:40)" in model.prompts[0] and "agreement (>= 4): 50%" in model.prompts[0]
    audit = [json.loads(x) for x in (tmp_path / "audit_log.jsonl").read_text().splitlines()]
    assert [a["attempt"] for a in audit] == [1, 2] and audit[0]["parsed"] is None

    again = dm.Reviser(model, tmp_path, topic="school asthma plans").revise(
        "A2", "Il piano va aggiornato a ogni visita.", stats(), excerpts
    )
    assert len(model.prompts) == 2 and again["key"] == r["key"]  # resumed from checkpoint
    dm.Reviser(model, tmp_path, topic="school asthma plans").revise(
        "A2", "Testo cambiato.", stats(), excerpts
    )
    assert len(model.prompts) == 3  # changed input -> new call


def test_reviser_gives_up_cleanly(tmp_path):
    r = dm.Reviser(FakeModel(["", "{}"]), tmp_path).revise("A2", "x", stats(), [])
    assert not r["ok"] and r["raw"] == "{}"


def test_word_diff():
    assert dm.word_diff("a ogni visita di controllo", "a ogni cambio di terapia") == (
        "a ogni ~~visita~~ **cambio** di ~~controllo~~ **terapia**"
    )


def test_pipeline_end_to_end_with_fake_model(tmp_path):
    model = FakeModel([])
    res = dm.run(
        DATA / "statements.csv",
        DATA / "votes.csv",
        tmp_path,
        model=model,
        transcripts=[DATA / "meeting_transcript.json"],
        topic="asthma at school",
    )
    assert set(res["revisions"]) == {"A2", "B1"}
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "4 of 6 statements reached 75% agreement" in report
    assert (
        "~~visita~~ **cambio** di ~~controllo.~~ **terapia.**" in report
        and "Cited excerpts that do not exist: E7" in report
    )
    b1_prompt = model.prompts[1]
    assert "responsabile" in b1_prompt and "attività fisica" not in b1_prompt
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary == {"below_threshold": ["A2", "B1"], "revised": ["A2", "B1"], "failed": []}


def test_pipeline_votes_only_writes_prompts(tmp_path):
    dm.run(
        DATA / "statements.csv",
        DATA / "votes.csv",
        tmp_path,
        revise_all=True,
        transcripts=[DATA / "meeting_transcript.json"],
    )
    assert len(list((tmp_path / "prompts").glob("*.txt"))) == 6
    assert "Prompts for A1, A2, A3, B1, B2, B3 are in `prompts/`" in (
        tmp_path / "report.md"
    ).read_text(encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append(body)
        data = json.dumps({"message": {"role": "assistant", "content": json.dumps(GOOD)}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_cli_against_fake_ollama_server(tmp_path, capsys):
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        main(
            [
                str(DATA / "statements.csv"),
                str(DATA / "votes.csv"),
                "-o",
                str(tmp_path),
                "--transcript",
                str(DATA / "meeting_transcript.json"),
                "--ollama-url",
                f"http://127.0.0.1:{server.server_port}",
            ]
        )
    finally:
        server.shutdown()
    assert "4/6 statements reached consensus; 2 revised" in capsys.readouterr().out
    body = Handler.seen[-1]
    assert body["model"] == "qwen3:14b" and body["format"] == "json" and body["think"] is False
