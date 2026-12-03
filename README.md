# delphi-meeting-pipeline

[![tests](https://github.com/Andrea-Perri/delphi-meeting-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/Andrea-Perri/delphi-meeting-pipeline/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Between two rounds of a modified Delphi, the panel usually meets to discuss the statements
that did not reach consensus. The steering committee then has to rewrite those statements
from the votes, the free comments and an hour or more of recorded discussion, and later has
to explain where each new wording came from.

This package covers that step. Everything runs on the committee's own computer.

1. Votes: agreement per statement (share of votes ≥ 4, threshold 75% by default), median, IQR,
   the full distribution, an optional IQR criterion and stability between rounds.
2. Transcription of the meeting recordings with faster-whisper (Whisper large-v3 by default) on
   the local GPU or CPU. Several recordings of the same meeting are processed together.
3. Each part of the discussion is linked to the statement it is about.
4. For each statement below threshold, a local LLM (through Ollama) drafts a new wording. Every
   proposed change has to cite the numbered excerpts of the discussion it is based on; a citation
   to an excerpt the model was never shown gets flagged.
5. A Markdown report with the agreement table, the old and new wording with a word-level diff,
   the concerns raised, and each change with its evidence and the quoted excerpts with timestamps.

Each LLM call goes into `audit_log.jsonl` (prompt, raw answer, parsed answer, model, time), so
anyone can check later what the model saw and what it replied. The model only drafts; the
committee decides.

I built it for national consensus statements in paediatric respiratory medicine (SIMRI), but it
works for any Delphi with Likert votes and a recorded meeting.

## Install

```bash
pip install "delphi-meeting-pipeline[asr,docx] @ git+https://github.com/Andrea-Perri/delphi-meeting-pipeline"
```

| Extra | Adds | Needed for |
|---|---|---|
| `asr` | faster-whisper, imageio-ffmpeg | transcribing recordings (an existing transcript can be used without it) |
| `nlp` | sentence-transformers | multilingual embeddings for the mapping (`--embeddings`) |
| `docx` | python-docx | reading statements from a Word file |

For the revisions, install [Ollama](https://ollama.com) and pull a model, e.g.
`ollama pull qwen3:14b` (about 9 GB of VRAM; a smaller model works on a laptop, with weaker drafts).

## Usage

```bash
delphimeet statements.docx "Delphi (Risposte).xlsx" -o round1/ \
    --recording meeting_cam1.mp4 --recording meeting_phone.m4a \
    --model qwen3:14b --topic "asthma remission in children" --rename C4=C3
```

```python
import delphimeet as dm

res = dm.run("statements.csv", "votes.xlsx", "round1/",
             recordings=["meeting.mp4"], model=dm.OllamaModel("qwen3:14b"))
res["table"]                     # agreement per statement
res["revisions"]["A2"]["answer"]  # proposed wording, concerns, changes with evidence
```

With `--model none` the votes are computed and the prompts are written to `prompts/` without
calling a model, so the committee can read what would be sent.

### Inputs

| Input | Format |
|---|---|
| Statements | CSV with `code,text`; JSON `{code: text}`; or a .docx where each code (`A1`, `S3`, …) is a paragraph followed by the statement |
| Votes | Google Forms / Microsoft Forms export (.xlsx) or CSV, one row per panellist. Columns are matched by the code they start with (`A1 — voto` → `A1`); timestamp and comment columns are ignored. `--rename C4=C3` fixes codes that differ between form and document |
| Discussion | Audio or video files (anything ffmpeg reads), or existing transcripts (.json from this package, or .srt) |

### Outputs

```
round1/
├── agreement.csv          votes per statement
├── discussion_map.csv     every turn of the discussion, the statement it was linked to, and how
├── transcripts/           .json and .srt per recording (with timestamps)
├── revisions.json         one entry per revised statement (checkpoint: re-running skips them)
├── audit_log.jsonl        every model call
├── report.md              the report for the steering committee
└── summary.json           below threshold / revised / failed
```

On the next run a revision is reused only if its prompt hasn't changed. New votes, excerpts or
wording mean the statement is revised again.

## How the discussion is linked to statements

Panels discuss the statements in order and usually say which one they are on ("passiamo ad
A3", "the fourth statement"). A transcript segment that names a statement starts a new turn and
becomes an anchor; the turns after it belong to that statement until another one is named.
Greetings and procedural talk before the first anchor are dropped. If a recording never names a
statement, each turn goes to the statement closest in meaning.

You can also let a turn move to a statement closer in meaning while an anchor is active
(`override_margin`), but this is off by default. On meeting-like text it sent objections to the
wrong place: a remark about involving the paediatrician in a school protocol ended up under the
statement about the paediatrician. On the example transcript the anchors alone put all 17 turns
under the right statement, with keyword matching and with sentence embeddings.

## Example

`examples/` has a made-up Delphi (6 statements on asthma management at school, 20 panellists,
one meeting transcript). It does not come from any real consensus.

```bash
python examples/run_example.py
```

A2 and B1 fall below 75%, and the A2 prompt sent to the model looks like this:

```
STATEMENT A2
"Il piano d'azione scolastico dovrebbe essere aggiornato a ogni visita di controllo."

VOTES (n = 20, scale 1-5)
agreement (>= 4): 50%, required 75%
median 3.5, IQR 2.75-4
distribution: 1: 1, 2: 4, 3: 5, 4: 7, 5: 3

DISCUSSION EXCERPTS
[E1] (meeting_transcript 02:30) Passiamo ad A2. Qui l'accordo è basso, solo la metà. Il problema
secondo me è la frase a ogni visita di controllo. [...] Proporrei di aggiornarlo almeno una volta
l'anno, a inizio anno scolastico, e comunque ogni volta che cambia la terapia. [...]
```

## Privacy

The recordings of a consensus meeting are personal data of the panellists. The package never
sends audio, transcripts or votes anywhere: Whisper runs locally and the LLM is reached through
Ollama on `localhost` or on a server you control. `.gitignore` excludes recordings, form exports
and output folders. Tell the panellists that the meeting will be recorded and transcribed.

## Limits

- Whisper gets drug names, acronyms and overlapping voices wrong. Check the quoted excerpts
  against the recording before relying on them.
- The new wordings are drafts for the committee to edit. They are not Delphi results: the next
  round of votes is.
- The LLM sees at most `max_excerpt_chars` (3,000) characters of discussion per statement. Long
  debates are cut, and the turns where the statement is named are kept first.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests cover:
- agreement statistics, including the case exactly at threshold;
- reading Forms exports, .docx and .srt files;
- anchor detection with codes, Italian and English ordinals and numbers;
- turn building and mapping;
- JSON extraction from noisy model output;
- retries, the audit log and checkpoint invalidation;
- flagging of evidence the model invented;
- the full pipeline and the CLI against a fake Ollama server.

## Citation

See `CITATION.cff`.

## Licence

MIT © 2026 Andrea Perri
