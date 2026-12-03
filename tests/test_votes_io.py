from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import delphimeet as dm

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def test_agreement_table_values_and_threshold_boundary():
    votes = pd.DataFrame({"S1": [5, 4, 4, 2], "S2": [5, 5, 3, 1], "S3": [4, np.nan, 4, 4]})
    t = dm.agreement_table(votes)
    assert t.loc["S1", "agree_pct"] == 0.75 and t.loc["S1", "consensus"]  # exactly 75% counts
    assert t.loc["S2", "agree_pct"] == 0.5 and not t.loc["S2", "consensus"]
    assert t.loc["S3", "n"] == 3 and t.loc["S3", "agree_pct"] == 1.0  # missing vote not counted
    assert t.loc["S1", "median"] == 4 and t.loc["S1", "iqr"] == pytest.approx(
        0.75
    )  # numpy linear quartiles 3.5-4.25
    assert t.loc["S2", ["n_1", "n_3", "n_5"]].tolist() == [1, 1, 2]


def test_iqr_criterion_and_scale_check():
    votes = pd.DataFrame({"S1": [5, 5, 5, 4, 4, 4, 4, 1]})
    assert dm.agreement_table(votes)["consensus"].iloc[0]
    assert not dm.agreement_table(votes, threshold=0.75, iqr_max=0.5)["consensus"].iloc[0]
    with pytest.raises(ValueError):
        dm.agreement_table(pd.DataFrame({"S1": [6, 4]}))


def test_round_stability():
    r1 = dm.agreement_table(pd.DataFrame({"A": [4, 4, 2, 2], "B": [5, 5, 5, 2]}))
    r2 = dm.agreement_table(pd.DataFrame({"A": [4, 4, 4, 2], "B": [5, 5, 5, 1], "C": [4] * 4}))
    s = dm.round_stability(r1, r2)
    assert list(s.index) == ["A", "B"]
    assert s.loc["A", "change"] == pytest.approx(0.25) and not s.loc["A", "stable"]
    assert s.loc["B", "stable"]


def test_read_example_files():
    st = dm.read_statements(DATA / "statements.csv")
    votes = dm.read_votes(DATA / "votes.csv")
    assert list(votes.columns) == list(st) and len(votes) == 20
    segs = dm.read_segments(DATA / "meeting_transcript.json")
    assert segs[0]["start"] == 0 and "text" in segs[0]


def test_read_votes_rename_and_drop_noncode_columns(tmp_path):
    p = tmp_path / "form.csv"
    pd.DataFrame(
        {"Timestamp": ["x", "y"], "A1 — voto": [4, 5], "C4 — voto": [2, 3], "Commenti": ["a", "b"]}
    ).to_csv(p, index=False)
    v = dm.read_votes(p, rename={"C4": "C3"})
    assert list(v.columns) == ["A1", "C3"]


def test_read_statements_docx_and_srt(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    for line in ["Title of the Delphi", "A1", "First statement.", "A2", "Second statement."]:
        d.add_paragraph(line)
    d.save(tmp_path / "s.docx")
    assert dm.read_statements(tmp_path / "s.docx") == {
        "A1": "First statement.",
        "A2": "Second statement.",
    }

    from delphimeet.transcribe import to_srt

    segs = [
        {"start": 1.5, "end": 3.25, "text": "uno"},
        {"start": 3661.0, "end": 3662.0, "text": "due"},
    ]
    srt = to_srt(segs)
    assert "01:01:01,000 --> 01:01:02,000" in srt
    (tmp_path / "t.srt").write_text(srt, encoding="utf-8")
    assert dm.read_segments(tmp_path / "t.srt") == segs


def test_audio_quality_on_synthetic_wav(tmp_path):
    import wave

    from delphimeet.transcribe import audio_quality

    sr = 16000
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr) * 32767).astype(np.int16)
    signal = np.concatenate([tone, np.zeros(sr, dtype=np.int16)])
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(signal.tobytes())
    q = audio_quality(tmp_path / "a.wav")
    assert q["duration_s"] == 2 and q["silence_fraction"] == pytest.approx(0.5, abs=0.05)
