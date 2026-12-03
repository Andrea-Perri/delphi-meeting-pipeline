"""Local transcription of meeting recordings with faster-whisper (``pip install .[asr]``).

Audio never leaves the machine. Recordings are first converted to 16 kHz mono WAV with
ffmpeg (system binary, or the one bundled with imageio-ffmpeg).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as err:
        raise RuntimeError("ffmpeg not found: install it or `pip install imageio-ffmpeg`") from err


def extract_audio(media: str | Path, out_dir: str | Path) -> Path:
    """Convert to 16 kHz mono PCM WAV in ``out_dir``; skipped if the WAV already exists."""
    media, out_dir = Path(media), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"{media.stem}.wav"
    if not (wav.exists() and wav.stat().st_size > 0):
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(media), "-vn", "-ac", "1"]
        subprocess.run(cmd + ["-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
    return wav


def audio_quality(wav: str | Path) -> dict:
    """Loudness (RMS dBFS) and share of near-silent 100 ms frames of a 16-bit WAV.

    Used to pick the best of several recordings of the same meeting.
    """
    with wave.open(str(wav), "rb") as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    x = x.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x**2) + 1e-12))
    frame = max(sr // 10, 1)
    n = len(x) // frame
    frames_rms = (
        np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1)) if n else np.array([])
    )
    silent = float(np.mean(frames_rms < np.abs(x).max() * 10 ** (-40 / 20))) if n else 1.0
    return {
        "file": Path(wav).name,
        "duration_s": len(x) / sr,
        "rms_db": 20 * np.log10(rms),
        "silence_fraction": silent,
        "score": 20 * np.log10(rms) - 5 * silent,
    }


def transcribe(
    wav: str | Path,
    out_json: str | Path,
    model_size: str = "large-v3",
    language: str | None = "it",
    device: str = "auto",
    compute_type: str = "default",
) -> list[dict]:
    """Transcribe ``wav`` to segments ``{start, end, text}``; cached in ``out_json``.

    ``device="auto"`` uses CUDA when available. Also writes an .srt next to the JSON.
    """
    out_json = Path(out_json)
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))["segments"]
    from faster_whisper import WhisperModel

    with wave.open(str(wav), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1:
            raise ValueError(f"{wav}: expected 16 kHz mono, run extract_audio first")
        # decoded here so faster-whisper does not depend on its PyAV version
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    segs = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": Path(wav).name,
        "model": model_size,
        "language": info.language,
        "duration": info.duration,
        "segments": segs,
    }
    out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    out_json.with_suffix(".srt").write_text(to_srt(segs), encoding="utf-8")
    return segs


def _ts(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments: list[dict]) -> str:
    return "\n".join(
        f"{i}\n{_ts(s['start'])} --> {_ts(s['end'])}\n{s['text']}\n"
        for i, s in enumerate(segments, start=1)
    )
