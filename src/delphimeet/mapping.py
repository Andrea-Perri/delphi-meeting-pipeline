"""Link each part of the meeting discussion to the statement it is about.

Segments are grouped into turns. A turn that names a statement ("passiamo ad A3", "the second
statement") becomes an anchor, and the following turns inherit it, because panels go through
statements in order. Talk before the first anchor (greetings, procedure) is left unassigned.
A recording in which no statement is ever named falls back to semantic similarity, turn by turn.

Moving an anchored turn to a semantically closer statement (``override_margin``) is off by
default: in tests on meeting-like text it moved objections to the wrong statement whenever a
panellist mentioned a word that belongs to another one (for example "pediatra").

``embed`` is any callable mapping a list of strings to a 2-D array. Without one, a hashed
bag-of-words embedding is used, which needs no model download.
"""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections.abc import Callable

import numpy as np

Embedder = Callable[[list[str]], np.ndarray]

ORDINALS = {
    "it": "primo secondo terzo quarto quinto sesto settimo ottavo nono decimo undicesimo "
    "dodicesimo tredicesimo quattordicesimo quindicesimo".split(),
    "en": "first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
    "twelfth thirteenth fourteenth fifteenth".split(),
}

STOPWORDS = set(
    """a ad al alla alle allo agli ai anche che chi ci come con cosa cui da dal dalla dei del
    della delle dello di e ed gli ha hanno ho il in io la le lo ma mi ne nei nel nella no noi non
    o per però più poi quale quando questo questa quindi se si sia siamo sono su sul sulla tra
    un una uno va è cioè diciamo allora ok bene proprio
    the of and to in is it that for on with as be are this was by an or not at from but have""".split()
)


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9]{3,}", text) if t not in STOPWORDS]


def keyword_embedder(dim: int = 1024) -> Embedder:
    """Hashed bag of words with crude stemming (first 6 letters); offline fallback."""

    def embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim))
        for i, t in enumerate(texts):
            for tok in _tokens(t):
                out[i, zlib.crc32(tok[:6].encode()) % dim] += 1
        return out

    return embed


def sentence_transformer(
    model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
) -> Embedder:
    """Multilingual sentence embeddings (``pip install .[nlp]``)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        return model.encode(list(texts), convert_to_numpy=True)

    return embed


def build_turns(
    segments: list[dict],
    gap_s: float = 30.0,
    max_s: float = 90.0,
    codes: list[str] | None = None,
    source: str = "",
) -> list[dict]:
    """Merge consecutive segments into turns.

    A new turn starts after a pause longer than ``gap_s``, when a turn would exceed ``max_s``
    seconds, or (if ``codes`` is given) at a segment that names a statement, so that the
    switch to a new statement is not buried inside the previous turn.
    """
    turns: list[dict] = []
    for s in segments:
        names = codes is not None and explicit_reference(s["text"], codes) is not None
        if (
            turns
            and not names
            and s["start"] - turns[-1]["end"] <= gap_s
            and s["end"] - turns[-1]["start"] <= max_s
        ):
            turns[-1]["end"] = s["end"]
            turns[-1]["text"] += " " + s["text"].strip()
        else:
            turns.append(
                {"source": source, "start": s["start"], "end": s["end"], "text": s["text"].strip()}
            )
    return turns


def explicit_reference(text: str, codes: list[str]) -> str | None:
    """Statement named in ``text`` by code ("A3") or by ordinal ("terzo statement")."""
    found = re.findall(r"\b(" + "|".join(map(re.escape, codes)) + r")\b", text)
    if found:
        return found[-1]  # the last one named is where the discussion is going
    low = text.lower()
    for words in ORDINALS.values():
        m = re.findall(r"\b(" + "|".join(words) + r")\s+(?:statement|affermazione|item)\b", low)
        if m and words.index(m[-1]) < len(codes):
            return codes[words.index(m[-1])]
    m = re.findall(r"\b(?:statement|affermazione)\s+(?:n\.?\s*|numero\s+)?(\d{1,2})\b", low)
    if m and 1 <= int(m[-1]) <= len(codes):
        return codes[int(m[-1]) - 1]
    return None


def _unit(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, float)
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norm == 0, 1, norm)


def map_discussion(
    turns: list[dict],
    statements: dict[str, str],
    embed: Embedder | None = None,
    override_margin: float | None = None,
    min_similarity: float = 0.0,
) -> list[dict]:
    """Add ``statement``, ``how`` and ``similarity`` to each turn (new dicts are returned).

    ``how`` is explicit, anchor, semantic-override, semantic (no anchor anywhere in the
    recording) or unassigned (``statement`` None: before the first anchor, or a semantic
    match below ``min_similarity``). Similarities depend on the embedder, so thresholds are
    not comparable between embedders.
    """
    if not turns:
        return []
    embed = embed or keyword_embedder()
    codes = list(statements)
    sims = _unit(embed([t["text"] for t in turns])) @ _unit(embed(list(statements.values()))).T
    named = [explicit_reference(t["text"], codes) for t in turns]
    anchored = any(named)
    out, current = [], None
    for i, t in enumerate(turns):
        best = int(np.argmax(sims[i]))
        if named[i]:
            current = code = named[i]
            how = "explicit"
        elif not anchored:
            code, how = codes[best], "semantic"
        elif current is None:
            code, how = None, "unassigned"
        elif (
            override_margin is not None
            and sims[i, best] - sims[i, codes.index(current)] > override_margin
        ):
            code, how = codes[best], "semantic-override"
        else:
            code, how = current, "anchor"
        sim = float(sims[i, codes.index(code)]) if code else float(sims[i, best])
        if how == "semantic" and sim < min_similarity:
            code, how = None, "unassigned"
        out.append({**t, "statement": code, "how": how, "similarity": sim})
    return out


def excerpts_for(mapped: list[dict], code: str, max_chars: int = 3000) -> list[dict]:
    """Turns assigned to ``code``, explicit first then by similarity, within a character budget."""
    rank = {"explicit": 0, "anchor": 1, "semantic-override": 1, "semantic": 2, "unassigned": 3}
    pool = sorted(
        (t for t in mapped if t["statement"] == code),
        key=lambda t: (rank[t["how"]], -t["similarity"]),
    )
    picked, used = [], 0
    for t in pool:
        if used >= max_chars:
            break
        picked.append({**t, "text": t["text"][: max_chars - used]})
        used += len(picked[-1]["text"])
    return sorted(picked, key=lambda t: (t["source"], t["start"]))
