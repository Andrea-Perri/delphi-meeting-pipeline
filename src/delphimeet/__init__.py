"""Delphi consensus rounds: agreement statistics, meeting transcripts mapped to statements,
and evidence-anchored revisions drafted by a local LLM."""

from .io import read_segments, read_statements, read_votes
from .mapping import build_turns, excerpts_for, explicit_reference, keyword_embedder, map_discussion
from .pipeline import run
from .report import build_report, word_diff
from .revise import OllamaModel, Reviser, first_json_object
from .votes import agreement_table, round_stability

__all__ = [
    "OllamaModel",
    "Reviser",
    "agreement_table",
    "build_report",
    "build_turns",
    "excerpts_for",
    "explicit_reference",
    "first_json_object",
    "keyword_embedder",
    "map_discussion",
    "read_segments",
    "read_statements",
    "read_votes",
    "round_stability",
    "run",
    "word_diff",
]
__version__ = "0.1.0"
