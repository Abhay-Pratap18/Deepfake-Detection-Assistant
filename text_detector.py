"""
Text AI-Detection Module — Deepfake Detection Assistant
=======================================================
Implements a linguistic and stylometric analysis engine to evaluate text for AI signatures.

Features examined:
- Sentence length variation & burstiness (LLMs exhibit low variance/uniformity)
- Lexical diversity (Type-Token Ratio / vocabulary richness)
- Syntactic uniformity and transition adverbial frequency
- Formal academic / robotic phrasing patterns

Note: AI text detection is fundamentally probabilistic.
This engine is transparent about its heuristic methodology and limitations.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Any

MODEL_STATUS: dict[str, Any] = {
    "available": False,
    "type": "linguistic_heuristic",
    "name": "Linguistic Stylometric Engine",
    "note": (
        "Running heuristic stylometric analysis. No fine-tuned neural transformer (e.g. RoBERTa) "
        "is currently loaded. Results are probabilistic estimates and should be verified independently."
    ),
}

COMMON_AI_PATTERNS = [
    (r"\b(furthermore|moreover|in conclusion|to summarize|in summary)\b", "Predictable transition marker"),
    (r"\b(it is important to note that|it is worth noting that|it should be noted that)\b", "Hedging boilerplate"),
    (r"\b(plays a (crucial|vital|significant|pivotal) role)\b", "Formulaic significance trope"),
    (r"\b(testament to|delve into|tapestry of|beacon of)\b", "Common LLM stylistic cliche"),
    (r"\b(not only\b.*?\bbut also)\b", "Balanced parallel construct"),
    (r"\b(ensures that|facilitates the|enhances the overall)\b", "Passive corporate voice"),
]


@dataclass
class SentenceAnalysis:
    text: str
    word_count: int
    ai_score: float  # 0.0 to 1.0
    is_suspicious: bool
    flags: list[str] = field(default_factory=list)


@dataclass
class TextAnalysisResult:
    ai_probability: float  # 0 - 100
    human_probability: float  # 0 - 100
    classification: str  # Likely AI-generated | Likely Human-written | Inconclusive
    confidence_level: str  # Low | Moderate | Substantial
    word_count: int
    sentence_count: int
    avg_sentence_length: float
    burstiness_score: float
    lexical_diversity: float
    sentences: list[SentenceAnalysis]
    model_status: dict[str, Any]
    warnings: list[str]
    summary_report: str


