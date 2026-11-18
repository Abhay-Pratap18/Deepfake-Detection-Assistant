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


def _clean_and_split_sentences(text: str) -> list[str]:
    raw_sents = re.split(r"(?<=[.!?])\s+", text.strip())
    # Filter empty or extremely short fragments
    return [s.strip() for s in raw_sents if len(s.strip()) > 6]


def _count_words(text: str) -> int:
    return len(re.findall(r"\b[A-Za-z0-9'-]+\b", text))


def _compute_ttr(text: str) -> float:
    words = [w.lower() for w in re.findall(r"\b[A-Za-z0-9'-]+\b", text)]
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def _compute_burstiness(sentence_word_counts: list[int]) -> float:
    """
    Computes normalized standard deviation of sentence lengths.
    Human text typically exhibits high variance (bursty: some short, some long sentences).
    AI text is notably uniform.
    """
    if len(sentence_word_counts) < 2:
        return 0.0
    mean = statistics.mean(sentence_word_counts)
    if mean == 0:
        return 0.0
    stdev = statistics.stdev(sentence_word_counts)
    # Coefficient of variation (CV)
    return round(stdev / mean, 3)


def _evaluate_sentence(sentence: str, avg_len: float) -> SentenceAnalysis:
    wc = _count_words(sentence)
    flags: list[str] = []
    score = 0.25  # baseline neutral prior

    # 1. Check length deviation from mean
    diff = abs(wc - avg_len)
    if diff <= 2.5 and 14 <= wc <= 28:
        score += 0.20
        flags.append("Statistically uniform length")

    # 2. Pattern scan for common LLM tropes
    for pattern, label in COMMON_AI_PATTERNS:
        if re.search(pattern, sentence, re.IGNORECASE):
            score += 0.22
            flags.append(label)

    # 3. Check for contractions in longer sentences
    # Humans use contractions frequently in informal or semi-formal text
    contractions = re.findall(r"\b\w+'[a-z]{1,2}\b", sentence, re.IGNORECASE)
    if wc >= 18 and not contractions:
        score += 0.08

    # 4. Extreme long sentences or conversational quirks reduce AI score
    if wc < 6 or wc > 45:
        score -= 0.15

    score = max(0.05, min(0.95, score))
    is_suspicious = score >= 0.55

    return SentenceAnalysis(
        text=sentence,
        word_count=wc,
        ai_score=round(score, 3),
        is_suspicious=is_suspicious,
        flags=flags,
    )


def analyse_text(text: str) -> TextAnalysisResult:
    """Run multi-feature stylometric evaluation."""
    warnings = [
        "AI text detection is probabilistic. Models can produce false positives on formal, technical, or non-native writing.",
        "Short snippets (< 60 words) do not provide sufficient statistical power for reliable linguistic analysis.",
        "This tool is intended for screening assistance and does not prove authorship.",
    ]

    text = text.strip()
    sentences = _clean_and_split_sentences(text)
    total_words = _count_words(text)
    sent_count = len(sentences)

    if total_words < 20 or sent_count == 0:
        return TextAnalysisResult(
            ai_probability=0.0,
            human_probability=0.0,
            classification="Inconclusive",
            confidence_level="Low",
            word_count=total_words,
            sentence_count=sent_count,
            avg_sentence_length=0.0,
            burstiness_score=0.0,
            lexical_diversity=0.0,
            sentences=[],
            model_status=MODEL_STATUS,
            warnings=[*warnings, "Input text is too brief to analyze."],
            summary_report="Text is too brief for statistical evaluation.",
        )

    lengths = [_count_words(s) for s in sentences]
    avg_len = round(statistics.mean(lengths), 1)
    burstiness = _compute_burstiness(lengths)
    ttr = round(_compute_ttr(text), 3)

    if total_words < 60:
        warnings.append("Sample contains fewer than 60 words. Predictions have low statistical reliability.")

    # Evaluate individual sentences
    sent_analyses = [_evaluate_sentence(s, avg_len) for s in sentences]

    # Aggregated metrics:
    # 1. Burstiness component: AI has low burstiness (CV < 0.35)
    # Human text often has CV >= 0.50
    if burstiness < 0.28:
        burst_ai_factor = 0.85
    elif burstiness < 0.42:
        burst_ai_factor = 0.55
    else:
        burst_ai_factor = 0.25

    # 2. Vocabulary repetition (TTR):
    # LLMs frequently repeat academic vocabulary while human prose varies
    if ttr < 0.50:
        ttr_ai_factor = 0.70
    elif ttr < 0.65:
        ttr_ai_factor = 0.48
    else:
        ttr_ai_factor = 0.30

    # 3. Sentence heuristics aggregate
    sent_avg = statistics.mean([s.ai_score for s in sent_analyses])

    # Combined composite probability:
    composite_ai = (burst_ai_factor * 0.35) + (ttr_ai_factor * 0.25) + (sent_avg * 0.40)
    composite_ai = max(0.04, min(0.96, composite_ai))

    ai_pct = round(composite_ai * 100.0, 1)
    human_pct = round((1.0 - composite_ai) * 100.0, 1)

    # Classification
    if 44.0 <= ai_pct <= 56.0 or total_words < 40:
        classification = "Inconclusive"
        conf_level = "Low"
    elif ai_pct > 56.0:
        classification = "Likely AI-generated"
        conf_level = "Substantial" if ai_pct > 75 else "Moderate"
    else:
        classification = "Likely Human-written"
        conf_level = "Substantial" if human_pct > 75 else "Moderate"

    summary = (
        f"Input contains {total_words} words across {sent_count} sentences. "
        f"Average sentence length is {avg_len} words with a burstiness index of {burstiness} "
        f"and lexical diversity (TTR) of {ttr}."
    )

    return TextAnalysisResult(
        ai_probability=ai_pct,
        human_probability=human_pct,
        classification=classification,
        confidence_level=conf_level,
        word_count=total_words,
        sentence_count=sent_count,
        avg_sentence_length=avg_len,
        burstiness_score=burstiness,
        lexical_diversity=ttr,
        sentences=sent_analyses,
        model_status=MODEL_STATUS,
        warnings=warnings,
        summary_report=summary,
    )
