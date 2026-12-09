"""Complexity classifier: cheap, deterministic, explainable (no LLM call on the hot path).

Score = weighted sum of signals, clipped to [0,1]. Route to large if score >= threshold.
Trade-off: a heuristic costs ~0 ms/$0 but misclassifies edge cases; the router's
quality-escalation path (empty/refusal -> retry on large) is the safety net.
"""
from __future__ import annotations

import re

from .models import ChatRequest, Classification

REASONING = re.compile(
    r"\b(why|explain|analy[sz]e|compare|trade-?offs?|design|architect|prove|derive|"
    r"step[- ]by[- ]step|optimi[sz]e|evaluate|critique|strategy|root cause)\b", re.I)
CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+|\bSELECT\b.+\bFROM\b|=>|#include|\bimport \w+", re.I | re.S)
MATH = re.compile(r"[∑∫√]|\b(integral|derivative|theorem|probability|matrix|equation)\b", re.I)
MULTI = re.compile(r"\b(first|then|finally|additionally|and also|step \d)\b", re.I)
SIMPLE = re.compile(r"^(what is|who is|when (is|was)|define|translate|summari[sz]e|capital of|hi\b|hello\b)", re.I)


class ComplexityClassifier:
    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold

    def classify(self, req: ChatRequest) -> Classification:
        # Explicit caller override wins (useful for evals and for sensitive workloads).
        if req.model == "frontier":
            req.model = "large"  # accept the old alias
        if req.model in ("small", "large"):
            return Classification(1.0 if req.model == "large" else 0.0, req.model, ["forced by caller"])

        text = req.last_user_text()
        words = len(text.split())
        score, why = 0.0, []

        if words > 150:
            score += 0.30; why.append(f"long prompt ({words} words)")
        elif words > 50:
            score += 0.15; why.append(f"medium prompt ({words} words)")
        if CODE.search(text):
            score += 0.30; why.append("contains code")
        if MATH.search(text):
            score += 0.25; why.append("math content")
        n = len(REASONING.findall(text))
        if n:
            score += min(0.15 * n, 0.35); why.append(f"{n} reasoning keyword(s)")
        if MULTI.search(text) or text.count("?") > 1:
            score += 0.15; why.append("multi-part request")
        if len(req.messages) > 8:
            score += 0.10; why.append("long conversation")
        if SIMPLE.search(text.strip()) and words < 25:
            score -= 0.25; why.append("simple lookup pattern")

        score = max(0.0, min(1.0, score))
        tier = "large" if score >= self.threshold else "small"
        return Classification(round(score, 2), tier, why or ["no complexity signals"])
