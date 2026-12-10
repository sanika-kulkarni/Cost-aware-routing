"""Regression gate for the classifier, using the labelled sets in bench/.
Over-routing (easy -> large) wastes money; under-routing (hard -> small) risks quality. Gate both, separately."""
import json
import pathlib

import pytest

from gateway.classifier import ComplexityClassifier
from gateway.models import ChatMessage, ChatRequest

BENCH = pathlib.Path(__file__).resolve().parents[1] / "bench"


def _rows(name):
    return [json.loads(l) for l in (BENCH / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def _predict(rows):
    c = ComplexityClassifier()
    return [(r, c.classify(ChatRequest(messages=[ChatMessage(role="user", content=r["prompt"])])).tier) for r in rows]


@pytest.mark.parametrize("name", ["routing_dataset.jsonl", "routing_holdout.jsonl"])
def test_no_over_routing_and_hard_recall_floor(name):
    res = _predict(_rows(name))
    over = [r["prompt"] for r, t in res if r["label"] == "small" and t == "large"]
    hard = [(r, t) for r, t in res if r["label"] == "large"]
    recall = sum(t == "large" for _, t in hard) / len(hard)
    assert not over, f"easy prompts routed to the large model: {over}"
    assert recall >= 0.70, f"hard-prompt recall fell to {recall:.2f}"
