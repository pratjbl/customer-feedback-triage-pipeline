"""Project F — Joint sentiment + intent classification pipeline.

Architecture:
    - A RoBERTa encoder (or compatible HF model) feeds two heads:
        * sentiment: single-label over {very_negative, negative, neutral, positive, very_positive}
        * intent:    multi-label over an 8-category support taxonomy.
    - In production, both heads are linear projections on the [CLS] token.
      In this prototype, the production code path is described and the
      runtime defaults to a deterministic lexicon + keyword classifier so
      the pipeline is exercisable end-to-end without a model download.

Batch-processing entrypoint simulates a customer support triage queue.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import re
from collections import Counter
from typing import Iterable

log = logging.getLogger("project_f.classifier")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


# --------------------------------------------------------------------------- #
# Taxonomy
# --------------------------------------------------------------------------- #
INTENT_LABELS: list[str] = [
    "Refund",
    "Feature Request",
    "Complaint",
    "Bug Report",
    "Billing Issue",
    "Account Access",
    "Praise",
    "General Inquiry",
]

SENTIMENT_LABELS: list[str] = [
    "very_negative", "negative", "neutral", "positive", "very_positive",
]


# --------------------------------------------------------------------------- #
# Config + result types
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class ClassifierConfig:
    model_name: str = os.getenv("ENCODER_MODEL", "roberta-base")
    intent_threshold: float = 0.35
    force_mock: bool = os.getenv("FORCE_MOCK", "0") == "1"


@dataclasses.dataclass
class Prediction:
    text: str
    sentiment: str
    sentiment_score: float
    intents: list[tuple[str, float]]   # multi-label (label, prob) sorted desc
    backend: str

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "sentiment": self.sentiment,
            "sentiment_score": round(self.sentiment_score, 4),
            "intents": [{"label": lbl, "score": round(p, 4)} for lbl, p in self.intents],
            "backend": self.backend,
        }


# --------------------------------------------------------------------------- #
# Mock backend — deterministic lexicon + keyword rules
# --------------------------------------------------------------------------- #
_POS = {"love", "great", "excellent", "awesome", "amazing", "perfect", "fantastic",
        "happy", "good", "wonderful", "thanks", "thank", "best", "smooth"}
_NEG = {"bad", "terrible", "awful", "broken", "crash", "crashes", "hate", "worst",
        "slow", "buggy", "fail", "failed", "error", "frustrated", "angry", "useless",
        "garbage", "horrible", "stuck", "refund"}
_INTENSIFIERS = {"very", "really", "extremely", "absolutely", "totally", "completely"}

_INTENT_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "Refund": [re.compile(r"\brefund(?:ed)?\b", re.I), re.compile(r"\bmoney\s+back\b", re.I),
               re.compile(r"\bcharge.*back\b", re.I)],
    "Feature Request": [re.compile(r"\b(?:wish|hope|please add|would be (?:great|nice)|feature request|could you add)\b", re.I),
                        re.compile(r"\bsupport for\b", re.I)],
    "Complaint": [re.compile(r"\b(?:disappointed|unacceptable|frustrat\w*|terrible|awful|horrible|worst)\b", re.I)],
    "Bug Report": [re.compile(r"\b(?:bug|crash\w*|error|exception|stack trace|not working|broken|freeze)\b", re.I)],
    "Billing Issue": [re.compile(r"\b(?:invoice|charged|charge|billing|subscription|payment|overcharg\w*)\b", re.I)],
    "Account Access": [re.compile(r"\b(?:login|log in|password|locked out|2fa|mfa|can't (?:access|sign in)|reset)\b", re.I)],
    "Praise": [re.compile(r"\b(?:love|amazing|excellent|fantastic|awesome|great job|thank you|best)\b", re.I)],
    "General Inquiry": [re.compile(r"\b(?:how do i|how to|question|wondering|can you tell me|where is)\b", re.I)],
}

_WORD_RE = re.compile(r"[A-Za-z'][A-Za-z'\-]+")


class _MockClassifier:
    name = "lexicon-mock"

    def __init__(self, cfg: ClassifierConfig) -> None:
        self.cfg = cfg

    def _sentiment(self, text: str) -> tuple[str, float]:
        words = [w.lower() for w in _WORD_RE.findall(text)]
        score = 0
        prev_intensifier = False
        for w in words:
            if w in _INTENSIFIERS:
                prev_intensifier = True
                continue
            delta = 0
            if w in _POS:
                delta = 1
            elif w in _NEG:
                delta = -1
            if delta and prev_intensifier:
                delta *= 2
            score += delta
            prev_intensifier = False
        # Map to 5-class
        if score <= -3:
            label, conf = "very_negative", min(0.95, 0.6 + 0.1 * abs(score))
        elif score <= -1:
            label, conf = "negative", 0.7
        elif score == 0:
            label, conf = "neutral", 0.55
        elif score < 3:
            label, conf = "positive", 0.7
        else:
            label, conf = "very_positive", min(0.95, 0.6 + 0.1 * score)
        return label, conf

    def _intent(self, text: str) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for label, patterns in _INTENT_PATTERNS.items():
            hits = sum(1 for p in patterns if p.search(text))
            if hits:
                # squashing function so 1 hit ≈ 0.55, 2 ≈ 0.78, 3+ ≈ 0.9
                scores[label] = min(0.95, 1 - 0.5 ** hits)
        # Threshold
        kept = [(lbl, s) for lbl, s in scores.items() if s >= self.cfg.intent_threshold]
        kept.sort(key=lambda x: x[1], reverse=True)
        if not kept:
            kept = [("General Inquiry", 0.50)]
        return kept

    def predict(self, text: str) -> Prediction:
        sent, sscore = self._sentiment(text)
        intents = self._intent(text)
        return Prediction(text=text, sentiment=sent, sentiment_score=sscore,
                          intents=intents, backend=self.name)


# --------------------------------------------------------------------------- #
# Production backend (RoBERTa + dual heads)
# --------------------------------------------------------------------------- #
class _RoBERTaClassifier:
    """Loads a RoBERTa encoder with two classification heads.

    NOTE: the heads are randomly initialised at startup unless `WEIGHTS_PATH`
    is set. This class is a runnable *scaffold* showing the production wiring;
    a fine-tuned checkpoint must be supplied for meaningful predictions.
    """

    name = "roberta-dual-head"

    def __init__(self, cfg: ClassifierConfig) -> None:
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        self._torch = torch
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.model_name)
        self.encoder = AutoModel.from_pretrained(cfg.model_name)
        hidden = self.encoder.config.hidden_size
        self.sent_head = torch.nn.Linear(hidden, len(SENTIMENT_LABELS))
        self.intent_head = torch.nn.Linear(hidden, len(INTENT_LABELS))

        weights = os.getenv("WEIGHTS_PATH")
        if weights and os.path.exists(weights):
            state = torch.load(weights, map_location="cpu")
            self.sent_head.load_state_dict(state["sentiment_head"])
            self.intent_head.load_state_dict(state["intent_head"])
            self.encoder.load_state_dict(state["encoder"])
            log.info("Loaded fine-tuned weights from %s", weights)
        else:
            log.warning("No WEIGHTS_PATH set — heads are randomly initialised.")

        self.encoder.eval()
        self.sent_head.eval()
        self.intent_head.eval()

    @staticmethod
    def _softmax(t):
        return t.softmax(dim=-1)

    def predict(self, text: str) -> Prediction:
        torch = self._torch
        with torch.no_grad():
            enc = self.tok(text, return_tensors="pt", truncation=True, max_length=256)
            out = self.encoder(**enc)
            cls = out.last_hidden_state[:, 0, :]
            sent_logits = self.sent_head(cls)[0]
            intent_logits = self.intent_head(cls)[0]
            sent_probs = self._softmax(sent_logits)
            intent_probs = torch.sigmoid(intent_logits)

        s_idx = int(sent_probs.argmax())
        intents = [
            (INTENT_LABELS[i], float(intent_probs[i]))
            for i in range(len(INTENT_LABELS))
            if float(intent_probs[i]) >= self.cfg.intent_threshold
        ]
        intents.sort(key=lambda x: x[1], reverse=True)
        if not intents:
            top = int(intent_probs.argmax())
            intents = [(INTENT_LABELS[top], float(intent_probs[top]))]

        return Prediction(
            text=text,
            sentiment=SENTIMENT_LABELS[s_idx],
            sentiment_score=float(sent_probs[s_idx]),
            intents=intents,
            backend=self.name,
        )


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class ClassifierPipeline:
    def __init__(self, cfg: ClassifierConfig | None = None) -> None:
        self.cfg = cfg or ClassifierConfig()
        self.backend = self._build()

    def _build(self):
        if self.cfg.force_mock:
            log.info("FORCE_MOCK=1 — using lexicon classifier.")
            return _MockClassifier(self.cfg)
        try:
            return _RoBERTaClassifier(self.cfg)
        except Exception as exc:  # pragma: no cover
            log.warning("RoBERTa unavailable (%s); using lexicon classifier.", exc)
            return _MockClassifier(self.cfg)

    def predict(self, text: str) -> Prediction:
        return self.backend.predict(text)

    def predict_batch(self, texts: Iterable[str]) -> list[Prediction]:
        return [self.backend.predict(t) for t in texts]

    def triage_summary(self, preds: list[Prediction]) -> dict:
        intent_counts: Counter[str] = Counter()
        sent_counts: Counter[str] = Counter()
        for p in preds:
            sent_counts[p.sentiment] += 1
            for lbl, _ in p.intents:
                intent_counts[lbl] += 1
        # Priority: critical = very_negative + (Bug Report or Billing Issue or Account Access)
        critical: list[dict] = []
        for p in preds:
            labels = {lbl for lbl, _ in p.intents}
            if p.sentiment in {"very_negative", "negative"} and labels & {
                "Bug Report", "Billing Issue", "Account Access", "Refund",
            }:
                critical.append(p.to_dict())
        return {
            "total": len(preds),
            "by_sentiment": dict(sent_counts),
            "by_intent": dict(intent_counts),
            "priority_queue": critical,
        }
