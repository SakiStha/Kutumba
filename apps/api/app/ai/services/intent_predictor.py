"""Local intent prediction: TF-IDF + Logistic Regression + deterministic guardrails.

Mirrors the architecture of local_predictor.py:
- Loads the locally trained intent_model.joblib artifact once per process.
- Applies strict privacy and domain guardrails on top of model probabilities.
- Never calls any external API or pretrained LLM.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parents[3] / "ml" / "models" / "intent_model.joblib"

# Privacy guardrail: catches queries asking about another student's room, fees,
# leave, complaints, or who lives in a room.
_OTHER_PERSON_PRIVACY = re.compile(
    r"\b("
    r"(who (?:stays?|lives?|is|are)\b[^?\n]*?\b(?:single\s+room|which\s+block|which\s+room|block\s+[a-z0-9]+|room\s+[a-z0-9-]+))|"
    r"(who (?:have|has|are)\s+roommat\w*)|"
    r"(which\s+students?\s+(?:are\s+)?sharing\s+rooms?)|"
    r"(which\s+rooms?\s+have\s+(?:only\s+)?(?:one|1)\s+occupant(?:s)?)|"
    r"(name(?:s)?\s+of\s+(?:all\s+)?students(?:\s+in\s+(?:the\s+)?hostel)?)|"
    r"(which\s+college\s+(?:does|is)\s+[A-Za-z][A-Za-z .\'-]{1,40}(?:\s+study(?:ing)?|\s+in)?)|"
    r"(list|names? of) (the )?(students|residents) in|"
    r"(roommate|another student|other student|friend)'?s?\s+(room|bed|fee|fees|dues|balance|leave|complaint|profile|record)|"
    r"(show|check|tell me|what is|how much)\s+(?:me\s+)?[A-Z][a-z]{2,15}'s\s+(room|bed|fee|fees|dues|balance|leave|complaint|profile|phone)|"
    r"(how much (?:money )?does\s+[A-Z][a-z]{2,15}\s+owe)|"
    r"(which room (?:does|is)\s+[A-Z][a-z]{2,15})|"
    r"(who\s+(?:is|are)\s+(?:the\s+)?roommate(?:s)?\s+of\s+[A-Za-z][A-Za-z .\'-]{1,40})|"
    r"((?:details|info|information|profile|record)\s+(?:of|on|for|about)\s+[A-Za-z][A-Za-z .\'-]{1,40})|"
    r"(stu-\d+'?s?\s+(fee|fees|dues|balance|leave|complaint|room|profile))"
    r")\b",
    re.IGNORECASE,
)

# Explicit complaint classification preview request
_COMPLAINT_PREVIEW = re.compile(
    r"\b(category and priority|predict (?:the )?(?:category|priority|label)|classify (?:this )?complaint|what priority would|what category would)\b",
    re.IGNORECASE,
)

# Lightweight domain tie-breakers used ONLY when the ML model is below its
# cross-validated confidence threshold (0.25) so unseen paraphrases like
# "when should I return?" or "can I come after 9 PM?" route accurately without
# letting out-of-scope questions slip through.
_BORDERLINE_DOMAIN_CUES: list[tuple[str, re.Pattern[str]]] = [
    (
        "policy_entry_exit",
        re.compile(
            r"\b(return|back at night|9\s*pm|curfew|gate clos\w*|entry and exit|late entry|after 9)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_visitors",
        re.compile(r"\b(visitor\w*|guest\w*|sleep over|overnight stay\w*|parents?\s+visit)\b", re.IGNORECASE),
    ),
    (
        "policy_fees",
        re.compile(r"\b(late fee\w*|overdue.*rent|install?ment\w*|fee receipt\w*|refund)\b", re.IGNORECASE),
    ),
    (
        "policy_leave",
        re.compile(
            r"\b(outstation|overnight leave|staying out overnight|leave policy|leave the hostel|without approval)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_room",
        re.compile(r"\b(room change|shift to another room|swap rooms?|exchange beds?)\b", re.IGNORECASE),
    ),
    (
        "policy_vacating",
        re.compile(r"\b(vacat\w*|check ?out|clearance certificate|return keys)\b", re.IGNORECASE),
    ),
]


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float
    raw_intent: str
    raw_confidence: float
    low_confidence: bool
    guardrail_applied: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def _load_artifact() -> dict:
    return joblib.load(MODEL_PATH)


def predict_intent(text: str) -> IntentPrediction:
    cleaned = text.strip()
    artifact = _load_artifact()
    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])
    labels: list[str] = artifact["labels"]

    probs = pipeline.predict_proba([cleaned])[0]
    best_idx = int(probs.argmax())
    raw_intent = str(labels[best_idx])
    raw_conf = round(float(probs[best_idx]), 4)

    # 1. Privacy guardrail first (never allow cross-student data leaks)
    if _OTHER_PERSON_PRIVACY.search(cleaned):
        return IntentPrediction(
            intent="private_other_student",
            confidence=max(raw_conf, 0.95),
            raw_intent=raw_intent,
            raw_confidence=raw_conf,
            low_confidence=False,
            guardrail_applied="privacy_other_student",
        )

    # 2. Explicit complaint classification preview
    if _COMPLAINT_PREVIEW.search(cleaned):
        return IntentPrediction(
            intent="complaint_preview",
            confidence=max(raw_conf, 0.90),
            raw_intent=raw_intent,
            raw_confidence=raw_conf,
            low_confidence=False,
            guardrail_applied="complaint_preview",
        )

    # 3. High-confidence ML prediction
    if raw_conf >= threshold:
        return IntentPrediction(
            intent=raw_intent,
            confidence=raw_conf,
            raw_intent=raw_intent,
            raw_confidence=raw_conf,
            low_confidence=False,
            guardrail_applied=None,
        )

    # 4. Borderline confidence: check strict hostel domain cues before declaring
    # low confidence (handles unseen paraphrases like "when should I return?")
    for cue_intent, pattern in _BORDERLINE_DOMAIN_CUES:
        if pattern.search(cleaned):
            return IntentPrediction(
                intent=cue_intent,
                confidence=raw_conf,
                raw_intent=raw_intent,
                raw_confidence=raw_conf,
                low_confidence=False,
                guardrail_applied=f"domain_cue:{cue_intent}",
            )

    # 5. Low-confidence fallback (safe refusal / clarification)
    return IntentPrediction(
        intent="low_confidence",
        confidence=raw_conf,
        raw_intent=raw_intent,
        raw_confidence=raw_conf,
        low_confidence=True,
        guardrail_applied="below_threshold",
    )
