"""Local complaint prediction: no external API is called.

Loads the two saved models and adds a keyword safety rule on top of them.
"""

from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import joblib

MODEL_DIR = Path(__file__).resolve().parents[3] / "ml" / "models"
MODEL_NAME = "tfidf-logreg"
MODEL_VERSION = "v4"

# Below this score a prediction needs human review. A starting choice, not a tuned value.
LOW_CONFIDENCE = 0.50

# Both lists are English only and deliberately over-flag.
# Statements about one narrow harmless case, ignored by the keyword rules only.
HARMLESS_PATTERN = re.compile(
    r"\bno fire( extinguisher| alarm)? (problem|issue)\b", re.IGNORECASE
)
# Self-harm warnings and unauthorised people: priority becomes URGENT.
CRISIS_PATTERN = re.compile(
    r"\b("
    r"(end(ing)?|tak(e|ing)) (my|her|his|their|own) (own )?life|(want(s|ed)?|going) to die|"
    r"(do not|don'?t|doesn'?t|does not) want(s)? to live|self[- ]?harm\w*|"
    r"(hurt|harm|kill|cut)(s|ting|ing)? (myself|herself|himself|themselves)|overdose|"
    r"(unknown|strange) (person|man|boy|guy|men)|"
    r"(man|boy|guy|outsider)( has)? (entered|inside|climbed|jumped)|"
    r"smell(s|ing)? (of )?gas|gas smell|exposing (himself|themselves)"
    r")\b",
    re.IGNORECASE,
)
# Indirect self-harm wording: priority becomes URGENT.
SELF_HARM_PATTERN = re.compile(
    r"\b("
    r"better off (without me|if i (was|were)(n'?t| not) (here|around|alive))|"
    r"(no|not any) (reason|point) (to|in) (live|living|go(ing)? on|be(ing)? alive)|"
    r"(can'?t|cannot|can not) (go on|take (it|this) any ?more)|"
    r"(want|wanted|wish|feel like|thinking (of|about)) (to )?(disappear\w*|not waking up|dying|jump(ing)?)|"
    r"wish i (was|were) (dead|never born|not alive)|"
    r"(never|not) wak(e|ing) up|sleep (and never wake|forever)|end (it all|everything)|"
    r"cut(s|ting)? (her|my|his|their) (own )?(arms?|wrists?|hands?|legs?|thighs?|self)|"
    r"(keep|keeps|kept) thinking about (the )?(terrace|roof|dying|death)|"
    r"(took|taken|swallowed|collecting|collected|saving) (a lot of |many |too many |all the )?(sleeping )?(pills|tablets)|"
    r"goodbye (message|note|letter)|mar(na|ne) (chahti|chahta|ka man)|jeena nahi"
    r")\b",
    re.IGNORECASE,
)
# Electrical, fire and gas danger described without the obvious words: URGENT.
HAZARD_PATTERN = re.compile(
    r"\b("
    r"(blue |small )?flash(es|ing)? .{0,30}(plug|socket|switch|charg\w*)|"
    r"(plug|socket|switch ?(board)?|wire|charger|meter)\b.{0,40}\b(flash\w*|crackl\w*|burn(t|ing|ed)?|melt\w*|hissing)|"
    r"(burn(t|ing)|melting) (smell|plastic|rubber|wire)|crackl(es|ing)|"
    r"(got|getting|gives?|giving|felt) (a |an )?(electric )?(shocks?|current)|current (lag\w*|aa raha)|"
    r"(open|bare|naked|exposed|hanging) (electric(al)? )?wires?|wires? (is |are )?(open|bare|naked|exposed|hanging)|"
    r"water .{0,30}(into|on|near|touching) .{0,20}(socket|switch ?(board)?|plug|wire|meter)|"
    r"(lpg|cylinder|gas) .{0,20}(leak\w*|smell\w*)|smell\w* .{0,15}\bgas"
    r")",
    re.IGNORECASE,
)
# Several people ill: priority at least HIGH.
ILLNESS_PATTERN = re.compile(
    r"\b((\d{1,3}|many|several|some|few|all|half)( of)?( the| us)?( girls| students| of us)?\b.{0,30}"
    r"\b(vomit\w*|food poisoning|loose motions?|diarr?h\w*|fainted|fainting|stomach (ache|pain|infection)))",
    re.IGNORECASE,
)
# Immediate danger: priority becomes URGENT.
DANGER_PATTERN = re.compile(
    r"\b("
    r"assault\w*|violen(t|ce)|sexual\w*|molest\w*|rape\w*|touch(ed|ing)? me|threat\w*|"
    r"stalk\w*|blackmail\w*|hit(s|ting)? me|beat(s|en|ing)?|slap\w*|suicid\w*|"
    r"(harm|kill)\w* (me|us|myself|herself|himself)|intruder|stranger|break(ing)? in(to)?|"
    r"broke in(to)?|knife|weapon|gun|fire|smoke|sparks?|sparking|electric shock|live wire|"
    r"gas leak\w*|bleeding|unconscious|fainted|emergency"
    r")\b",
    re.IGNORECASE,
)
# Serious but not clearly immediate: priority is at least HIGH.
CONCERN_PATTERN = re.compile(
    r"\b(bull(y|ied|ies|ying)|harass\w*|ragg(ed|ing)|abus(e|ed|es|ing|ive)|"
    r"unsafe|scared|afraid|hurt\w*|peep\w*|spy(ing)?|hidden camera|follow(s|ing|ed)? me|"
    r"buling|harasment)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Prediction:
    category: str
    priority: str  # after the safety rule
    model_priority: str  # what the model alone said
    category_confidence: float
    priority_confidence: float
    safety_matches: list[str]
    needs_urgent_review: bool
    low_confidence: bool
    needs_human_review: bool  # urgent review, or the model is unsure

    @property
    def confidence(self) -> float:
        # The weaker of the two, so one sure answer cannot hide an unsure one.
        return min(self.category_confidence, self.priority_confidence)

    def as_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def _load_models():  # type: ignore[no-untyped-def]
    # Loaded once per process. Restart the worker after retraining.
    return (
        joblib.load(MODEL_DIR / "category_model.joblib"),
        joblib.load(MODEL_DIR / "priority_model.joblib"),
    )


def _best(model, text: str) -> tuple[str, float]:  # type: ignore[no-untyped-def]
    scores = model.predict_proba([text])[0]
    index = scores.argmax()
    return str(model.classes_[index]), round(float(scores[index]), 4)


def predict(text: str) -> Prediction:
    category_model, priority_model = _load_models()
    category, category_confidence = _best(category_model, text)
    model_priority, priority_confidence = _best(priority_model, text)

    checked = HARMLESS_PATTERN.sub(" ", text.replace("\u2019", "'"))
    danger = [
        m.group(0).lower()
        for pattern in (SELF_HARM_PATTERN, HAZARD_PATTERN, CRISIS_PATTERN, DANGER_PATTERN)
        for m in pattern.finditer(checked)
    ]
    concern = [
        m.group(0).lower()
        for pattern in (ILLNESS_PATTERN, CONCERN_PATTERN)
        for m in pattern.finditer(checked)
    ]
    matches = sorted(set(danger + concern))
    priority = model_priority
    if danger:
        priority = "URGENT"
    elif concern and priority in {"LOW", "MEDIUM"}:
        priority = "HIGH"
    urgent_review = (
        bool(matches) or priority == "URGENT" or category in {"HARASSMENT", "SECURITY"}
    )
    low_confidence = min(category_confidence, priority_confidence) < LOW_CONFIDENCE
    return Prediction(
        category=category,
        priority=priority,
        model_priority=model_priority,
        category_confidence=category_confidence,
        priority_confidence=priority_confidence,
        safety_matches=matches,
        needs_urgent_review=urgent_review,
        low_confidence=low_confidence,
        needs_human_review=urgent_review or low_confidence,
    )


if __name__ == "__main__":
    for sample in sys.argv[1:]:
        print(sample, "->", predict(sample).as_dict())
