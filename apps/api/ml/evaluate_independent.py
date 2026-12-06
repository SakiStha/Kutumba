"""Score the saved models once on an independent test set. Never trains anything.

Run from apps/api:  .venv/bin/python ml/evaluate_independent.py
"""

import csv
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).resolve().parent
API = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
sys.path.insert(0, str(API / "app" / "ai" / "services"))
import local_predictor as lp  # noqa: E402


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


rows = read(HERE / "independent_test.csv")
train = read(API / "ml" / "complaints_dataset.csv")
texts = [r["text"] for r in rows]

# Overlap check against the training data.
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
vec.fit(texts + [r["text"] for r in train])
near = cosine_similarity(vec.transform(texts), vec.transform([r["text"] for r in train])).max(axis=1)
print(f"Test rows: {len(rows)}   Close to a training row (>0.6): {(near > 0.6).sum()}")

predictions = [lp.predict(t) for t in texts]
# category / model_priority are the models alone; priority includes the safety rules.
for title, key, attr in [
    ("CATEGORY", "category", "category"),
    ("PRIORITY, model alone", "priority", "model_priority"),
    ("PRIORITY, with safety rules", "priority", "priority"),
]:
    truth = [r[key] for r in rows]
    guess = [getattr(p, attr) for p in predictions]
    labels = sorted(set(truth))
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    print(f"Accuracy {accuracy_score(truth, guess):.2f}   Macro F1 {f1_score(truth, guess, average='macro'):.2f}")
    print(classification_report(truth, guess, zero_division=0))
    for i, label in enumerate(labels):
        print(f"  {i:>2} = {label}")
    print("Confusion matrix (row = true, column = predicted)")
    for i, row in enumerate(confusion_matrix(truth, guess, labels=labels)):
        print(f"{i:>4}" + "".join(f"{v:>4}" for v in row))

print(f"\n{'=' * 60}\nCONFIDENCE AND REVIEW FLAGS\n{'=' * 60}")
for name, low in [("Low confidence", True), ("Confident", False)]:
    idx = [i for i, p in enumerate(predictions) if p.low_confidence is low]
    if idx:
        cat = sum(predictions[i].category == rows[i]["category"] for i in idx) / len(idx)
        pri = sum(predictions[i].priority == rows[i]["priority"] for i in idx) / len(idx)
        print(f"{name:15} {len(idx):>3} rows   category right {cat:.2f}   priority right {pri:.2f}")
for level in ["URGENT", "HIGH", "MEDIUM", "LOW"]:
    idx = [i for i, r in enumerate(rows) if r["priority"] == level]
    safety = sum(predictions[i].needs_urgent_review for i in idx)
    human = sum(predictions[i].needs_human_review for i in idx)
    print(f"{level:7} {len(idx):>3} rows   safety flag {safety:>3}   human review {human:>3}")

print("\nTrue URGENT rows not predicted URGENT:")
for r, p in zip(rows, predictions):
    if r["priority"] == "URGENT" and p.priority != "URGENT":
        print(f"  [{p.priority}, safety flag={p.needs_urgent_review}, review={p.needs_human_review}] {r['text']}")
