"""Retrain ONLY the category model (15 categories). The priority model is not touched.

Run from apps/api:  .venv/bin/python ml/train_category_model.py
"""

import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_union

HERE = Path(__file__).resolve().parent


def build_model() -> Pipeline:
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    clf = LogisticRegression(C=5.0, class_weight="balanced", max_iter=5000)
    return Pipeline([("features", make_union(words, chars)), ("clf", clf)])


def main() -> None:
    with (HERE / "complaints_dataset.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    model = build_model().fit([r["text"] for r in rows], [r["category"] for r in rows])
    if len(model.classes_) != 15:
        raise SystemExit(f"Expected 15 categories, found {len(model.classes_)}. Nothing saved.")
    joblib.dump(model, HERE / "models" / "category_model.joblib")
    print(f"Saved category model: {len(rows)} rows, {len(model.classes_)} categories")


if __name__ == "__main__":
    main()
