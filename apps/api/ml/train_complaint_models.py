"""Train, compare and save the complaint category and priority models.

Models are chosen by cross-validation on training rows only. The original 52
test rows per task are kept out of that choice and used to compare old and new.
All new data is synthetic: these scores do not measure real-world accuracy.
"""

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline, make_union
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
DATA = HERE / "complaints_dataset.csv"
OLD_DATA = HERE / "backups" / "before_v3" / "complaints_dataset.csv"
MODELS = HERE / "models"
SEED = 42
NEAR_DUPLICATE = 0.6  # character similarity treated as "the same complaint reworded"
WATCH = {"category": ["HARASSMENT", "SECURITY"], "priority": ["URGENT"]}


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def similarity(a: list[str], b: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vec.fit(a + b)
    return cosine_similarity(vec.transform(a), vec.transform(b))


def group_ids(texts: list[str]) -> list[int]:
    """Give reworded versions one group id so they stay in the same fold."""
    parent = list(range(len(texts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(similarity(texts, texts), 1) > NEAR_DUPLICATE)):
        parent[root(int(i))] = root(int(j))
    return [root(i) for i in range(len(texts))]


def candidates():
    def words():
        return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)

    def chars():
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    # No stop-word list is used, so "no", "not" and "never" are kept.
    for feature_name, features in [("word", words), ("word+char", lambda: make_union(words(), chars()))]:
        classifiers = []
        for c in (1.0, 5.0, 20.0):
            classifiers.append(
                (f"LogReg C={c}", LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
            )
        for c in (0.1, 0.5, 1.0):
            svm = LinearSVC(C=c, class_weight="balanced")
            classifiers.append((f"LinearSVM C={c}", CalibratedClassifierCV(svm, cv=3)))
        for a in (0.1, 0.5, 1.0):
            classifiers.append((f"MultinomialNB a={a}", MultinomialNB(alpha=a)))
            classifiers.append((f"ComplementNB a={a}", ComplementNB(alpha=a)))
        for name, clf in classifiers:
            yield f"{name} [{feature_name}]", Pipeline([("features", features()), ("clf", clf)])


def scores(task: str, truth, predicted) -> dict:
    p, r, f, _ = precision_recall_fscore_support(truth, predicted, average="macro", zero_division=0)
    out = {"accuracy": accuracy_score(truth, predicted), "macro precision": p,
           "macro recall": r, "macro F1": f,
           "weighted F1": precision_recall_fscore_support(
               truth, predicted, average="weighted", zero_division=0)[2]}
    for label in WATCH[task]:
        out[f"{label} recall"] = recall_score(
            truth, predicted, labels=[label], average="macro", zero_division=0)
    return out


def show_matrix(truth, predicted, labels) -> None:
    print("\nConfusion matrix (row = true, column = predicted)")
    for i, label in enumerate(labels):
        print(f"  {i:>2} = {label}")
    print("    " + "".join(f"{i:>4}" for i in range(len(labels))))
    for i, row in enumerate(confusion_matrix(truth, predicted, labels=labels)):
        print(f"{i:>4}" + "".join(f"{v:>4}" for v in row))


def train(task: str, rows: list[dict], old_rows: list[dict]) -> None:
    print(f"\n{'=' * 64}\n{task.upper()}\n{'=' * 64}")
    old_x = [r["text"] for r in old_rows]
    old_y = [r[task] for r in old_rows]
    # Recreates the exact 80/20 split of the first training script.
    old_train_x, test_x, old_train_y, _ = train_test_split(
        old_x, old_y, test_size=0.2, random_state=SEED, stratify=old_y)
    current = {r["text"]: r[task] for r in rows}
    test_y = [current[t] for t in test_x]  # uses the corrected labels

    pool = [r for r in rows if r["text"] not in set(test_x)]
    near = similarity([r["text"] for r in pool], test_x).max(axis=1) > NEAR_DUPLICATE
    kept = [r for r, leak in zip(pool, near) if not leak]
    x = [r["text"] for r in kept]
    y = [r[task] for r in kept]
    groups = group_ids(x)
    print(f"Training rows: {len(x)}   Test rows: {len(test_x)}")
    print(f"Removed from training as too close to a test row: {int(near.sum())}")
    print(f"Reworded rows grouped together: {len(x) - len(set(groups))}")

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x, y, groups))
    results = []
    for name, model in candidates():
        predicted = np.empty(len(y), dtype=object)
        for tr, va in folds:
            model.fit([x[i] for i in tr], [y[i] for i in tr])
            predicted[va] = model.predict([x[i] for i in va])
        results.append((name, model, scores(task, y, list(predicted))))

    # Rank by macro F1 and the safety-related recalls, equally weighted.
    def rank(item):
        s = item[2]
        return (s["macro F1"] + np.mean([s[f"{c} recall"] for c in WATCH[task]])) / 2

    results.sort(key=rank, reverse=True)
    print("\nCross-validation on training rows (best of each algorithm)")
    shown = set()
    for name, _, s in results:
        family = name.split()[0]
        if family not in shown:
            shown.add(family)
            print(f"  {name}")
            print("     " + "  ".join(f"{k}={v:.2f}" for k, v in s.items()))

    best_name, best, _ = results[0]
    print(f"\nChosen: {best_name}")

    old_model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(C=5.0, class_weight="balanced", max_iter=2000)),
    ]).fit(old_train_x, old_train_y)
    best.fit(x, y)
    old_pred = old_model.predict(test_x)
    new_pred = best.predict(test_x)

    print(f"\nSame {len(test_x)} test rows      OLD    NEW")
    old_s, new_s = scores(task, test_y, old_pred), scores(task, test_y, new_pred)
    for key in old_s:
        print(f"  {key:20} {old_s[key]:.2f}   {new_s[key]:.2f}")
    print("\nNEW model, per class")
    print(classification_report(test_y, new_pred, zero_division=0))
    show_matrix(test_y, new_pred, sorted(set(y)))

    # The saved model learns from every row, so it has no untouched test set left.
    best.fit([r["text"] for r in rows], [r[task] for r in rows])
    path = MODELS / f"{task}_model.joblib"
    joblib.dump(best, path)
    print(f"\nSaved: {path}")


def main() -> None:
    rows, old_rows = read(DATA), read(OLD_DATA)
    # The three corrected rows keep their text, so every old row must still exist.
    missing = {r["text"] for r in old_rows} - {r["text"] for r in rows}
    if missing:
        raise SystemExit(f"Old rows missing from dataset: {sorted(missing)[:3]}")
    MODELS.mkdir(exist_ok=True)
    for task in ("category", "priority"):
        train(task, rows, old_rows)


if __name__ == "__main__":
    main()
