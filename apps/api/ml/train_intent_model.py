"""Train and evaluate the local TF-IDF + Logistic Regression intent classifier.

Strict evaluation discipline:
1. Hyperparameters and confidence threshold are chosen ONLY via 5-fold stratified
   cross-validation on intent_train.csv.
2. intent_test.csv is never touched until final evaluation, and the threshold is
   applied once without post-hoc tuning.
3. Existing complaint models (category_model.joblib, priority_model.joblib) are
   never touched.

Note: Both datasets are synthetic/curated seed examples and are not a substitute
for real student logs.
"""

from __future__ import annotations

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_union

HERE = Path(__file__).resolve().parent
TRAIN_PATH = HERE / "intent_train.csv"
TEST_PATH = HERE / "intent_test.csv"
MODELS_DIR = HERE / "models"
OUTPUT_PATH = MODELS_DIR / "intent_model.joblib"
SEED = 42


def load_csv(path: Path) -> tuple[list[str], list[str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["intent"] for r in rows]


def check_leakage(train_x: list[str], test_x: list[str]) -> None:
    exact = {t.strip().lower() for t in train_x} & {t.strip().lower() for t in test_x}
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vec.fit(train_x + test_x)
    sim = cosine_similarity(vec.transform(test_x), vec.transform(train_x)).max(axis=1)
    high_sim = int((sim > 0.75).sum())
    print(f"Leakage check -> exact overlaps: {len(exact)}, char-sim > 0.75: {high_sim}/{len(test_x)}")


def build_pipeline(c_value: float) -> Pipeline:
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
    return Pipeline(
        [
            ("features", make_union(words, chars)),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def main() -> None:
    train_x, train_y = load_csv(TRAIN_PATH)
    test_x, test_y = load_csv(TEST_PATH)
    labels = sorted(set(train_y))

    print(f"Loaded {len(train_x)} train rows, {len(test_x)} held-out test rows, {len(labels)} classes.")
    check_leakage(train_x, test_x)

    # 1. Select C via 5-fold stratified CV on training data ONLY
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(train_x, train_y))

    best_c = 1.0
    best_cv_f1 = -1.0
    best_oof_probs = None
    y_arr = np.array(train_y)

    print("\n--- 5-Fold Cross-Validation on Training Set (Selecting C) ---")
    for c_val in (0.5, 1.0, 2.0, 5.0, 10.0):
        oof_probs = np.zeros((len(train_x), len(labels)), dtype=float)
        for tr_idx, va_idx in folds:
            pipe = build_pipeline(c_val)
            pipe.fit([train_x[i] for i in tr_idx], [train_y[i] for i in tr_idx])
            oof_probs[va_idx] = pipe.predict_proba([train_x[i] for i in va_idx])
        oof_preds = [labels[int(i)] for i in oof_probs.argmax(axis=1)]
        macro_f1 = f1_score(train_y, oof_preds, average="macro", zero_division=0)
        acc = accuracy_score(train_y, oof_preds)
        print(f"  C={c_val:<4} -> CV accuracy={acc:.3f}, macro_F1={macro_f1:.3f}")
        if macro_f1 > best_cv_f1:
            best_cv_f1 = macro_f1
            best_c = c_val
            best_oof_probs = oof_probs

    assert best_oof_probs is not None
    print(f"Selected C={best_c} (CV macro_F1={best_cv_f1:.3f})")

    # 2. Choose confidence threshold from CV out-of-fold probabilities ONLY
    max_probs = best_oof_probs.max(axis=1)
    oof_top = np.array([labels[int(i)] for i in best_oof_probs.argmax(axis=1)])
    correct_mask = oof_top == y_arr

    print("\n--- Confidence Threshold Selection on Training CV (Out-of-Fold Only) ---")
    chosen_threshold = 0.25
    best_score = -1.0
    for th in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        accepted = max_probs >= th
        coverage = float(accepted.mean())
        acc_accepted = float(correct_mask[accepted].mean()) if accepted.any() else 0.0
        # Balance high precision when confident with high coverage
        utility = acc_accepted * coverage
        print(
            f"  threshold={th:.2f} -> accepted_coverage={coverage:.3f}, "
            f"accuracy_when_accepted={acc_accepted:.3f}, utility={utility:.3f}"
        )
        if acc_accepted >= 0.85 and utility > best_score:
            best_score = utility
            chosen_threshold = th

    print(f"Locked confidence threshold={chosen_threshold:.2f} (before touching held-out test set)")

    # 3. Fit final model on full training set and evaluate ONCE on held-out test set
    final_model = build_pipeline(best_c)
    final_model.fit(train_x, train_y)

    test_probs = final_model.predict_proba(test_x)
    test_max = test_probs.max(axis=1)
    raw_preds = [labels[int(i)] for i in test_probs.argmax(axis=1)]
    thresholded_preds = [
        pred if prob >= chosen_threshold else "LOW_CONFIDENCE"
        for pred, prob in zip(raw_preds, test_max)
    ]

    print("\n" + "=" * 72)
    print("HELD-OUT TEST SET EVALUATION (Evaluated Once, Zero Post-Hoc Tuning)")
    print("=" * 72)
    raw_acc = accuracy_score(test_y, raw_preds)
    raw_macro_f1 = f1_score(test_y, raw_preds, average="macro", zero_division=0)
    confident_idx = [i for i, p in enumerate(thresholded_preds) if p != "LOW_CONFIDENCE"]
    conf_cov = len(confident_idx) / len(test_y)
    conf_acc = (
        accuracy_score([test_y[i] for i in confident_idx], [raw_preds[i] for i in confident_idx])
        if confident_idx
        else 0.0
    )
    print(f"Raw top-1 accuracy:            {raw_acc:.3f} (macro F1: {raw_macro_f1:.3f})")
    print(
        f"With threshold ({chosen_threshold:.2f}):       "
        f"coverage={conf_cov:.3f} ({len(confident_idx)}/{len(test_y)}), "
        f"accuracy_on_accepted={conf_acc:.3f}"
    )

    print("\n--- Per-Class Precision, Recall, F1 (Held-Out Test Set) ---")
    print(classification_report(test_y, raw_preds, labels=labels, zero_division=0))

    print("--- Confusion Matrix Summary (Off-Diagonal Errors on Held-Out Test Set) ---")
    cm = confusion_matrix(test_y, raw_preds, labels=labels)
    errors = []
    for r_i, true_lbl in enumerate(labels):
        for c_i, pred_lbl in enumerate(labels):
            if r_i != c_i and cm[r_i, c_i] > 0:
                errors.append((int(cm[r_i, c_i]), true_lbl, pred_lbl))
    errors.sort(reverse=True)
    if not errors:
        print("  Zero off-diagonal errors!")
    else:
        for count, true_lbl, pred_lbl in errors:
            print(f"  true={true_lbl:<22} -> pred={pred_lbl:<22} (count={count})")

    print("\n--- Required Unseen Return-Time Test Queries ---")
    for q in [
        "when should I return?",
        "when must I be back at night?",
        "What time must I be back at night?",
        "can I come after 9 PM?",
    ]:
        probs = final_model.predict_proba([q])[0]
        idx = int(probs.argmax())
        print(f"  {q!r:38} -> intent={labels[idx]} (conf={probs[idx]:.3f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final_model,
            "threshold": chosen_threshold,
            "labels": labels,
            "version": "v1",
            "algorithm": f"tfidf(word+char)+logreg(C={best_c})",
        },
        OUTPUT_PATH,
    )
    print(f"\nSaved intent classifier artifact -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
