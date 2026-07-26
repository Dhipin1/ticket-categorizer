import argparse
import os
from datetime import datetime

import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils import clean_text

def build_pipeline():
    return Pipeline(steps=[
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000
        )),
        ("clf", LogisticRegression(max_iter=3000))
    ])

def save_confusion_matrix(y_true, y_pred, labels, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tickets.csv")
    ap.add_argument("--text-cols", nargs="+", default=["subject", "body"])
    ap.add_argument("--label-col", default="category")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--model-out", default="models/ticket_model.joblib")
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = pd.read_csv(args.data)

    # combine text columns
    for c in args.text_cols:
        if c not in df.columns:
            raise ValueError(f"Missing text column: {c} in {args.data}")
    if args.label_col not in df.columns:
        raise ValueError(f"Missing label column: {args.label_col} in {args.data}")

    text = df[args.text_cols[0]].fillna("").astype(str)
    for c in args.text_cols[1:]:
        text = text + " " + df[c].fillna("").astype(str)

    df2 = pd.DataFrame({"text": text, "label": df[args.label_col].astype(str)})
    df2 = df2[(df2["text"].str.len() > 0) & (df2["label"].str.len() > 0)].reset_index(drop=True)

    X = df2["text"].values
    y = df2["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    labels = sorted(df2["label"].unique().tolist())

    report_txt = classification_report(y_test, y_pred, digits=4)

    metrics_path = "reports/metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"Trained at: {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"Data: {args.data}\n")
        f.write(f"Text cols: {args.text_cols}\n")
        f.write(f"Label col: {args.label_col}\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report_txt)

    cm_path = "reports/confusion_matrix.png"
    save_confusion_matrix(y_test, y_pred, labels, cm_path)

    bundle = {
        "pipeline": model,
        "threshold": args.threshold,
        "labels": labels,
        "trained_at": datetime.now().isoformat(timespec="seconds")
    }
    joblib.dump(bundle, args.model_out)

    # Required: predict category for at least 5 new tickets you write yourself
    samples = [
        "Subject: Invoice not received\nBody: Please resend invoice for March and confirm billing address.",
        "Subject: API error\nBody: Our login endpoint returns 500 error, service is down urgent.",
        "Subject: Salary not credited\nBody: Salary for this month not credited, please check payroll.",
        "Subject: Reset password\nBody: Password reset link expired, cannot access my account.",
        "Subject: Office address\nBody: Please share your office address and working hours."
    ]
    probs = model.predict_proba(samples)
    preds = model.predict(samples)
    confs = probs.max(axis=1)

    print("\n=== TRAINING DONE ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Saved model: {args.model_out}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved confusion matrix: {cm_path}")

    print("\n=== 5 NEW SAMPLE PREDICTIONS ===")
    for t, p, c in zip(samples, preds, confs):
        print(f"- Pred: {p} | Confidence: {c:.2f} | Text: {t[:80]}...")

if __name__ == "__main__":
    main()