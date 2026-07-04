"""
ComplaintIQ — Complaint Classification Engine
Trains a TF-IDF + Linear SVM model to automatically classify incoming
complaint text into the correct category (Data Mining & ML component).
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.pipeline import Pipeline

DATA_PATH = "/home/claude/complaintiq/data/bank_complaints.csv"
MODEL_PATH = "/home/claude/complaintiq/outputs/complaint_classifier.joblib"
CM_PLOT_PATH = "/home/claude/complaintiq/outputs/confusion_matrix.png"


def train_and_evaluate():
    df = pd.read_csv(DATA_PATH)
    X = df["complaint_text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000, stop_words="english")),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3)),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"Weighted F1: {f1:.4f}\n")
    print(report)

    # Confusion matrix plot
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title("ComplaintIQ Classifier — Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(CM_PLOT_PATH, dpi=150)
    plt.close()

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved -> {MODEL_PATH}")
    print(f"Confusion matrix saved -> {CM_PLOT_PATH}")

    return {"accuracy": acc, "f1_weighted": f1, "model_path": MODEL_PATH}


def classify_new_complaint(text: str):
    """Load the trained model and classify a single new complaint (used by report/dashboard pipeline)."""
    pipeline = joblib.load(MODEL_PATH)
    pred = pipeline.predict([text])[0]
    proba = pipeline.predict_proba([text])[0]
    confidence = float(np.max(proba))
    return pred, confidence


if __name__ == "__main__":
    train_and_evaluate()

    # quick smoke test on an unseen, hand-written complaint
    sample = "My UPI payment of Rs 5000 got debited but the merchant never received the money."
    label, conf = classify_new_complaint(sample)
    print(f"\nSample new complaint -> Predicted: {label} (confidence {conf:.2f})")
