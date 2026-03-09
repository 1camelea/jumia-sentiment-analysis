"""
train_model.py
--------------
Full NLP pipeline for Jumia Morocco Sentiment Analysis:
  1. Load & explore data
  2. Text preprocessing (French + Darija)
  3. TF-IDF vectorization
  4. Logistic Regression classifier
  5. Evaluation + confusion matrix
  6. Save model for later use

Run:
    python src/train_model.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving figures
import seaborn as sns
import re
import string
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline

# ── CONFIG ─────────────────────────────────────────────────────────────────────

DATA_PATH    = "data/raw_reviews.csv"
MODEL_PATH   = "outputs/sentiment_model.joblib"
FIGURES_DIR  = "outputs/figures"
RANDOM_STATE = 42

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ── 1. TEXT PREPROCESSING ─────────────────────────────────────────────────────

# Stopwords: French + common Darija filler words
STOPWORDS = set([
    # French
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "est", "en",
    "au", "aux", "ce", "se", "sa", "son", "ses", "que", "qui", "quoi",
    "je", "tu", "il", "elle", "nous", "vous", "ils", "elles",
    "mon", "ma", "mes", "ton", "ta", "tes", "dans", "sur", "par", "pour",
    "avec", "sans", "plus", "très", "bien", "mais", "ou", "si", "ne", "pas",
    "on", "y", "me", "lui", "leur", "tout", "aussi", "comme", "car",
    # Darija (Latin script)
    "w", "f", "l", "b", "m", "li", "had", "dyal", "ta", "wa", "walakin",
    "bghit", "kan", "kien", "rah", "hta", "mn", "3la", "dial", "hada",
    "kolchi", "shi", "ana", "nta", "howa", "hiya", "7na", "ntoma",
    "machi", "wach", "bla", "3and", "kano", "kanu", "fiha", "fih",
])


def clean_text(text: str) -> str:
    """
    Normalize and clean a review text.
    Handles French, Darija in Latin script, and Arabizi (3, 7, 9...).
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove emojis (keep Arabizi digits like 3, 7, 9 which carry meaning)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    return " ".join(tokens)


# ── 2. LOAD DATA ──────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    print("📂 Loading dataset...")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    print(f"   Shape: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"\n   Sentiment distribution:\n{df['sentiment'].value_counts().to_string()}\n")

    # Keep only needed columns
    df = df[["text", "sentiment"]].dropna()
    df["text"] = df["text"].astype(str)
    return df


# ── 3. EXPLORATORY DATA ANALYSIS (EDA) ───────────────────────────────────────

def plot_eda(df: pd.DataFrame):
    print("📊 Generating EDA plots...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Jumia Morocco — Sentiment Dataset Overview", fontsize=14, fontweight="bold")

    # --- Plot 1: class distribution ---
    colors = {"positive": "#2ecc71", "neutral": "#f39c12", "negative": "#e74c3c"}
    counts = df["sentiment"].value_counts()
    axes[0].bar(counts.index, counts.values,
                color=[colors.get(s, "#95a5a6") for s in counts.index],
                edgecolor="white", linewidth=1.5)
    axes[0].set_title("Sentiment Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Reviews")
    for i, (label, val) in enumerate(zip(counts.index, counts.values)):
        axes[0].text(i, val + 3, str(val), ha="center", fontweight="bold")

    # --- Plot 2: review length distribution ---
    df["text_length"] = df["text"].str.split().str.len()
    for sentiment, color in colors.items():
        subset = df[df["sentiment"] == sentiment]["text_length"]
        axes[1].hist(subset, bins=20, alpha=0.6, label=sentiment, color=color)
    axes[1].set_title("Review Length Distribution", fontweight="bold")
    axes[1].set_xlabel("Number of Words")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/eda_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved → {FIGURES_DIR}/eda_overview.png")


# ── 4. TRAIN / EVALUATE ───────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame):
    print("🧹 Preprocessing text...")
    df["text_clean"] = df["text"].apply(clean_text)

    # Remove empty rows after cleaning
    df = df[df["text_clean"].str.strip() != ""]

    X = df["text_clean"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Pipeline: TF-IDF → Logistic Regression ───────────────────────────────
    print("\n🏋️  Training TF-IDF + Logistic Regression pipeline...")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),     # unigrams + bigrams
            max_features=10_000,
            sublinear_tf=True,      # apply log normalization
            min_df=2,               # ignore very rare terms
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight="balanced",  # handle class imbalance
        )),
    ])

    pipeline.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"  ✅ Accuracy : {acc:.2%}")
    print(f"{'='*55}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["negative", "neutral", "positive"]))

    # ── Confusion Matrix plot ─────────────────────────────────────────────────
    print("📊 Saving confusion matrix...")
    labels = ["negative", "neutral", "positive"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False,
              cmap=plt.cm.Blues)  # type: ignore
    ax.set_title(
        f"Confusion Matrix — Jumia Sentiment\nAccuracy: {acc:.2%}",
        fontweight="bold", pad=12
    )
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved → {FIGURES_DIR}/confusion_matrix.png")

    return pipeline, acc


# ── 5. TOP TF-IDF FEATURES ────────────────────────────────────────────────────

def plot_top_features(pipeline: Pipeline, top_n: int = 15):
    """Plot the most important words per class (TF-IDF weights × LR coefficients)."""
    print("📊 Plotting top TF-IDF features per class...")

    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = vectorizer.get_feature_names_out()
    classes = clf.classes_

    colors = {"positive": "#2ecc71", "neutral": "#f39c12", "negative": "#e74c3c"}
    fig, axes = plt.subplots(1, len(classes), figsize=(16, 5))
    fig.suptitle("Top Indicative Words per Sentiment Class", fontweight="bold", fontsize=13)

    for ax, class_label, coefs in zip(axes, classes, clf.coef_):
        top_idx = np.argsort(coefs)[-top_n:]
        top_words = feature_names[top_idx]
        top_coefs = coefs[top_idx]

        ax.barh(top_words, top_coefs,
                color=colors.get(class_label, "#95a5a6"),
                edgecolor="white")
        ax.set_title(f"Class: {class_label}", fontweight="bold")
        ax.set_xlabel("TF-IDF × LR weight")

    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/top_features.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved → {FIGURES_DIR}/top_features.png")


# ── 6. DEMO PREDICTIONS ───────────────────────────────────────────────────────

def demo_predict(pipeline: Pipeline):
    """Quick demo with sample sentences."""
    samples = [
        "Très bon produit, livraison rapide. Je recommande !",
        "Khayb bzzaf had chi, machi ki limage. Déçu.",
        "Produit correct, rien d'exceptionnel mais ça fait le travail.",
        "Weslni sria3, khdma mezyana. Machi mochkil.",
        "Arnaque ! Produit cassé dès réception. Remboursement refusé.",
        "Mezyan b sah, kont mkhayyef walakin tamam kolchi.",
    ]

    print("\n🔮 Demo predictions:")
    print(f"{'Text':<52} {'Predicted':>10}")
    print("─" * 65)
    for s in samples:
        cleaned = clean_text(s)
        pred = pipeline.predict([cleaned])[0]
        proba = pipeline.predict_proba([cleaned])[0]
        conf = max(proba)
        icon = {"positive": "✅", "neutral": "🟡", "negative": "❌"}.get(pred, "")
        print(f"{s[:50]:<52} {icon} {pred:<10} ({conf:.0%})")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  Jumia Morocco — Sentiment Analysis Pipeline")
    print("=" * 55)

    df = load_data()
    plot_eda(df)
    pipeline, accuracy = train_and_evaluate(df)
    plot_top_features(pipeline)
    demo_predict(pipeline)

    # Save model
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n💾 Model saved → {MODEL_PATH}")
    print(f"\n🎉 Final accuracy: {accuracy:.2%}")
    print("=" * 55)


if __name__ == "__main__":
    main()
