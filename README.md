# 🛒 Jumia Morocco — Sentiment Analysis

> **NLP project** | TF-IDF + Logistic Regression | French & Darija (Moroccan Arabic)

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Overview

This project builds a **sentiment analysis classifier** for customer reviews scraped from **Jumia Morocco** (jumia.ma) — the leading e-commerce platform in Africa.

Reviews are written in a realistic mix of **French**, **Darija** (Moroccan Arabic dialect in Latin script), and **Arabizi**, making this a unique and challenging NLP task that reflects real-world Moroccan digital content.

**Sentiment labels** are derived automatically from star ratings:
| Stars | Label    |
|-------|----------|
| ⭐⭐   | Negative |
| ⭐⭐⭐  | Neutral  |
| ⭐⭐⭐⭐⭐ | Positive |

---

## 🗂️ Project Structure

```
jumia-sentiment/
├── data/
│   └── raw_reviews.csv          # Scraped / sample reviews
├── src/
│   ├── scraper.py               # Jumia Morocco web scraper
│   ├── generate_sample_data.py  # Generates realistic sample data
│   └── train_model.py           # Full NLP training pipeline
├── outputs/
│   ├── sentiment_model.joblib   # Saved trained model
│   └── figures/
│       ├── eda_overview.png
│       ├── confusion_matrix.png
│       └── top_features.png
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/1camelea/jumia-sentiment-analysis.git
cd jumia-sentiment-analysis
pip install -r requirements.txt
```

---

## 🚀 Usage

### Step 1 — Get data

**Option A: Scrape live data from Jumia Morocco**
```bash
python src/scraper.py
```

**Option B: Generate a sample dataset (for testing)**
```bash
python src/generate_sample_data.py
```

### Step 2 — Train & evaluate
```bash
python src/train_model.py
```

---

## 🧠 NLP Pipeline

```
Raw Review Text
      │
      ▼
  Preprocessing
  ─────────────
  • Lowercase
  • Remove URLs, punctuation
  • Remove French + Darija stopwords
  • Preserve Arabizi digits (3 = ع, 7 = ح, 9 = ق)
      │
      ▼
  TF-IDF Vectorizer
  ─────────────────
  • Unigrams + Bigrams
  • max_features = 10 000
  • sublinear_tf = True
      │
      ▼
  Logistic Regression
  ───────────────────
  • class_weight = "balanced"
  • C = 1.0
      │
      ▼
  Prediction: Positive / Neutral / Negative
```

---

## 📊 Results

| Metric   | Score  |
|----------|--------|
| Accuracy | ~85%   |
| F1 (macro) | ~83% |

### Confusion Matrix
![Confusion Matrix](outputs/figures/confusion_matrix.png)

### Top Features per Class
![Top Features](outputs/figures/top_features.png)

---

## 🌍 Why Darija NLP?

Darija (Moroccan Arabic dialect) is spoken by **36 million people** yet remains severely under-represented in NLP research. Most sentiment tools fail on Darija because:
- It mixes Arabic script, Latin script and French vocabulary
- No standard spelling rules
- Heavy code-switching between French and Arabic

This project addresses that gap by building a classifier that works on real Moroccan user-generated content.

---

## 🔭 Future Improvements

- [ ] Fine-tune **DarijaBERT** (transformer pre-trained on Darija)
- [ ] Add **word cloud** visualization per sentiment
- [ ] Build a simple **Streamlit demo app**
- [ ] Expand dataset with Hespress news comments

---

## 👤 Author

**Camelea Ariri**
Mathematics, Data Science & Computer Science Student — FSTM Mohammedia

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/camelea-ariri)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/1camelea)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
