# 📧 Spam Email Detector — Beginner ML Project

A beginner-friendly spam detection app built with **Python**, **scikit-learn**, and **Streamlit**.

---

## 🗂️ Project Structure

```
spam_detector/
├── app.py            ← Main Streamlit app (training + UI)
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the app
```bash
streamlit run app.py
```

The browser will open automatically at `http://localhost:8501`.

---

## 📊 What the App Does

| Step | What happens |
|------|--------------|
| **Load data** | Downloads the SMS Spam Collection dataset automatically |
| **Preprocess** | Lowercasing → remove punctuation → remove stop-words |
| **Vectorize** | Converts text to numbers with TF-IDF (top 5,000 features) |
| **Train** | Fits a Multinomial Naive Bayes classifier |
| **Evaluate** | Shows accuracy, confusion matrix & classification report |
| **Predict** | User pastes any message → get Spam / Not Spam + probability |
| **Persist** | Model saved to `spam_model.pkl` so it loads instantly next time |

---

## 🧠 Concepts You'll Learn

- **TF-IDF** — how text is turned into numbers
- **Naive Bayes** — fast probabilistic text classifier
- **Train/test split** — why we hold out data for honest evaluation
- **Precision / Recall / F1** — why accuracy alone isn't enough
- **Pickle** — saving and reloading ML models

---

## 📦 Libraries Used

- `streamlit` — interactive web UI
- `scikit-learn` — ML pipeline (TF-IDF + Naive Bayes + metrics)
- `nltk` — English stop-word list
- `pandas` / `numpy` — data handling

---

## 🔧 Optional Improvements (try these yourself!)

- [ ] Swap Naive Bayes for Logistic Regression (`LogisticRegression`)
- [ ] Add bigram features: `TfidfVectorizer(ngram_range=(1,2))`
- [ ] Plot a ROC curve with `sklearn.metrics.RocCurveDisplay`
- [ ] Upload a CSV file of messages to bulk-classify
