"""
📧 Spam Email Detector — Streamlit App
======================================
Beginner-friendly ML project using:
  - SMS Spam Collection dataset (auto-downloaded via sklearn / raw URL)
  - TF-IDF vectorization
  - Multinomial Naive Bayes classifier
  - Streamlit for the interactive UI
  - Pickle for model persistence
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import re
import string
import urllib.request

# ── NLP / ML libraries ──────────────────────────────────────────────────────
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# ── Download NLTK stopwords quietly (only needed once) ──────────────────────
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

# ── Paths for saved model artefacts ─────────────────────────────────────────
MODEL_PATH      = "spam_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
METRICS_PATH    = "model_metrics.pkl"

# ════════════════════════════════════════════════════════════════════════════
# 1.  TEXT PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════

def preprocess(text: str) -> str:
    """
    Clean a raw message so the model can work with it.

    Steps:
      1. Lowercase everything
      2. Remove punctuation
      3. Remove stop-words (common words like 'the', 'is', 'in')
    """
    # Step 1 — lowercase
    text = text.lower()

    # Step 2 — remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 3 — remove stopwords
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOP_WORDS]

    return " ".join(tokens)


# ════════════════════════════════════════════════════════════════════════════
# 2.  DATASET LOADING
# ════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """
    Load the SMS Spam Collection dataset.
    Tries a local file first; falls back to downloading from UCI.
    Returns a DataFrame with columns: label (0/1), message.
    """
    local_path = "SMSSpamCollection"
    url = (
        "https://raw.githubusercontent.com/mohitgupta-omg/"
        "Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
    )

    # ── Option A: local TSV (standard UCI format) ────────────────────────
    if os.path.exists(local_path):
        df = pd.read_csv(local_path, sep="\t", header=None,
                         names=["label", "message"])
        df["label"] = df["label"].map({"ham": 0, "spam": 1})
        return df

    # ── Option B: download CSV from GitHub mirror ────────────────────────
    try:
        df = pd.read_csv(url, encoding="latin-1")[["v1", "v2"]]
        df.columns = ["label", "message"]
        df["label"] = df["label"].map({"ham": 0, "spam": 1})
        return df
    except Exception:
        pass

    # ── Option C: tiny hard-coded fallback (so the app always works) ─────
    st.warning(
        "⚠️  Could not download the dataset. Using a small built-in sample."
    )
    data = {
        "label": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
                  0, 0, 1, 1, 0, 1, 0, 1, 0, 1],
        "message": [
            "Hey, are you free this weekend?",
            "Reminder: dentist appointment tomorrow at 10am.",
            "Can you send me the report by Friday?",
            "Dinner at 7? Let me know!",
            "Thanks for helping me yesterday.",
            "WINNER!! You have been selected for a £1000 prize. Call now!",
            "FREE entry in our contest! Text WIN to 80086.",
            "Urgent! Your account will be suspended. Click here to verify.",
            "Congratulations! You've won a free iPhone. Claim now.",
            "You have been chosen for our exclusive offer. Reply YES.",
            "Let's catch up over coffee soon.",
            "Did you watch the game last night?",
            "Limited offer: Get 50% off on all products! Buy now.",
            "You are a WINNER of $500 gift card. Call 1-800-FREE.",
            "Please review the attached document.",
            "Earn extra cash working from home. No experience needed!",
            "Mom says dinner is ready.",
            "SALE! Up to 90% discount today only. Shop now!",
            "I'll be a bit late to the meeting.",
            "Your loan has been approved. Click to collect your cash now.",
        ],
    }
    return pd.DataFrame(data)


# ════════════════════════════════════════════════════════════════════════════
# 3.  MODEL TRAINING & EVALUATION
# ════════════════════════════════════════════════════════════════════════════

def train_model(df: pd.DataFrame):
    """
    Train a TF-IDF + Naive Bayes pipeline and save artefacts to disk.

    Returns: vectorizer, model, metrics_dict
    """
    # Preprocess all messages
    df["clean"] = df["message"].apply(preprocess)

    # Split into training (80 %) and test (20 %) sets
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],   # keep class ratio the same in both splits
    )

    # Convert text → numerical features using TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    # Train Multinomial Naive Bayes (great baseline for text classification)
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    # Evaluate on the held-out test set
    y_pred = model.predict(X_test_tfidf)
    y_prob = model.predict_proba(X_test_tfidf)[:, 1]   # probability of spam

    accuracy = accuracy_score(y_test, y_pred)
    cm       = confusion_matrix(y_test, y_pred)
    report   = classification_report(
        y_test, y_pred,
        target_names=["Not Spam", "Spam"],
        output_dict=True,
    )

    metrics = {
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report": report,
        "test_size": len(y_test),
        "train_size": len(y_train),
    }

    # Save everything with pickle so we don't retrain on every refresh
    with open(MODEL_PATH,      "wb") as f: pickle.dump(model,      f)
    with open(VECTORIZER_PATH, "wb") as f: pickle.dump(vectorizer, f)
    with open(METRICS_PATH,    "wb") as f: pickle.dump(metrics,    f)

    return vectorizer, model, metrics


@st.cache_resource(show_spinner=False)
def load_or_train():
    """
    Load pre-trained artefacts from disk if available; otherwise train fresh.
    Cached by Streamlit so it runs only once per session.
    """
    if (
        os.path.exists(MODEL_PATH)
        and os.path.exists(VECTORIZER_PATH)
        and os.path.exists(METRICS_PATH)
    ):
        with open(MODEL_PATH,      "rb") as f: model      = pickle.load(f)
        with open(VECTORIZER_PATH, "rb") as f: vectorizer = pickle.load(f)
        with open(METRICS_PATH,    "rb") as f: metrics    = pickle.load(f)
        return vectorizer, model, metrics

    # No saved model → train from scratch
    df = load_dataset()
    return train_model(df)


# ════════════════════════════════════════════════════════════════════════════
# 4.  PREDICTION HELPER
# ════════════════════════════════════════════════════════════════════════════

def predict(text: str, vectorizer, model):
    """
    Preprocess `text`, vectorize it, and return (label, spam_probability).
    label = "Spam" or "Not Spam"
    spam_probability = float 0–100
    """
    clean   = preprocess(text)
    vec     = vectorizer.transform([clean])
    label   = model.predict(vec)[0]          # 0 or 1
    prob    = model.predict_proba(vec)[0][1] # probability of being spam
    return ("Spam" if label == 1 else "Not Spam"), round(prob * 100, 1)


# ════════════════════════════════════════════════════════════════════════════
# 5.  STREAMLIT UI
# ════════════════════════════════════════════════════════════════════════════

def main():
    # ── Page config ─────────────────────────────────────────────────────
    st.set_page_config(
        page_title="Spam Detector",
        page_icon="📧",
        layout="centered",
    )

    # ── Custom CSS for a cleaner look ────────────────────────────────────
    st.markdown(
        """
        <style>
        /* Main background */
        .stApp { background: #f5f7fb; }

        /* Card-like sections */
        .card {
            background: white;
            border-radius: 12px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        }

        /* Result badges */
        .spam-badge {
            background: #ff4b4b;
            color: white;
            padding: 0.4rem 1.2rem;
            border-radius: 50px;
            font-size: 1.3rem;
            font-weight: 700;
        }
        .ham-badge {
            background: #21c45d;
            color: white;
            padding: 0.4rem 1.2rem;
            border-radius: 50px;
            font-size: 1.3rem;
            font-weight: 700;
        }

        /* Metric cards */
        div[data-testid="metric-container"] {
            background: white;
            border-radius: 10px;
            padding: 0.8rem 1rem;
            box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── Header ───────────────────────────────────────────────────────────
    st.title("📧 Spam Email / SMS Detector")
    st.caption(
        "A beginner ML project — Naive Bayes + TF-IDF on the SMS Spam Collection dataset"
    )
    st.divider()

    # ── Load / train model (cached) ──────────────────────────────────────
    with st.spinner("🔧 Loading model (first run may take a moment)…"):
        vectorizer, model, metrics = load_or_train()

    # ── Sidebar: model info ──────────────────────────────────────────────
    with st.sidebar:
        st.header("📊 Model Info")
        st.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
        st.metric("Training samples", metrics["train_size"])
        st.metric("Test samples",     metrics["test_size"])

        st.subheader("Classification Report")
        report = metrics["classification_report"]
        for cls in ["Not Spam", "Spam"]:
            with st.expander(cls):
                st.write(f"**Precision:** {report[cls]['precision']:.2f}")
                st.write(f"**Recall:**    {report[cls]['recall']:.2f}")
                st.write(f"**F1-score:**  {report[cls]['f1-score']:.2f}")

        st.subheader("Confusion Matrix")
        cm = metrics["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Ham", "Actual: Spam"],
            columns=["Pred: Ham", "Pred: Spam"],
        )
        st.dataframe(cm_df, use_container_width=True)

        st.divider()
        if st.button("🔄 Re-train model"):
            # Delete saved files so next load retrains
            for p in [MODEL_PATH, VECTORIZER_PATH, METRICS_PATH]:
                if os.path.exists(p):
                    os.remove(p)
            st.cache_resource.clear()
            st.rerun()

    # ── Main panel: input + prediction ──────────────────────────────────
    st.subheader("🔍 Check a Message")

    user_input = st.text_area(
        "Paste your email or SMS message below:",
        placeholder="e.g. Congratulations! You've won a free prize. Click here to claim now!",
        height=160,
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        predict_btn = st.button("🚀 Predict", use_container_width=True, type="primary")
    with col2:
        clear_btn = st.button("🗑️ Clear", use_container_width=True)

    # Clear just reruns (text_area resets because state isn't stored)
    if clear_btn:
        st.rerun()

    if predict_btn:
        if not user_input.strip():
            st.warning("⚠️  Please enter a message before predicting.")
        else:
            label, spam_prob = predict(user_input, vectorizer, model)
            ham_prob = round(100 - spam_prob, 1)

            st.divider()

            # ── Result ───────────────────────────────────────────────
            if label == "Spam":
                st.markdown(
                    f"<p>Result: <span class='spam-badge'>🚨 SPAM</span></p>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<p>Result: <span class='ham-badge'>✅ NOT SPAM</span></p>",
                    unsafe_allow_html=True,
                )

            st.write("")

            # ── Probability bars ─────────────────────────────────────
            c1, c2 = st.columns(2)
            with c1:
                st.metric("🚨 Spam probability",    f"{spam_prob}%")
                st.progress(int(spam_prob))
            with c2:
                st.metric("✅ Not-Spam probability", f"{ham_prob}%")
                st.progress(int(ham_prob))

            # ── Show preprocessed text (educational) ─────────────────
            with st.expander("🔬 See how your message was preprocessed"):
                st.code(preprocess(user_input), language=None)

    # ── Example messages ─────────────────────────────────────────────────
    st.divider()
    st.subheader("💡 Try These Examples")

    examples = {
        "🚨 Spam #1": "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! Call now!",
        "🚨 Spam #2": "FREE entry in 2 a weekly competition to win FA Cup Final tkts. Text FA to 87121.",
        "✅ Ham #1":  "Hey, are we still on for lunch tomorrow? Let me know!",
        "✅ Ham #2":  "Reminder: your package has been shipped and will arrive by Friday.",
    }

    for label_text, msg in examples.items():
        with st.expander(label_text):
            st.write(msg)
            if st.button(f"Predict this", key=label_text):
                lbl, sp = predict(msg, vectorizer, model)
                if lbl == "Spam":
                    st.error(f"🚨 SPAM — {sp}% spam probability")
                else:
                    st.success(f"✅ NOT SPAM — {100-sp}% ham probability")

    # ── Footer ───────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "Built with Python · scikit-learn · NLTK · Streamlit  |  "
        "Dataset: SMS Spam Collection (UCI ML Repository)"
    )


if __name__ == "__main__":
    main()
