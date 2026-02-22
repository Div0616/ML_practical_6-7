import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

st.title("ML Practical 6 & 7 – IMDB Sentiment Analysis (Naive Bayes)")

# ─────────────────────────────────────────────────────────
# Inline dataset (replaces external "imdb dataset.csv")
# sentiment: positive = 1, negative = 0
# ─────────────────────────────────────────────────────────
reviews_data = {
    'review': [
        # Positive reviews
        "A masterpiece of storytelling with breathtaking performances",
        "One of the best films of the decade, simply outstanding",
        "The acting was superb and the direction flawless",
        "An emotional rollercoaster that left me speechless",
        "Brilliant script with memorable characters throughout",
        "I loved every single minute of this wonderful film",
        "A must-watch movie with an incredibly moving story",
        "The cinematography and music were absolutely stunning",
        "Highly recommend this heartwarming and inspiring film",
        "A perfect blend of drama and humor, truly enjoyable",
        "Great performances by the entire cast, very impressive",
        "This film moved me to tears, a true cinematic gem",
        "An engaging and captivating story from start to finish",
        "The director did an amazing job bringing this to life",
        "A beautifully crafted film with a powerful message",
        # Negative reviews
        "A complete waste of time, terribly boring and dull",
        "The worst film I have ever had the misfortune to watch",
        "Awful acting and a plot that made absolutely no sense",
        "I could not sit through this disaster of a movie",
        "Poorly written script with zero character development",
        "A total disappointment from beginning to end",
        "The story was confusing, pointless, and incredibly slow",
        "Bad direction and terrible special effects throughout",
        "I hated this movie, it was painful to watch",
        "A forgettable and uninspired piece of filmmaking",
        "This film was an absolute mess with no redeeming qualities",
        "Dreadfully dull with laughably bad performances",
        "The plot had more holes than I could count, just awful",
        "Nothing works in this film, skip it at all costs",
        "One of the most boring and tedious films ever made",
    ],
    'sentiment': ['positive'] * 15 + ['negative'] * 15
}

df = pd.DataFrame(reviews_data)

# Map labels to numeric values
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
X = df['review']
y = df['sentiment']

# ─────────────────────────────────────────────────────────
# Train / Test Split
# ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────────────────────
# TF-IDF Vectorization
# ─────────────────────────────────────────────────────────
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# ─────────────────────────────────────────────────────────
# Train Naive Bayes Model
# ─────────────────────────────────────────────────────────
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
y_pred   = nb_model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Evaluation")
st.write(f"**Accuracy:** {accuracy:.4f}")
st.text("Classification Report:\n" + classification_report(
    y_test, y_pred, target_names=["Negative", "Positive"]
))

# ─────────────────────────────────────────────────────────
# Confusion Matrix Plot
# ─────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix – IMDB Sentiment (Naive Bayes)")
plt.tight_layout()
st.pyplot(fig)

# ─────────────────────────────────────────────────────────
# Predict on a custom review
# ─────────────────────────────────────────────────────────
def predict_sentiment(review):
    review_tfidf = tfidf.transform([review])
    prediction   = nb_model.predict(review_tfidf)
    return "Positive" if prediction[0] == 1 else "Negative"

st.subheader("Try the Classifier")
user_review = st.text_input(
    "Enter a movie review:",
    value="The movie was boring and a complete waste of time",
    placeholder="Type your review here..."
)

if user_review:
    result = predict_sentiment(user_review)
    st.success(f"Sentiment: **{result}**")