import os
import re
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from xquik_export import normalize_xquik_rows

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
STOPWORDS = set(stopwords.words('english'))
SAMPLE_DATASET = Path(__file__).resolve().with_name("sample_dataset.csv")

st.set_page_config(page_title="Social Media Sentiment Analysis", layout="centered")

st.title("🧠 Social Media Sentiment Analysis")
st.write("Type in a message or load a CSV to predict **positive / negative / neutral** sentiment.")

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

@st.cache_resource
def get_or_train_model():
    # If a trained model exists, load it; else train quickly on sample data
    model_path = "models/model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)

    os.makedirs("models", exist_ok=True)
    # Fallback quick training
    df = pd.read_csv(SAMPLE_DATASET)
    df['clean_text'] = df['text'].astype(str).apply(preprocess_text)
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X = vec.fit_transform(df['clean_text'])
    y = df['label']
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    bundle = {"vectorizer": vec, "model": clf}
    joblib.dump(bundle, model_path)
    return bundle

bundle = get_or_train_model()
vec = bundle["vectorizer"]
model = bundle["model"]

tab_text, tab_csv = st.tabs(["🔤 Single Text", "📄 CSV Upload"])

with tab_text:
    user_text = st.text_area("Enter text", height=120, placeholder="e.g., I love this product!")
    if st.button("Predict Sentiment"):
        if user_text.strip():
            clean = preprocess_text(user_text)
            X = vec.transform([clean])
            pred = model.predict(X)[0]
            st.subheader(f"Predicted Sentiment: **{pred}**")
        else:
            st.warning("Please enter some text.")

with tab_csv:
    st.write(
        "Upload a CSV with a `text` column, or a Xquik export with "
        "`tweet_text`, `full_text`, `content`, `body`, `message`, or `comment`."
    )
    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        normalized_rows = normalize_xquik_rows(df)
        if not normalized_rows:
            st.error("CSV has no usable text in a supported text column.")
        else:
            normalized_df = pd.DataFrame(normalized_rows, columns=["source_id", "text"])
            normalized_df['clean_text'] = normalized_df['text'].astype(str).apply(preprocess_text)
            X = vec.transform(normalized_df['clean_text'])
            normalized_df['predicted_sentiment'] = model.predict(X)
            st.dataframe(normalized_df[['source_id', 'text', 'predicted_sentiment']])
            st.download_button(
                "Download predictions",
                data=normalized_df.to_csv(index=False).encode('utf-8'),
                file_name="predictions.csv",
                mime="text/csv",
            )

st.caption("Tip: For best results, train the model with more data using the CLI, then reload the app.")
