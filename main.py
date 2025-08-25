import argparse
import os
import re
import joblib
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Ensure NLTK resources
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)  # remove URLs
    text = re.sub(r'[^a-z\s]', ' ', text)  # keep letters and spaces
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords.words('english') and len(t) > 1]
    return " ".join(tokens)

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns")
    df['clean_text'] = df['text'].astype(str).apply(preprocess_text)
    return df

def train_model(csv_path, save_model=None):
    df = load_data(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    report = classification_report(y_test, y_pred)
    print("Classification Report:\\n")
    print(report)

    if save_model:
        os.makedirs(os.path.dirname(save_model), exist_ok=True)
        joblib.dump({'vectorizer': vec, 'model': model}, save_model)
        print(f"Saved model to {save_model}")

    return report

def predict_text(text, load_model):
    bundle = joblib.load(load_model)
    vec = bundle['vectorizer']
    model = bundle['model']
    clean = preprocess_text(text)
    X = vec.transform([clean])
    pred = model.predict(X)[0]
    return pred

def main():
    parser = argparse.ArgumentParser(description="Social Media Sentiment Analysis (CLI)")
    parser.add_argument("--train", type=str, help="Path to CSV dataset with columns text,label")
    parser.add_argument("--save-model", type=str, default="models/model.pkl", help="Where to save trained model")
    parser.add_argument("--predict", type=str, help="Predict sentiment for a single text")
    parser.add_argument("--load-model", type=str, default="models/model.pkl", help="Path to a saved model for prediction")

    args = parser.parse_args()

    if args.train:
        report = train_model(args.train, save_model=args.save_model)
        with open("example_output.txt", "w", encoding="utf-8") as f:
            f.write("=== Classification Report ===\\n")
            f.write(report)
        print("Saved example_output.txt")
    elif args.predict:
        if not os.path.exists(args.load_model):
            raise FileNotFoundError(f"Model not found at {args.load_model}. Train first with --train.")
        sentiment = predict_text(args.predict, args.load_model)
        print(f"Text: {args.predict}\\nSentiment: {sentiment}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()