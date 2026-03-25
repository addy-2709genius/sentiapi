import pandas as pd
import numpy as np
import joblib
import os
import ast
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import re


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def label_sentiment(rating):
    if rating >= 4.5:
        return "positive"
    elif rating <= 2.5:
        return "negative"
    else:
        return None


def train():
    print("Loading dataset...")
    df = pd.read_csv("data/zomato.csv", encoding="latin-1")

    # keep only what we need
    df = df[["reviews_list", "rate"]].dropna()

    # clean rating — comes as "4.1/5"
    df["rate"] = df["rate"].astype(str).str.replace("/5", "").str.strip()
    df = df[df["rate"] != "NEW"]
    df = df[df["rate"] != "-"]
    df["rate"] = df["rate"].astype(float)

    # extract text from reviews_list
    # format is: [('Rated 4.0', 'review text'), ...]
    def extract_review(r):
        try:
            reviews = ast.literal_eval(r)
            texts = [t for _, t in reviews if isinstance(t, str)]
            return " ".join(texts)
        except:
            return ""

    print("Extracting reviews...")
    df["text"] = df["reviews_list"].apply(extract_review)
    df["sentiment"] = df["rate"].apply(label_sentiment)
    df = df.dropna(subset=["sentiment"])
    df = df[df["text"].str.strip() != ""]
    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.len() > 10]

    print(f"Dataset size: {len(df)}")
    print(df["sentiment"].value_counts())

    X = df["text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training model...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"\nAccuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/sentiment_model.pkl")
    joblib.dump(vectorizer, "model/vectorizer.pkl")
    print("\nModel and vectorizer saved.")


if __name__ == "__main__":
    train()