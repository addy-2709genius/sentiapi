import joblib
import re
import os


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_model():
    model_path = "model/sentiment_model.pkl"
    vectorizer_path = "model/vectorizer.pkl"

    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            "Model files not found. Run model/train.py first."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


# load once when server starts
model, vectorizer = load_model()


def predict_sentiment(text: str) -> dict:
    cleaned = clean_text(text)

    if not cleaned:
        return {
            "text": text,
            "sentiment": "neutral",
            "confidence": 0.0,
            "error": "Could not extract meaningful text"
        }

    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    confidence = round(float(max(probabilities)), 4)

    return {
        "text": text,
        "sentiment": prediction,
        "confidence": confidence
    }