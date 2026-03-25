from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from app.predict import predict_sentiment


app = FastAPI(
    title="SentiAPI",
    description="Sentiment analysis API trained on Zomato restaurant reviews",
    version="1.0.0"
)


class ReviewRequest(BaseModel):
    text: str


class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float


@app.get("/ui", response_class=HTMLResponse)
def ui():
    with open("app/index.html") as f:
        return f.read()


@app.get("/")
def root():
    return {
        "message": "SentiAPI is running",
        "usage": "POST /predict with JSON body: {text: your review here}",
        "docs": "/docs",
        "ui": "/ui"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=SentimentResponse)
def predict(request: ReviewRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    result = predict_sentiment(request.text)
    return result


@app.post("/predict/batch")
def predict_batch(reviews: list[ReviewRequest]):
    if len(reviews) > 50:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 50")
    results = [predict_sentiment(r.text) for r in reviews]
    return {"results": results, "count": len(results)}