from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# Initialize FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="Analyze sentiment of text using fine-tuned BERT model",
    version="1.0.0"
)

# Load model from HuggingFace Hub
MODEL_NAME = "abdullahakramgondal7/bert-sentiment-imdb"

print("Loading model from HuggingFace Hub...")
classifier = pipeline("text-classification", model=MODEL_NAME)
print("Model loaded successfully!")

# Input schema
class TextInput(BaseModel):
    text: str

# Label mapping
LABEL_MAP = {
    "LABEL_0": "NEGATIVE",
    "LABEL_1": "POSITIVE"
}

# Root endpoint
@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running!"}

# Prediction endpoint
@app.post("/predict")
def predict(input: TextInput):
    result = classifier(input.text)[0]

    confidence = round(result["score"], 4)

    # Neutral trick — if model is not confident enough
    if confidence < 0.85:
        sentiment = "NEUTRAL"
    else:
        sentiment = LABEL_MAP[result["label"]]

    return {
        "text": input.text,
        "sentiment": sentiment,
        "confidence": confidence
    }