import joblib
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
import re

# Define a basic text cleaning function (since preprocess.clean_text is not provided)
def clean_text(text):
    """
    Basic text cleaning: lowercase, remove special characters, and extra whitespace.
    Replace this with the original preprocess.clean_text if available.
    """
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # Remove special characters
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra whitespace
    return text

# Load trained model, scaler, and label encoder
model = joblib.load("models/model_mlp_dropout.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# Load DistilBERT (same as training)
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
bert_model = AutoModel.from_pretrained("distilbert-base-uncased")

def get_embedding(text):
    """
    Extract DistilBERT embedding (CLS token) for a given text.
    Returns a scaled 768-dimensional feature vector.
    """
    text = clean_text(text)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512  # Match typical DistilBERT settings
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)
    embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()  # CLS token
    embedding = embedding.reshape(1, -1)  # Shape: (1, 768)
    embedding_scaled = scaler.transform(embedding)  # Apply StandardScaler
    return embedding_scaled

def predict_emotion(text):
    """
    Predict the emotion for a given text using the trained MLP model.
    Returns the decoded emotion label.
    """
    X = get_embedding(text)
    pred = model.predict(X)[0]  # Predict class index
    return label_encoder.inverse_transform([pred])[0]  # Decode to label name

if __name__ == "__main__":
    user_input = input("Enter a sentence: ")
    emotion = predict_emotion(user_input)
    print(f"Predicted Emotion: {emotion}")