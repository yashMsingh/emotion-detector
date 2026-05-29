# src/preprocess.py
import re

def clean_text(text):
    """
    Clean and normalize raw text for ML.
    """
    text = text.lower()
    text = re.sub(r"http\S+", "", text)       # Remove URLs
    text = re.sub(r"@\S+", "", text)          # Remove mentions
    text = re.sub(r"#\S+", "", text)          # Remove hashtags
    text = re.sub(r"[^a-zA-Z\s]", "", text)   # Remove punctuation / numbers
    text = text.strip()
    return text
