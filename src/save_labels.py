# src/save_labels.py
"""
Save emotion labels (train/test) into .npy files
to be used with precomputed embeddings.
"""

from datasets import load_dataset
from sklearn.model_selection import train_test_split
import numpy as np
from preprocess import clean_text

print("Loading dataset...")
dataset = load_dataset("boltuix/emotions-dataset")

# Columns
text_col = 'Sentence'
label_col = 'Label'

# Preprocess text
texts = [clean_text(t) for t in dataset['train'][text_col]]
labels = dataset['train'][label_col]

# Split same as before
train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# Save label arrays
np.save("labels_train.npy", train_labels)
np.save("labels_test.npy", test_labels)

print(" Labels saved successfully: labels_train.npy & labels_test.npy")
