"""
Memory-Efficient Emotion Detection
DistilBERT Embeddings + MLP + Stratified Validation + Batch-wise SMOTE
"""

import os
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1️⃣ Directories
# -------------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("report_and_ppt", exist_ok=True)

# -------------------------------
# 2️⃣ Load dataset
# -------------------------------
print("Loading dataset...")
X = np.load("embeddings_train.npy", mmap_mode='r').astype(np.float32)
y = np.load("labels_train.npy", allow_pickle=True)
X_test = np.load("embeddings_test.npy", mmap_mode='r').astype(np.float32)
y_test = np.load("labels_test.npy", allow_pickle=True)

# -------------------------------
# 3️⃣ Encode labels
# -------------------------------
le = LabelEncoder()
y = le.fit_transform(y)
y_test = le.transform(y_test)

# -------------------------------
# 4️⃣ Stratified train/validation split
# -------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)
print(f"X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")

# -------------------------------
# 5️⃣ Scale features
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# -------------------------------
# 5.1️⃣ Reduce dimensionality with PCA
# -------------------------------
print("\nApplying PCA for dimensionality reduction...")
pca = PCA(n_components=256, random_state=42)  # Reduce to 256 components for efficiency
X_train = pca.fit_transform(X_train)
X_val = pca.transform(X_val)
X_test = pca.transform(X_test)
joblib.dump(pca, "models/pca.pkl")
print(f"Explained variance ratio: {sum(pca.explained_variance_ratio_):.4f}")

# -------------------------------
# 6️⃣ Batch-wise SMOTE on training only
# -------------------------------
print("\nTraining with batch-wise SMOTE...")
batch_size = 10000  # Reduced for better balancing in batches
mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),  # Deeper architecture for better capacity
    activation='relu',
    solver='adam',
    alpha=0.001,  # Increased regularization
    batch_size=64,
    learning_rate_init=0.001,
    max_iter=200,  # Increased iterations
    early_stopping=False,
    tol=1e-5,  # Tighter tolerance for more precise convergence
    n_iter_no_change=50,  # Increased to prevent early stopping in batches
    random_state=42,
    verbose=True
)

# Custom SMOTE strategy to oversample minorities to match majority
class_counts = np.bincount(y_train)
majority_count = class_counts.max()
sampling_strategy = {i: majority_count for i in range(len(class_counts)) if class_counts[i] < majority_count}

smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
best_val_f1 = 0
patience = 10
no_improve_count = 0
first_batch = True
epoch_losses = []  # Track average loss per epoch
val_f1_scores = []  # Track validation F1-scores

for epoch in range(50):
    print(f"\nEpoch {epoch + 1}/50")
    batch_losses = []
    for start in range(0, X_train.shape[0], batch_size):
        end = min(start + batch_size, X_train.shape[0])
        X_batch, y_batch = X_train[start:end], y_train[start:end]

        # Apply SMOTE only on the current batch
        X_batch_bal, y_batch_bal = smote.fit_resample(X_batch, y_batch)
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_batch_bal)

        if first_batch:
            mlp.fit(X_batch_bal, y_batch_bal, sample_weight=sample_weights)
            first_batch = False
        else:
            # Call partial_fit multiple times to ensure sufficient training per batch
            for _ in range(5):  # Repeat partial_fit 5 times per batch for deeper learning
                mlp.partial_fit(X_batch_bal, y_batch_bal, classes=np.unique(y), sample_weight=sample_weights)
        
        # Collect batch loss
        if mlp.loss_ is not None:
            batch_losses.append(mlp.loss_)

    # Average loss for the epoch
    if batch_losses:
        epoch_losses.append(np.mean(batch_losses))
    
    # Validation after each epoch
    y_val_pred = mlp.predict(X_val)
    val_f1 = f1_score(y_val, y_val_pred, average='weighted')
    val_f1_scores.append(val_f1)
    print(f"Validation F1-score: {val_f1:.4f}")

    # Custom early stopping
    if val_f1 > best_val_f1 + 0.0001:
        best_val_f1 = val_f1
        no_improve_count = 0
        joblib.dump(mlp, "models/model_mlp_best_temp.pkl")
    else:
        no_improve_count += 1
        if no_improve_count >= patience:
            print(f"Early stopping triggered after {patience} epochs with no improvement.")
            break

# Load the best model
mlp = joblib.load("models/model_mlp_best_temp.pkl")

# -------------------------------
# 7️⃣ Evaluation on validation
# -------------------------------
print("\nValidation performance:")
y_val_pred = mlp.predict(X_val)
print(classification_report(y_val, y_val_pred, target_names=le.classes_))
val_f1 = f1_score(y_val, y_val_pred, average='weighted')
print(f"Weighted F1 (Validation): {val_f1:.4f}")

# -------------------------------
# 8️⃣ Evaluation on test
# -------------------------------
print("\nTest performance:")
y_pred = mlp.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_))
test_f1 = f1_score(y_test, y_pred, average='weighted')
print(f"Weighted F1 (Test): {test_f1:.4f}")

# -------------------------------
# 9️⃣ Confusion matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 9))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (MLP Optimized + SMOTE)')
plt.tight_layout()
plt.savefig("report_and_ppt/confusion_matrix_mlp_final.png")
plt.close()

# -------------------------------
# 🔟 Save final model
# -------------------------------
joblib.dump(mlp, "models/model_mlp_final_stratified.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(le, "models/label_encoder.pkl")

print(f"\nFinal Optimized MLP Model saved. Weighted F1-score (Test): {test_f1:.4f}")

# -------------------------------
# 11️⃣ Plot training loss and validation F1-score
# -------------------------------
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, label='Training Loss', marker='o')
plt.plot(range(1, len(val_f1_scores) + 1), val_f1_scores, label='Validation F1-score', marker='s')
plt.xlabel('Epoch')
plt.ylabel('Metric')
plt.title('Training Loss and Validation F1-score per Epoch')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("report_and_ppt/training_progress.png")
plt.close()