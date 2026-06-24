import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

EMOTIONS = ['HAPPY', 'SAD', 'SURPRISED']
data_file = 'data.txt'
model_path = './model'

# --- Load data ---
if not os.path.exists(data_file):
    raise FileNotFoundError(f"'{data_file}' not found. Run prepare_data.py first.")

data = np.loadtxt(data_file)

if data.ndim == 1 or len(data) == 0:
    raise ValueError("data.txt is empty or has only one sample. Collect more images.")

X = data[:, :-1]
y = data[:, -1].astype(int)

print(f"Dataset loaded: {len(X)} samples, {X.shape[1]} features")

# Check per-class counts — stratify needs at least 2 per class
unique, counts = np.unique(y, return_counts=True)
print("\nClass distribution:")
for cls, cnt in zip(unique, counts):
    label = EMOTIONS[cls] if cls < len(EMOTIONS) else str(cls)
    print(f"  {label}: {cnt} samples")
    if cnt < 2:
        raise ValueError(
            f"Class '{label}' has only {cnt} sample(s). "
            "Need at least 2 per class for train/test split. Collect more images."
        )

# --- Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True,
    stratify=y
)

print(f"\nTrain samples: {len(X_train)}  |  Test samples: {len(X_test)}")

# --- Train ---
print("\nTraining RandomForest...")
rf_classifier = RandomForestClassifier(
    n_estimators=200,     # more trees = more stable (default 100 is often undertrained)
    max_depth=None,       # let trees grow fully
    min_samples_split=4,  # avoid overfitting on small datasets
    random_state=42,      # reproducible results
    n_jobs=-1             # use all CPU cores
)
rf_classifier.fit(X_train, y_train)

# --- Evaluate ---
y_pred = rf_classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*40}")
print(f"  Accuracy: {accuracy * 100:.2f}%")
print(f"{'='*40}")

print("\nClassification Report:")
target_names = [EMOTIONS[i] for i in sorted(unique)]
print(classification_report(y_test, y_pred, target_names=target_names))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
# Print with labels
header = "       " + "  ".join(f"{EMOTIONS[i]:>8}" for i in sorted(unique))
print(header)
for i, row in enumerate(cm):
    label = EMOTIONS[sorted(unique)[i]] if i < len(unique) else str(i)
    print(f"  {label:>8}  " + "  ".join(f"{v:>8}" for v in row))

# --- Save ---
with open(model_path, 'wb') as f:
    pickle.dump(rf_classifier, f)

print(f"\n[OK] Model saved to {model_path}")