# ============================================================
# EDGE-AI ACOUSTIC FAULT DETECTION
# EXPERIMENT 2: TEMPORALLY NORMALIZED CNN
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# ---------------- CONFIGURATION ----------------

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 7

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(
    ROOT, "data", "processed", "features_temporal"
)

MODEL_DIR = os.path.join(ROOT, "models")
RESULT_DIR = os.path.join(ROOT, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(FEATURE_DIR, "train_features.npz")
VAL_FILE = os.path.join(FEATURE_DIR, "validation_features.npz")
TEST_FILE = os.path.join(FEATURE_DIR, "test_features.npz")

BEST_MODEL_FILE = os.path.join(
    MODEL_DIR, "acoustic_cnn_temporal_best.pth"
)

HISTORY_FILE = os.path.join(
    RESULT_DIR, "training_history_temporal.csv"
)

TEST_RESULT_FILE = os.path.join(
    RESULT_DIR, "test_results_temporal.txt"
)

# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nUsing device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ---------------- LOAD DATA ----------------

def load_features(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    data = np.load(path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)

    if X.ndim != 3 or len(X) != len(y):
        raise ValueError("Invalid feature or label dimensions.")

    if not np.isfinite(X).all():
        raise ValueError("Features contain NaN or infinity.")

    return X, y


X_train, y_train = load_features(TRAIN_FILE)
X_val, y_val = load_features(VAL_FILE)
X_test, y_test = load_features(TEST_FILE)

print("\nDataset shapes:")
print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

# ---------------- TENSORS AND LOADERS ----------------

X_train = torch.from_numpy(X_train).unsqueeze(1)
X_val = torch.from_numpy(X_val).unsqueeze(1)
X_test = torch.from_numpy(X_test).unsqueeze(1)

y_train = torch.from_numpy(y_train)
y_val = torch.from_numpy(y_val)
y_test = torch.from_numpy(y_test)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0,
    pin_memory=(device.type == "cuda")
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0,
    pin_memory=(device.type == "cuda")
)

# ---------------- CNN ARCHITECTURE ----------------

class AcousticCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 8))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = AcousticCNN().to(device)

total_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

assert total_parameters == 286050

print("\nTrainable parameters:", total_parameters)

# ---------------- CLASS WEIGHTS ----------------

class_counts = np.bincount(y_train.numpy(), minlength=2)

if np.any(class_counts == 0):
    raise ValueError("Both classes must be present.")

class_weights = len(y_train) / (2.0 * class_counts)

class_weights = torch.tensor(
    class_weights, dtype=torch.float32, device=device
)

print("Class counts:", class_counts)
print("Class weights:", class_weights.cpu().numpy())

# ---------------- LOSS AND OPTIMIZER ----------------

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

# ---------------- TRAINING ----------------

def train_one_epoch():

    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def validate():

    model.eval()
    total_loss = 0
    predictions_all = []
    labels_all = []

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels_device = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels_device)

            total_loss += loss.item() * inputs.size(0)

            predictions_all.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

            labels_all.extend(labels.numpy())

    val_loss = total_loss / len(val_dataset)

    val_accuracy = accuracy_score(
        labels_all, predictions_all
    )

    val_f1 = f1_score(
        labels_all, predictions_all,
        pos_label=1, zero_division=0
    )

    return val_loss, val_accuracy, val_f1


# ---------------- TRAINING LOOP ----------------

best_val_loss = float("inf")
wait = 0
history = []

print("\nStarting temporal CNN training...\n")

for epoch in range(1, EPOCHS + 1):

    train_loss, train_acc = train_one_epoch()
    val_loss, val_acc, val_f1 = validate()

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
        "validation_abnormal_f1": val_f1
    })

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc*100:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc*100:.2f}% | "
        f"Abnormal F1: {val_f1:.4f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        wait = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "validation_loss": best_val_loss,
            "parameter_count": total_parameters
        }, BEST_MODEL_FILE)

        print("  Best temporal model saved.")

    else:
        wait += 1

    if wait >= PATIENCE:
        print("\nEarly stopping.")
        break


pd.DataFrame(history).to_csv(HISTORY_FILE, index=False)

print("\nTraining completed.")
print("History saved:", HISTORY_FILE)

# ---------------- LOAD BEST MODEL ----------------

checkpoint = torch.load(BEST_MODEL_FILE, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

print("Loaded best model from epoch:", checkpoint["epoch"])

# ---------------- FINAL TEST EVALUATION ----------------

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        outputs = model(inputs.to(device))

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())


accuracy = accuracy_score(all_labels, all_predictions)

abnormal_f1 = f1_score(
    all_labels, all_predictions,
    pos_label=1, zero_division=0
)

cm = confusion_matrix(
    all_labels, all_predictions, labels=[0, 1]
)

report = classification_report(
    all_labels, all_predictions,
    target_names=["Normal", "Abnormal"],
    zero_division=0
)

print("\n========== TEMPORAL CNN TEST RESULTS ==========")
print(f"Test Accuracy: {accuracy*100:.2f}%")
print(f"Abnormal F1: {abnormal_f1:.4f}")
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", report)

with open(TEST_RESULT_FILE, "w", encoding="utf-8") as file:
    file.write("TEMPORAL CNN TEST RESULTS\n\n")
    file.write(f"Accuracy: {accuracy*100:.2f}%\n")
    file.write(f"Abnormal F1: {abnormal_f1:.4f}\n")
    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))
    file.write("\n\nClassification Report:\n")
    file.write(report)

print("\nResults saved:", TEST_RESULT_FILE)
print("\nTEMPORAL CNN EXPERIMENT COMPLETED!")