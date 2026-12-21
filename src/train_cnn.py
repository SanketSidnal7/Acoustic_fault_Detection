# ============================================================
# EDGE-AI ACOUSTIC FAULT DETECTION
# CNN TRAINING SCRIPT
# Dataset: MIMII Fan - 0 dB
# Classes: Normal (0), Abnormal (1)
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

# -------------------- 1. CONFIGURATION ----------------------

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 7

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(
    PROJECT_ROOT, "data", "processed", "features"
)

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
RESULT_DIR = os.path.join(PROJECT_ROOT, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(FEATURE_DIR, "train_features.npz")
VAL_FILE = os.path.join(FEATURE_DIR, "validation_features.npz")
TEST_FILE = os.path.join(FEATURE_DIR, "test_features.npz")

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "acoustic_cnn_best.pth")
HISTORY_FILE = os.path.join(RESULT_DIR, "training_history.csv")

# -------------------- 2. REPRODUCIBILITY -------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nUsing device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# -------------------- 3. LOAD DATASET ----------------------

def load_features(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Feature file not found: {file_path}"
        )

    data = np.load(file_path)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)

    if X.ndim != 3:
        raise ValueError(
            f"Expected X to have 3 dimensions, got {X.shape}"
        )

    if len(X) != len(y):
        raise ValueError("Feature and label counts do not match.")

    return X, y


X_train, y_train = load_features(TRAIN_FILE)
X_val, y_val = load_features(VAL_FILE)
X_test, y_test = load_features(TEST_FILE)

print("\nDataset shapes:")
print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

# -------------------- 4. CONVERT TO TENSORS ----------------

# Add channel dimension:
# [N, 64, 313] becomes [N, 1, 64, 313]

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
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

# -------------------- 5. DEFINE CNN MODEL ------------------

class AcousticCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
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
        x = self.features(x)
        x = self.classifier(x)
        return x


# -------------------- 6. CREATE MODEL ----------------------

model = AcousticCNN()

print("\nCNN Model:")
print(model)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nTotal trainable parameters:", total_parameters)

# This check prevents the previous empty-model error.
assert total_parameters == 286050, (
    f"Unexpected parameter count: {total_parameters}"
)

model = model.to(device)

print("\nCNN model successfully created and moved to:", device)

# -------------------- 7. CLASS WEIGHTS ---------------------

class_counts = np.bincount(y_train.numpy(), minlength=2)

if np.any(class_counts == 0):
    raise ValueError("Training data must contain both classes.")

class_weights = len(y_train) / (2.0 * class_counts)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

print("\nTraining class counts:")
print("Normal:", class_counts[0])
print("Abnormal:", class_counts[1])
print("Class weights:", class_weights.cpu().numpy())

# -------------------- 8. LOSS AND OPTIMIZER ----------------

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

# -------------------- 9. TRAINING FUNCTION -----------------

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# -------------------- 10. VALIDATION FUNCTION --------------

def validate():

    model.eval()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            running_loss += loss.item() * inputs.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    val_loss = running_loss / len(val_dataset)

    val_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    abnormal_f1 = f1_score(
        all_labels,
        all_predictions,
        pos_label=1,
        zero_division=0
    )

    return val_loss, val_accuracy, abnormal_f1


# -------------------- 11. TRAINING LOOP --------------------

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []

print("\nStarting CNN training...\n")

for epoch in range(1, EPOCHS + 1):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy, val_f1 = validate()

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "validation_abnormal_f1": val_f1
    })

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy * 100:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy * 100:.2f}% | "
        f"Abnormal F1: {val_f1:.4f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation_loss": best_val_loss,
                "parameter_count": total_parameters
            },
            BEST_MODEL_FILE
        )

        print("  Best model saved.")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping: validation loss did not improve.")
        break


# Save training history.
pd.DataFrame(history).to_csv(
    HISTORY_FILE,
    index=False
)

print("\nTraining completed.")
print("Training history saved to:", HISTORY_FILE)

# -------------------- 12. LOAD BEST MODEL ------------------

checkpoint = torch.load(
    BEST_MODEL_FILE,
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])

print("\nBest model loaded.")
print("Best epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["validation_loss"])

# -------------------- 13. FINAL TEST EVALUATION ------------

# The test set is used only here, after model selection.

model.eval()

all_test_predictions = []
all_test_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        predictions = torch.argmax(outputs, dim=1)

        all_test_predictions.extend(
            predictions.cpu().numpy()
        )

        all_test_labels.extend(
            labels.numpy()
        )

test_accuracy = accuracy_score(
    all_test_labels,
    all_test_predictions
)

test_f1 = f1_score(
    all_test_labels,
    all_test_predictions,
    pos_label=1,
    zero_division=0
)

cm = confusion_matrix(
    all_test_labels,
    all_test_predictions,
    labels=[0, 1]
)

print("\n======================================")
print("FINAL TEST RESULTS")
print("======================================")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Abnormal Class F1 Score: {test_f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

report = classification_report(
    all_test_labels,
    all_test_predictions,
    target_names=["Normal", "Abnormal"],
    zero_division=0
)

print(report)

# Save final test results.
with open(
    os.path.join(RESULT_DIR, "test_results.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write("FINAL TEST RESULTS\n\n")
    file.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n")
    file.write(f"Abnormal F1 Score: {test_f1:.4f}\n\n")
    file.write("Confusion Matrix:\n")
    file.write(str(cm))
    file.write("\n\nClassification Report:\n")
    file.write(report)

print("\nTest results saved in the results folder.")

print("\nCNN TRAINING PIPELINE COMPLETED SUCCESSFULLY!")