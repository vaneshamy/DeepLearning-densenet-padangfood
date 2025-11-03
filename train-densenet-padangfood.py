import torch
from torch import nn, optim
from torchvision import datasets, transforms, models
from torch.utils.data import random_split, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import time
import os

# --- PATH DATASET ---
dataset_path = r"C:\Users\Yatinde\Deep Learning - DenseNet\dataset_padang_food"

# --- TRANSFORMASI GAMBAR ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- LOAD DATASET ---
dataset = datasets.ImageFolder(dataset_path, transform=transform)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# --- MODEL DENSENET ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from torchvision.models import DenseNet121_Weights
model = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)

for param in model.parameters():
    param.requires_grad = False  # Freeze pretrained weights

num_features = model.classifier.in_features
model.classifier = nn.Sequential(
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, len(dataset.classes)),
    nn.LogSoftmax(dim=1)
)
model.to(device)

# --- LOSS & OPTIMIZER ---
criterion = nn.NLLLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# --- TRAINING LOOP ---
epochs = 10
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

start_time = time.time()

for epoch in range(epochs):
    model.train()
    running_loss, correct_train, total_train = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds = torch.exp(output).argmax(dim=1)
        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_acc = correct_train / total_train

    # --- VALIDATION ---
    model.eval()
    val_loss, correct_val, total_val = 0, 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            val_loss += criterion(output, labels).item()
            preds = torch.exp(output).argmax(dim=1)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

    val_loss /= len(test_loader)
    val_acc = correct_val / total_val

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(f"Epoch {epoch+1}/{epochs}.. "
          f"Train Loss: {train_loss:.3f}.. "
          f"Val Loss: {val_loss:.3f}.. "
          f"Train Acc: {train_acc*100:.2f}%.. "
          f"Val Acc: {val_acc*100:.2f}%")

end_time = time.time()
training_time = end_time - start_time

print(f"\nTraining selesai dalam {training_time/60:.2f} menit.")

# --- GRAFIK HASIL TRAINING ---
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', marker='o')
plt.plot(val_losses, label='Validation Loss', marker='o')
plt.title('Loss per Epoch')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train Accuracy', marker='o')
plt.plot(val_accuracies, label='Validation Accuracy', marker='o')
plt.title('Accuracy per Epoch')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True)
plt.tight_layout()
plt.show()

# --- EVALUASI AKHIR ---
print("\n=== Evaluasi Model ===")

model.eval()
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        probs = torch.exp(output)
        preds = probs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# --- Classification Report ---
report = classification_report(all_labels, all_preds, target_names=dataset.classes, output_dict=True)
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=dataset.classes))

# --- Akurasi, Precision, Recall, F1 Keseluruhan ---
overall_accuracy = report['accuracy']
macro_precision = report['macro avg']['precision']
macro_recall = report['macro avg']['recall']
macro_f1 = report['macro avg']['f1-score']

print(f"\nAkurasi Keseluruhan: {overall_accuracy*100:.2f}%")
print(f"Rata-rata Precision (Macro): {macro_precision:.3f}")
print(f"Rata-rata Recall (Macro): {macro_recall:.3f}")
print(f"Rata-rata F1-Score (Macro): {macro_f1:.3f}")

# --- ROC/AUC (Macro Average) ---
try:
    y_true_bin = np.zeros((len(all_labels), len(dataset.classes)))
    for i, label in enumerate(all_labels):
        y_true_bin[i, label] = 1
    roc_auc_macro = roc_auc_score(y_true_bin, all_probs, average='macro', multi_class='ovr')
    print(f"ROC AUC (Macro): {roc_auc_macro:.3f}")
except Exception as e:
    print("ROC AUC tidak dapat dihitung:", e)

# --- CONFUSION MATRIX ---
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=dataset.classes)
plt.figure(figsize=(8, 6))
disp.plot(cmap='Blues', xticks_rotation=45)
plt.title("Confusion Matrix - DenseNet121 (Padang Food Dataset)")
plt.tight_layout()
plt.show()

# --- Total waktu ---
print(f"Total Waktu Komputasi (Training + Testing): {training_time:.2f} detik")
