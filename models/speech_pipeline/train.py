import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from models.speech_pipeline.dataset import SpeechEmotionDataset
from models.speech_pipeline.model import SpeechCNN


metadata_path = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
save_path = PROJECT_ROOT / "models" / "speech_pipeline" / "speech_cnn_best.pth"

df = pd.read_csv(metadata_path)

emotions = sorted(df["emotion"].unique())
label_to_id = {emotion: idx for idx, emotion in enumerate(emotions)}

dataset = SpeechEmotionDataset(metadata_path, label_to_id)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("Labels:", label_to_id)

model = SpeechCNN(num_classes=len(label_to_id)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

best_val_acc = 0.0
epochs = 20

for epoch in range(epochs):
    model.train()
    train_losses = []

    for mels, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        mels = mels.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(mels)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for mels, labels in val_loader:
            mels = mels.to(device)
            labels = labels.to(device)

            outputs = model(mels)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_acc = accuracy_score(all_labels, all_preds)
    avg_loss = sum(train_losses) / len(train_losses)

    print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val Accuracy={val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "model_state_dict": model.state_dict(),
            "label_to_id": label_to_id,
            "val_accuracy": best_val_acc
        }, save_path)

        print("Saved best model!")

print("Best validation accuracy:", best_val_acc)