import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import torchaudio
import librosa

from transformers import DistilBertTokenizerFast, DistilBertModel


metadata_path = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
save_path = PROJECT_ROOT / "models" / "fusion_pipeline" / "fusion_best.pth"

df = pd.read_csv(metadata_path)

emotions = sorted(df["emotion"].unique())
label_to_id = {emotion: idx for idx, emotion in enumerate(emotions)}
df["label"] = df["emotion"].map(label_to_id)

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


class FusionDataset(Dataset):
    def __init__(self, dataframe, sample_rate=16000, max_length=3):
        self.df = dataframe.reset_index(drop=True)
        self.sample_rate = sample_rate
        self.max_samples = sample_rate * max_length

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=256,
            n_mels=64
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        audio, sr = librosa.load(row["audio_path"], sr=self.sample_rate, mono=True)
        waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)

        if waveform.shape[1] > self.max_samples:
            waveform = waveform[:, :self.max_samples]
        else:
            padding = self.max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        mel = self.mel_transform(waveform)
        mel_db = self.db_transform(mel)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        encoding = tokenizer(
            row["transcript"],
            padding="max_length",
            truncation=True,
            max_length=16,
            return_tensors="pt"
        )

        return {
            "mel": mel_db,
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(row["label"], dtype=torch.long)
        }


class SpeechEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.30),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.35),
        )

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 23, 256),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.features(x)
        x = self.projection(x)
        return x


class FusionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.speech_encoder = SpeechEncoder()
        self.text_encoder = DistilBertModel.from_pretrained("distilbert-base-uncased")

        self.classifier = nn.Sequential(
            nn.Linear(256 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, mel, input_ids, attention_mask):
        speech_emb = self.speech_encoder(mel)

        text_output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        text_emb = text_output.last_hidden_state[:, 0, :]

        fused = torch.cat([speech_emb, text_emb], dim=1)
        logits = self.classifier(fused)

        return logits


dataset = FusionDataset(df)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("Labels:", label_to_id)

model = FusionModel(num_classes=len(label_to_id)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

best_val_acc = 0.0
epochs = 10

for epoch in range(epochs):
    model.train()
    train_losses = []

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        mel = batch["mel"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        outputs = model(mel, input_ids, attention_mask)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            mel = batch["mel"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(mel, input_ids, attention_mask)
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

        print("Saved best fusion model!")

print("Best fusion validation accuracy:", best_val_acc)