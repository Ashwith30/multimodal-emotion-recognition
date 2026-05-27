import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
from tqdm import tqdm


metadata_path = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
save_path = PROJECT_ROOT / "models" / "text_pipeline" / "text_distilbert_best.pth"

df = pd.read_csv(metadata_path)

emotions = sorted(df["emotion"].unique())
label_to_id = {emotion: idx for idx, emotion in enumerate(emotions)}
id_to_label = {idx: emotion for emotion, idx in label_to_id.items()}

df["label"] = df["emotion"].map(label_to_id)

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


class TextEmotionDataset(Dataset):
    def __init__(self, dataframe):
        self.texts = dataframe["transcript"].tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=16,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long)
        }


dataset = TextEmotionDataset(df)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("Labels:", label_to_id)

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(label_to_id),
    id2label=id_to_label,
    label2id=label_to_id
)

model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5)

best_val_acc = 0.0
epochs = 5

for epoch in range(epochs):
    model.train()
    train_losses = []

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            preds = torch.argmax(outputs.logits, dim=1)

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
            "id_to_label": id_to_label,
            "val_accuracy": best_val_acc
        }, save_path)

        print("Saved best text model!")

print("Best validation accuracy:", best_val_acc)