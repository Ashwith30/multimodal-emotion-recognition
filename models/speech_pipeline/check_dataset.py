import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
from torch.utils.data import DataLoader
from models.speech_pipeline.dataset import SpeechEmotionDataset


metadata_path = PROJECT_ROOT / "data" / "processed" / "metadata.csv"

df = pd.read_csv(metadata_path)

emotions = sorted(df["emotion"].unique())
label_to_id = {emotion: idx for idx, emotion in enumerate(emotions)}

print("Labels:", label_to_id)

dataset = SpeechEmotionDataset(metadata_path, label_to_id)

mel, label = dataset[0]

print("Mel shape:", mel.shape)
print("Label:", label)

loader = DataLoader(dataset, batch_size=8, shuffle=True)

batch_mels, batch_labels = next(iter(loader))

print("Batch mel shape:", batch_mels.shape)
print("Batch labels shape:", batch_labels.shape)