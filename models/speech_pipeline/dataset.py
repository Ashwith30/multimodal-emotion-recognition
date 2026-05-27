import pandas as pd
import torch
from torch.utils.data import Dataset
import torchaudio
import librosa


class SpeechEmotionDataset(Dataset):
    def __init__(self, metadata_path, label_to_id, sample_rate=16000, max_length=3):
        self.df = pd.read_csv(metadata_path)
        self.label_to_id = label_to_id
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

        audio_path = row["audio_path"]
        emotion = row["emotion"]

        audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)

        waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)

        if waveform.shape[1] > self.max_samples:
            waveform = waveform[:, :self.max_samples]
        else:
            padding = self.max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        mel = self.mel_transform(waveform)
        mel_db = self.db_transform(mel)

        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        label = torch.tensor(self.label_to_id[emotion], dtype=torch.long)

        return mel_db, label