import streamlit as st
from pathlib import Path
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import librosa

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    DistilBertModel,
)

from models.speech_pipeline.model import SpeechCNN


PROJECT_ROOT = Path(__file__).resolve().parent

SPEECH_MODEL_PATH = PROJECT_ROOT / "models" / "speech_pipeline" / "speech_cnn_best.pth"
TEXT_MODEL_PATH = PROJECT_ROOT / "models" / "text_pipeline" / "text_distilbert_best.pth"
FUSION_MODEL_PATH = PROJECT_ROOT / "models" / "fusion_pipeline" / "fusion_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


st.set_page_config(
    page_title="Multimodal Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ Multimodal Emotion Recognition")
st.write("Predict emotion using speech, text, or multimodal fusion.")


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


@st.cache_resource
def load_speech_model():
    checkpoint = torch.load(SPEECH_MODEL_PATH, map_location=device)
    label_to_id = checkpoint["label_to_id"]
    id_to_label = {v: k for k, v in label_to_id.items()}

    model = SpeechCNN(num_classes=len(label_to_id))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, id_to_label


@st.cache_resource
def load_text_model():
    checkpoint = torch.load(TEXT_MODEL_PATH, map_location=device)
    label_to_id = checkpoint["label_to_id"]
    id_to_label = checkpoint["id_to_label"]

    if isinstance(list(id_to_label.keys())[0], str):
        id_to_label = {int(k): v for k, v in id_to_label.items()}

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(label_to_id)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, tokenizer, id_to_label


@st.cache_resource
def load_fusion_model():
    checkpoint = torch.load(FUSION_MODEL_PATH, map_location=device)
    label_to_id = checkpoint["label_to_id"]
    id_to_label = {v: k for k, v in label_to_id.items()}

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    model = FusionModel(num_classes=len(label_to_id))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, tokenizer, id_to_label


def audio_to_mel(audio_path, sample_rate=16000, max_length=3):
    audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True)

    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)

    max_samples = sample_rate * max_length

    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
    else:
        padding = max_samples - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, padding))

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=1024,
        hop_length=256,
        n_mels=64
    )

    db_transform = torchaudio.transforms.AmplitudeToDB()

    mel = mel_transform(waveform)
    mel_db = db_transform(mel)

    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

    return mel_db.unsqueeze(0)


def save_uploaded_audio(audio_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_file.read())
        return tmp.name


def predict_speech(audio_file):
    model, id_to_label = load_speech_model()

    tmp_path = save_uploaded_audio(audio_file)
    mel = audio_to_mel(tmp_path).to(device)

    with torch.no_grad():
        logits = model(mel)
        probs = F.softmax(logits, dim=1)
        confidence, pred_id = torch.max(probs, dim=1)

    return id_to_label[pred_id.item()], confidence.item() * 100


def predict_text(text):
    model, tokenizer, id_to_label = load_text_model()

    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=16,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probs = F.softmax(outputs.logits, dim=1)
        confidence, pred_id = torch.max(probs, dim=1)

    return id_to_label[pred_id.item()], confidence.item() * 100


def predict_fusion(audio_file, text):
    model, tokenizer, id_to_label = load_fusion_model()

    tmp_path = save_uploaded_audio(audio_file)
    mel = audio_to_mel(tmp_path).to(device)

    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=16,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(mel, input_ids, attention_mask)
        probs = F.softmax(logits, dim=1)
        confidence, pred_id = torch.max(probs, dim=1)

    return id_to_label[pred_id.item()], confidence.item() * 100


mode = st.sidebar.radio(
    "Choose prediction mode",
    ["Speech-only", "Text-only", "Fusion"]
)

st.sidebar.write(f"Device: `{device}`")


if mode == "Speech-only":
    st.header("🎧 Speech-only Emotion Prediction")

    audio_file = st.file_uploader("Upload a WAV audio file", type=["wav"])

    if audio_file is not None:
        st.audio(audio_file)

        if st.button("Predict Speech Emotion"):
            emotion, confidence = predict_speech(audio_file)

            st.success(f"Predicted Emotion: **{emotion}**")
            st.info(f"Confidence: **{confidence:.2f}%**")


elif mode == "Text-only":
    st.header("📝 Text-only Emotion Prediction")

    text = st.text_input("Enter transcript text", placeholder="Example: back")

    if st.button("Predict Text Emotion"):
        if text.strip():
            emotion, confidence = predict_text(text)

            st.success(f"Predicted Emotion: **{emotion}**")
            st.info(f"Confidence: **{confidence:.2f}%**")
        else:
            st.warning("Please enter some text.")


elif mode == "Fusion":
    st.header("🔀 Multimodal Fusion Emotion Prediction")

    audio_file = st.file_uploader("Upload a WAV audio file", type=["wav"])
    text = st.text_input("Enter transcript text", placeholder="Example: back")

    if audio_file is not None:
        st.audio(audio_file)

    if st.button("Predict Fusion Emotion"):
        if audio_file is not None and text.strip():
            emotion, confidence = predict_fusion(audio_file, text)

            st.success(f"Predicted Emotion: **{emotion}**")
            st.info(f"Confidence: **{confidence:.2f}%**")
        else:
            st.warning("Please upload audio and enter transcript text.")