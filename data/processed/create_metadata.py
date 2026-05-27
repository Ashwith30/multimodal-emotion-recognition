from pathlib import Path
import pandas as pd

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[2]

DATASET_DIR = PROJECT_ROOT / "models" / "raw" / "TESS Toronto emotional speech set data"

print("Using dataset folder:", DATASET_DIR)

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"

emotion_map = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "pleasant_surprise": "pleasant_surprise",
    "pleasant_surprised": "pleasant_surprise",
    "sad": "sad",
}

rows = []

for wav_path in DATASET_DIR.rglob("*.wav"):

    file_stem = wav_path.stem
    parts = file_stem.split("_")

    speaker = parts[0]
    transcript = parts[1].replace("-", " ").lower()

    emotion_raw = "_".join(parts[2:]).lower()
    emotion = emotion_map.get(emotion_raw)

    if emotion is None:
        print("Unknown emotion:", wav_path)
        continue

    rows.append({
        "audio_path": str(wav_path),
        "speaker": speaker,
        "transcript": transcript,
        "emotion": emotion
    })

df = pd.DataFrame(rows)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\nMetadata created successfully!")
print("Total samples:", len(df))

print("\nEmotion distribution:")
print(df["emotion"].value_counts())

print("\nSample rows:")
print(df.head())