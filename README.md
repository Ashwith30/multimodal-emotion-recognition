
# 🎙️ Multimodal Emotion Recognition using Speech and Text

## 📌 Objective

This project builds a complete **Multimodal Emotion Recognition System** using:

1. Speech-only input
2. Text-only input
3. Multimodal Fusion of speech and text

The system predicts human emotions from audio speech signals and transcripts using Deep Learning and Transformer-based architectures.

---

# 📂 Dataset

Dataset Used:
## Toronto Emotional Speech Set (TESS)

The dataset contains:
- Speech audio samples
- Corresponding transcript words
- Emotion labels

### Emotion Classes Used

- angry
- disgust
- fear
- happy
- neutral
- sad

### Total Samples

```text
2400
````

---

# 🏗️ Project Structure

```text
multimodal-emotion-recognition/
│
├── app.py
│
├── data/
│   ├── processed/
│   │   ├── create_metadata.py
│   │   └── metadata.csv
│
├── models/
│   ├── raw/
│   │   └── TESS Toronto emotional speech set data/
│   │
│   ├── speech_pipeline/
│   │   ├── dataset.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── test.py
│   │   └── speech_cnn_best.pth
│   │
│   ├── text_pipeline/
│   │   ├── train.py
│   │   ├── test.py
│   │   └── text_distilbert_best.pth
│   │
│   └── fusion_pipeline/
│       ├── train.py
│       ├── test.py
│       └── fusion_best.pth
│
├── Results/
│   ├── accuracy_results.csv
│   ├── generate_plots.py
│   ├── confusion_matrix.py
│   └── plots/
│       ├── accuracy_comparison.png
│       ├── speech_confusion_matrix.png
│       └── fusion_confusion_matrix.png
│
├── requirements.txt
└── README.md
```

---

# ⚙️ System Pipeline

The project consists of 3 independent pipelines:

---

# 🎧 1. Speech-only Emotion Recognition

## Preprocessing

* Audio loading using librosa
* Mono conversion
* Resampling to 16 kHz
* Fixed-length padding/truncation

## Feature Extraction

* Mel Spectrogram extraction
* dB conversion
* Feature normalization

## Model Architecture

### CNN-based Speech Emotion Classifier

Architecture:

* Conv2D
* BatchNorm
* ReLU
* MaxPooling
* Dropout
* Fully Connected layers

## Result

```text
Validation Accuracy: 100%
```

---

# 📝 2. Text-only Emotion Recognition

## Text Processing

* Transcript extraction from filenames
* Tokenization using DistilBERT tokenizer

## Model Architecture

### DistilBERT Sequence Classification

Used:

* HuggingFace Transformers
* DistilBERT pretrained model

## Result

```text
Validation Accuracy: 15.83%
```

## Why Text Accuracy is Low

The TESS dataset transcripts contain only short neutral words such as:

```text
back, bar, base, bath, bean
```

These words do not carry emotional meaning.

Emotion information is primarily encoded in:

* pitch
* tone
* energy
* prosody

which are captured by the speech pipeline.

---

# 🔀 3. Multimodal Fusion Model

## Fusion Strategy

The fusion model combines:

* Speech embeddings from CNN encoder
* Text embeddings from DistilBERT

using feature concatenation.

## Architecture

```text
Speech Encoder + Text Encoder
            ↓
      Feature Fusion
            ↓
   Fully Connected Classifier
            ↓
      Emotion Prediction
```

## Result

```text
Validation Accuracy: 100%
```

---

# 📊 Final Results

| Model                | Validation Accuracy |
| -------------------- | ------------------: |
| Speech-only CNN      |             100.00% |
| Text-only DistilBERT |              15.83% |
| Multimodal Fusion    |             100.00% |

---

# 📈 Generated Plots

Generated inside:

```text
Results/plots/
```

Plots include:

* Accuracy comparison chart
* Speech confusion matrix
* Fusion confusion matrix

---

# 🧠 Key Observations

## Speech Carries Most Emotional Information

Speech features such as:

* pitch
* tone
* speaking intensity
* energy
* temporal patterns

provide strong emotional cues.

---

## Text-only Performance is Weak

The transcripts are semantically neutral and do not contain emotion-specific words.

Thus text-only prediction performs close to random chance.

---

## Fusion Improves Robustness

Fusion combines:

* acoustic emotional cues
* contextual text features

leading to strong multimodal performance.

---

# 💻 Frontend Demo

The project includes a Streamlit-based web application for live emotion prediction.

## Supported Modes

* Speech-only prediction
* Text-only prediction
* Multimodal Fusion prediction

---

# 🚀 Running the Project

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🛠️ Metadata Creation

```bash
python data/processed/create_metadata.py
```

---

# 🎧 Train Speech Model

```bash
python models/speech_pipeline/train.py
```

---

# 📝 Train Text Model

```bash
python models/text_pipeline/train.py
```

---

# 🔀 Train Fusion Model

```bash
python models/fusion_pipeline/train.py
```

---

# 📊 Generate Result Plots

```bash
python Results/generate_plots.py
python Results/confusion_matrix.py
```

---

# 🌐 Run Frontend App

```bash
streamlit run app.py
```

---

# 🎯 Example Usage

## Speech-only

Upload:

```text
OAF_back_angry.wav
```

Output:

```text
Predicted Emotion: angry
```

---

## Text-only

Input:

```text
back
```

Output:

```text
Predicted Emotion: neutral/fear/etc.
```

---

## Fusion

Input:

```text
Audio: OAF_back_angry.wav
Text: back
```

Output:

```text
Predicted Emotion: angry
```

---

# 🧪 Technologies Used

* Python
* PyTorch
* Torchaudio
* Librosa
* HuggingFace Transformers
* DistilBERT
* Streamlit
* Scikit-learn
* Matplotlib
* Seaborn

---

# 📌 Future Improvements

Possible future enhancements:

* Real-time microphone emotion detection
* Attention-based fusion
* Transformer-based speech encoders
* Support for larger emotion datasets
* Deployment on HuggingFace Spaces or Streamlit Cloud

---

