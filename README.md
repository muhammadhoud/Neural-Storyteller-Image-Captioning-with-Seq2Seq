# Image Caption Generator - Flickr30k

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python" >
  <img src="https://img.shields.io/badge/PyTorch-2.1.0-red.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Streamlit-1.31.0-FF4B4B.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

<p align="center">
  <strong>An end-to-end deep learning system for automated image captioning using an Encoder-Decoder architecture with visual attention.</strong>
</p>

---

## Overview

This project implements an automated image captioning model trained on the Flickr30k dataset. It utilizes a pre-trained ResNet-50 model as the image encoder and an LSTM network equipped with Bahdanau (additive) attention as the text decoder. The repository includes training pipelines, feature extraction scripts, evaluation modules, and a Streamlit web application for interactive inference.

### Key Capabilities
*   **Advanced Architecture:** ResNet-50 visual feature extraction coupled with an Attention-guided LSTM decoder.
*   **Generation Strategies:** Supports both Greedy Search and Beam Search for sequence generation.
*   **Comprehensive Evaluation:** Built-in calculation of BLEU scores and token-level metrics (Precision, Recall, F1).
*   **Production Interface:** Interactive Streamlit application for real-time caption generation.

---

## System Architecture

The workflow is divided into feature extraction, attention computation, and autoregressive sequence generation. The following diagram illustrates the detailed internal mechanics of the model.

```mermaid
flowchart LR
    subgraph Encoder ["Image Encoder (ResNet-50)"]
        direction TB
        A[Input Image] --> B[CNN Layers]
        B --> C[Feature Maps<br/>2048-dim]
    end

    subgraph Attention ["Bahdanau Attention"]
        direction TB
        C --> D[Attention Weights]
        E[Previous Hidden State] --> D
        D --> F[Context Vector]
    end

    subgraph Decoder ["Text Decoder (LSTM)"]
        direction TB
        G[Previous Word] --> H[Embedding<br/>256-dim]
        H --> I[LSTM Cell<br/>512-dim]
        F --> I
        I --> J[Linear Layer]
        J --> K[Word Probabilities]
        K -.->|Autoregressive| G
    end
```

---

## Model Performance

The model was evaluated on 6,357 validation images. 

### BLEU Scores (Corpus | Average)

| Metric | Score (Corpus) | Score (Avg) |
|--------|----------------|-------------|
| **BLEU-1** | 0.6475 | 0.6327 |
| **BLEU-2** | 0.4375 | 0.4140 |
| **BLEU-3** | 0.2998 | 0.2688 |
| **BLEU-4** | 0.2013 | 0.1765 |

### Token-Level Metrics

| N-Gram | Precision | Recall | F1-Score |
|--------|-----------|--------|----------|
| **Unigram** | 0.5247 | 0.4945 | 0.4968 |
| **Bigram** | 0.2327 | 0.2215 | 0.2189 |
| **Trigram** | 0.1215 | 0.1146 | 0.1131 |

*Final Validation Loss: 2.7180*

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/muhammadhoud/flickr30k-image-captioning.git
cd flickr30k-image-captioning

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Pre-trained Models

Download the pre-trained weights and vocabulary, then place them in their respective directories:
*   `encoder_best.pth` -> `models/`
*   `decoder_best.pth` -> `models/`
*   `vocabulary.pkl` -> `data/`

### Running the Web Application

Launch the Streamlit interface to generate captions interactively:

```bash
cd app
streamlit run app.py
```
*Access the application at `http://localhost:8501`*

---

## Programmatic Usage

You can utilize the models directly within your Python code for batch processing or custom integrations.

```python
import torch
from PIL import Image
from src.models import Encoder, AttentionDecoder
from src.utils import generate_caption_greedy, load_vocabulary

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = load_vocabulary('data/vocabulary.pkl')

# Initialize and load weights
encoder = Encoder().to(device)
decoder = AttentionDecoder(vocab_size=len(vocab)).to(device)

encoder.load_state_dict(torch.load('models/encoder_best.pth'))
decoder.load_state_dict(torch.load('models/decoder_best.pth'))

# Process image and generate
image = Image.open('path/to/image.jpg')
# [Apply required transformations...]

caption = generate_caption_greedy(encoder, decoder, image_features, vocab)
print(f"Generated Caption: {caption}")
```

---

## Training from Scratch

### 1. Dataset Preparation

```bash
kaggle datasets download -d adityajn105/flickr30k
unzip flickr30k.zip -d data/
```

### 2. Feature Extraction

Extracting features prior to training significantly accelerates the training process.

```bash
python src/feature_extraction.py \
    --data_dir data/flickr30k/Images \
    --output_file data/features.pkl
```

### 3. Model Training

```bash
python src/train.py \
    --features_file data/features.pkl \
    --captions_file data/flickr30k/captions.txt \
    --epochs 30 \
    --batch_size 64 \
    --learning_rate 0.001
```

### 4. Evaluation

```bash
python src/evaluate.py \
    --encoder_path models/encoder_best.pth \
    --decoder_path models/decoder_best.pth \
    --vocab_path data/vocabulary.pkl
```

---

## Project Structure

```text
flickr30k-image-captioning/
├── app/                    # Streamlit web application
│   └── app.py
├── data/                   # Dataset and preprocessed data
│   ├── vocabulary.pkl
│   └── flickr30k_features.pkl
├── models/                 # Trained model weights
│   ├── encoder_best.pth
│   └── decoder_best.pth
├── notebooks/              # Jupyter notebooks for experiments
│   └── flickr30k_complete.ipynb
├── results/                # Training results and visualizations
│   ├── training_curves.png
│   └── loss_curves.png
├── src/                    # Source code
│   ├── models.py           # Model architectures
│   ├── dataset.py          # Dataset classes
│   ├── train.py            # Training script
│   ├── evaluate.py         # Evaluation script
│   └── utils.py            # Utility functions
└── requirements.txt        # Python dependencies
```

---

## Technical Details

### Hyperparameters
*   **Batch Size:** 64
*   **Learning Rate:** 0.001 (ReduceLROnPlateau scheduler)
*   **Optimizer:** Adam
*   **Loss Function:** Cross-Entropy Loss (ignoring padding index)
*   **Encoder/Decoder Hidden Size:** 512
*   **Embedding Size:** 256
*   **Attention Dimension:** 256
*   **Dropout:** 0.5
*   **Vocabulary Size:** ~8,000 unique words (min frequency: 5)

### Attention Mechanism
The model implements Bahdanau additive attention, allowing the decoder to focus on specific parts of the image feature map during the generation of each word:
*   `score(h_t, h_s) = v^T tanh(W_1 h_t + W_2 h_s)`
*   `α_t = softmax(score(h_t, h_s))`
*   `context_t = Σ α_t * h_s`

---

## Deployment Options

### Docker Deployment

```bash
docker build -t caption-generator .
docker run -p 8501:8501 caption-generator
```

### Cloud Deployment (Streamlit Cloud / Hugging Face Spaces)

The application is compatible with Streamlit Cloud and Hugging Face Spaces. Simply connect the repository to your chosen platform and set `app/app.py` as the main execution file.

---

## References

1. Xu, K., et al. (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. [arXiv:1502.03044](https://arxiv.org/abs/1502.03044)
2. Karpathy, A., & Fei-Fei, L. (2014). *Deep Visual-Semantic Alignments for Generating Image Descriptions*. [arXiv:1412.2306](https://arxiv.org/abs/1412.2306)
3. Luong, M., et al. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)

---

## Contact & Author Details

**Muhammad Houd**
*   **Email:** 6240houd@gmail.com
*   **LinkedIn:** [Muhammad Houd](https://www.linkedin.com/in/muhammadhoud/)
*   **GitHub:** [@muhammadhoud](https://github.com/muhammadhoud)

For questions regarding the model architecture, feature extraction pipelines, or deployment configurations, please open an issue or reach out directly.
