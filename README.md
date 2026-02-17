# Image Caption Generator - Flickr30k

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31.0-FF4B4B.svg)

An end-to-end deep learning project for automatically generating captions for images using an Encoder-Decoder architecture with Attention mechanism, trained on the Flickr30k dataset.

## Features

- **Advanced Architecture**: Encoder-Decoder with Attention mechanism
- **Multiple Generation Methods**: Greedy Search and Beam Search
- **High Performance**: Achieves competitive BLEU scores
- **Interactive Web App**: Easy-to-use Streamlit interface
- **Comprehensive Evaluation**: BLEU scores, token metrics, and visual comparisons

## Model Performance

| Metric           | Score  |
|------------------|--------|
| BLEU-1           | 0.6475 |
| BLEU-2           | 0.4375 |
| BLEU-3           | 0.2998 |
| BLEU-4           | 0.2013 |
| Validation Loss  | 2.7180 |


## Architecture

### Encoder
- **Base Model**: ResNet-50 (pre-trained on ImageNet)
- **Feature Extraction**: 2048-dimensional features
- **Hidden Size**: 512 dimensions
- **Regularization**: Batch Normalization + Dropout (0.5)

### Decoder
- **Type**: LSTM with Bahdanau Attention
- **Embedding Size**: 256 dimensions
- **Hidden Size**: 512 dimensions
- **Layers**: 2-layer LSTM
- **Vocabulary Size**: ~8,000 words
- **Attention Mechanism**: Additive (Bahdanau) attention

## Quick Start

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/flickr30k-image-captioning.git
cd flickr30k-image-captioning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Pre-trained Models

Download the pre-trained models from [Google Drive/Kaggle] and place them in the `models/` directory:
- `encoder_best.pth`
- `decoder_best.pth`
- `vocabulary.pkl` (place in `data/` directory)

### Run the Web App
```bash
cd app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

### Using the Streamlit App

1. Upload an image (JPG, JPEG, or PNG)
2. Select caption generation method (Greedy/Beam Search)
3. Adjust beam width and max length (optional)
4. Click "Generate Caption"
5. View the generated captions!

### Using Python Code
```python
import torch
from PIL import Image
from src.models import Encoder, AttentionDecoder
from src.utils import generate_caption_greedy, load_vocabulary

# Load models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = load_vocabulary('data/vocabulary.pkl')
encoder = Encoder().to(device)
decoder = AttentionDecoder(vocab_size=len(vocab)).to(device)

encoder.load_state_dict(torch.load('models/encoder_best.pth'))
decoder.load_state_dict(torch.load('models/decoder_best.pth'))

# Load and process image
image = Image.open('path/to/image.jpg')
# ... (preprocessing code)

# Generate caption
caption = generate_caption_greedy(encoder, decoder, image_features, vocab)
print(f"Generated Caption: {caption}")
```

## Training from Scratch

### 1. Download Dataset
```bash
# Using Kaggle API
kaggle datasets download -d adityajn105/flickr30k
unzip flickr30k.zip -d data/
```

### 2. Extract Image Features
```python
python src/feature_extraction.py --data_dir data/flickr30k/Images --output_file data/features.pkl
```

### 3. Train the Model
```python
python src/train.py \
    --features_file data/features.pkl \
    --captions_file data/flickr30k/captions.txt \
    --epochs 30 \
    --batch_size 64 \
    --learning_rate 0.001
```

### 4. Evaluate the Model
```python
python src/evaluate.py \
    --encoder_path models/encoder_best.pth \
    --decoder_path models/decoder_best.pth \
    --vocab_path data/vocabulary.pkl
```

## Project Structure
```
flickr30k-image-captioning/
│
├── app/                    # Streamlit web application
│   └── app.py
│
├── data/                   # Dataset and preprocessed data
│   ├── vocabulary.pkl
│   └── flickr30k_features.pkl
│
├── models/                 # Trained model weights
│   ├── encoder_best.pth
│   └── decoder_best.pth
│
├── notebooks/              # Jupyter notebooks for experiments
│   └── flickr30k_complete.ipynb
│
├── results/                # Training results and visualizations
│   ├── training_curves.png
│   ├── loss_curves.png
│   └── ...
│
├── src/                    # Source code
│   ├── models.py          # Model architectures
│   ├── dataset.py         # Dataset classes
│   ├── train.py           # Training script
│   ├── evaluate.py        # Evaluation script
│   └── utils.py           # Utility functions
│
└── requirements.txt        # Python dependencies
```

## Dataset

**Flickr30k Dataset**
- **Images**: 31,783 images
- **Captions**: 5 captions per image (158,915 total)
- **Vocabulary**: ~8,000 unique words (min frequency: 5)
- **Split**: 80% training, 20% validation

## Model Training Details

### Hyperparameters
```python
{
    "num_epochs": 30,
    "batch_size": 64,
    "learning_rate": 0.001,
    "weight_decay": 1e-5,
    "encoder_hidden_size": 512,
    "decoder_hidden_size": 512,
    "embed_size": 256,
    "attention_dim": 256,
    "dropout": 0.5,
    "max_grad_norm": 5.0
}
```

### Training Schedule

- **Optimizer**: Adam
- **Loss Function**: Cross-Entropy Loss
- **Learning Rate Scheduler**: ReduceLROnPlateau (factor=0.5, patience=3)
- **Early Stopping**: Patience=5, min_delta=0.001
- **Gradient Clipping**: Max norm=5.0

## Results

### Sample Captions

| Image | Ground Truth | Generated (Beam Search) |
|-------|--------------|-------------------------|
| ![img1] | "A dog running through a field" | "A brown dog runs through the grass" |
| ![img2] | "Children playing in a park" | "Two children are playing on a playground" |

### Evaluation Metrics

**BLEU Scores (Corpus | Average):**
- BLEU-1: 0.6475 | 0.6327
- BLEU-2: 0.4375 | 0.4140
- BLEU-3: 0.2998 | 0.2688
- BLEU-4: 0.2013 | 0.1765

**Token-Level Metrics (Precision | Recall | F1):**
- Unigram: 0.5247 | 0.4945 | 0.4968
- Bigram: 0.2327 | 0.2215 | 0.2189
- Trigram: 0.1215 | 0.1146 | 0.1131

**Total Images Evaluated:** 6357

## 🐳 Docker Deployment
```bash
# Build Docker image
docker build -t caption-generator .

# Run container
docker run -p 8501:8501 caption-generator
```

## ☁️ Cloud Deployment

### Streamlit Cloud

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repository and deploy

### Hugging Face Spaces
```bash
# Create a new Space on Hugging Face
# Upload files and set to Streamlit runtime
```

##  Technical Details

### Attention Mechanism

The model uses Bahdanau (additive) attention:
```
score(h_t, h_s) = v^T tanh(W_1 h_t + W_2 h_s)
α_t = softmax(score(h_t, h_s))
context_t = Σ α_t * h_s
```

### Caption Generation Methods

1. **Greedy Search**: Selects the most probable word at each step
2. **Beam Search**: Maintains top-k hypotheses (k=5 by default)

##  Technologies Used

- **Deep Learning**: PyTorch, TorchVision
- **Computer Vision**: ResNet-50, PIL
- **NLP**: NLTK, Custom Vocabulary
- **Web Framework**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Evaluation**: BLEU, Custom Metrics

##  References

1. [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://arxiv.org/abs/1502.03044)
2. [Deep Visual-Semantic Alignments for Generating Image Descriptions](https://arxiv.org/abs/1412.2306)
3. [Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request



## 👨‍💻 Author

**Your Name**
- Email: 6240houd@gmail.com

## 🙏 Acknowledgments

- Flickr30k dataset creators
- PyTorch team for excellent documentation
- Streamlit for the amazing framework
- The open-source community

## 📞 Contact

For questions or feedback, please open an issue or contact me directly.

---

**⭐ If you find this project useful, please consider giving it a star!**