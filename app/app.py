#================================
# STREAMLIT APP - app.py
#================================
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import pickle
import numpy as np
from torchvision import models, transforms
import torch.nn.functional as F

# Page config
st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="📸",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2E86DE;
        text-align: center;
        margin-bottom: 2rem;
    }
    .caption-box {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📸 Image Caption Generator</h1>', unsafe_allow_html=True)
st.markdown("---")

# Model Classes (same as in your notebook)
class Attention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(Attention, self).__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, encoder_out, decoder_hidden):
        att1 = self.encoder_att(encoder_out)
        att2 = self.decoder_att(decoder_hidden)
        att = self.full_att(self.relu(att1 + att2)).squeeze(1)
        alpha = self.softmax(att.unsqueeze(1))
        attention_weighted_encoding = encoder_out * alpha
        return attention_weighted_encoding, alpha

class AttentionDecoder(nn.Module):
    def __init__(self, embed_size=256, hidden_size=512, vocab_size=None, 
                 num_layers=2, dropout=0.5, attention_dim=256):
        super(AttentionDecoder, self).__init__()
        
        if vocab_size is None:
            raise ValueError("vocab_size must be provided")
        
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.attention = Attention(hidden_size, hidden_size, attention_dim)
        self.lstm = nn.LSTM(
            input_size=embed_size + hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, features, captions, lengths):
        batch_size = features.size(0)
        embeddings = self.embedding(captions)
        embeddings = self.dropout(embeddings)
        
        h = features.unsqueeze(0).repeat(self.num_layers, 1, 1)
        c = torch.zeros_like(h).to(features.device)
        
        outputs = []
        for t in range(captions.size(1)):
            current_hidden = h[-1]
            context, alpha = self.attention(features, current_hidden)
            lstm_input = torch.cat([embeddings[:, t:t+1, :], context.unsqueeze(1)], dim=2)
            lstm_out, (h, c) = self.lstm(lstm_input, (h, c))
            lstm_out = self.layer_norm(lstm_out)
            output = self.linear(lstm_out)
            outputs.append(output)
        
        outputs = torch.cat(outputs, dim=1)
        return outputs

class Encoder(nn.Module):
    def __init__(self, feature_size=2048, hidden_size=512, dropout=0.5):
        super(Encoder, self).__init__()
        self.feature_size = feature_size
        self.hidden_size = hidden_size
        
        self.linear = nn.Linear(feature_size, hidden_size)
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, features):
        out = self.linear(features)
        out = self.batch_norm(out)
        out = self.relu(out)
        out = self.dropout(out)
        return out

class Vocabulary:
    def __init__(self, word2idx, idx2word):
        self.word2idx = word2idx
        self.idx2word = idx2word
        self.PAD_TOKEN = word2idx['<pad>']
        self.START_TOKEN = word2idx['<start>']
        self.END_TOKEN = word2idx['<end>']
        self.UNK_TOKEN = word2idx['<unk>']
    
    def decode_caption(self, indices):
        words = [self.idx2word.get(idx, '<unk>') for idx in indices]
        caption = ' '.join(words)
        caption = caption.replace('<start>', '').replace('<end>', '').strip()
        return caption
    
    def __len__(self):
        return len(self.word2idx)

# Cache the models
@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load vocabulary
    with open('../data/vocabulary.pkl', 'rb') as f:
        vocab_data = pickle.load(f)
    vocab = Vocabulary(vocab_data['word2idx'], vocab_data['idx2word'])
    
    # Load feature extractor
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    
    # Load encoder and decoder
    encoder = Encoder(feature_size=2048, hidden_size=512, dropout=0.5).to(device)
    decoder = AttentionDecoder(embed_size=256, hidden_size=512, vocab_size=len(vocab), 
                               num_layers=2, dropout=0.6, attention_dim=256).to(device)
    
    encoder.load_state_dict(torch.load('../models/encoder_best.pth', map_location=device))
    decoder.load_state_dict(torch.load('../models/decoder_best.pth', map_location=device))
    
    encoder.eval()
    decoder.eval()
    
    return encoder, decoder, vocab, feature_extractor, device

# Image preprocessing
def preprocess_image(image, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor

# Extract features
def extract_features(image_tensor, feature_extractor):
    with torch.no_grad():
        features = feature_extractor(image_tensor)
        features = features.view(features.size(0), -1)
    return features

# Generate caption (Greedy)
def generate_caption_greedy(encoder, decoder, image_feature, vocabulary, max_length=20, device='cuda'):
    encoder.eval()
    decoder.eval()
    
    with torch.no_grad():
        image_feature = image_feature.to(device)
        features = encoder(image_feature)
        
        current_word_idx = vocabulary.START_TOKEN
        caption_indices = [current_word_idx]
        
        num_layers = decoder.num_layers
        h = features.unsqueeze(0).repeat(num_layers, 1, 1)
        c = torch.zeros_like(h).to(device)
        
        for _ in range(max_length):
            current_word = torch.LongTensor([current_word_idx]).to(device)
            embeddings = decoder.embedding(current_word)
            
            current_hidden = h[-1]
            context, alpha = decoder.attention(features, current_hidden)
            
            lstm_input = torch.cat([embeddings.unsqueeze(1), context.unsqueeze(1)], dim=2)
            lstm_out, (h, c) = decoder.lstm(lstm_input, (h, c))
            
            lstm_out = decoder.layer_norm(lstm_out.squeeze(1))
            outputs = decoder.linear(lstm_out)
            
            predicted_idx = outputs.argmax(dim=1).item()
            caption_indices.append(predicted_idx)
            current_word_idx = predicted_idx
            
            if predicted_idx == vocabulary.END_TOKEN:
                break
        
        generated_caption = vocabulary.decode_caption(caption_indices)
    
    return generated_caption

# Generate caption (Beam Search)
def generate_caption_beam_search(encoder, decoder, image_feature, vocabulary, beam_width=5, max_length=20, device='cuda'):
    encoder.eval()
    decoder.eval()
    
    with torch.no_grad():
        image_feature = image_feature.to(device)
        features = encoder(image_feature)
        
        start_token = vocabulary.START_TOKEN
        num_layers = decoder.num_layers
        h = features.unsqueeze(0).repeat(num_layers, 1, 1)
        c = torch.zeros_like(h).to(device)
        
        beam = [([start_token], 0.0, h, c)]
        completed_hypotheses = []
        
        for step in range(max_length):
            all_candidates = []
            
            for seq, score, h_state, c_state in beam:
                last_word_idx = seq[-1]
                
                if last_word_idx == vocabulary.END_TOKEN:
                    completed_hypotheses.append((seq, score))
                    continue
                
                current_word = torch.LongTensor([last_word_idx]).to(device)
                embeddings = decoder.embedding(current_word)
                
                current_hidden = h_state[-1]
                context, alpha = decoder.attention(features, current_hidden)
                
                lstm_input = torch.cat([embeddings.unsqueeze(1), context.unsqueeze(1)], dim=2)
                lstm_out, (new_h, new_c) = decoder.lstm(lstm_input, (h_state, c_state))
                
                lstm_out = decoder.layer_norm(lstm_out.squeeze(1))
                outputs = decoder.linear(lstm_out)
                log_probs = F.log_softmax(outputs, dim=1)
                
                top_log_probs, top_indices = log_probs.topk(beam_width, dim=1)
                
                for i in range(beam_width):
                    word_idx = top_indices[0, i].item()
                    word_log_prob = top_log_probs[0, i].item()
                    
                    new_seq = seq + [word_idx]
                    new_score = score + word_log_prob
                    
                    all_candidates.append((new_seq, new_score, new_h, new_c))
            
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beam = all_candidates[:beam_width]
            
            if len(beam) == 0:
                break
        
        for seq, score, _, _ in beam:
            completed_hypotheses.append((seq, score))
        
        if len(completed_hypotheses) == 0:
            best_seq = beam[0][0] if beam else [start_token, vocabulary.END_TOKEN]
        else:
            completed_hypotheses.sort(key=lambda x: x[1] / len(x[0]), reverse=True)
            best_seq = completed_hypotheses[0][0]
        
        generated_caption = vocabulary.decode_caption(best_seq)
    
    return generated_caption

# Main app
def main():
    # Load models
    with st.spinner('Loading models... This may take a moment.'):
        encoder, decoder, vocab, feature_extractor, device = load_models()
    
    st.success('✅ Models loaded successfully!')
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    method = st.sidebar.radio(
        "Caption Generation Method:",
        ["Greedy Search", "Beam Search", "Both"]
    )
    
    if method in ["Beam Search", "Both"]:
        beam_width = st.sidebar.slider("Beam Width:", 3, 10, 5)
    
    max_length = st.sidebar.slider("Max Caption Length:", 10, 30, 20)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Info")
    st.sidebar.info(f"Vocabulary Size: {len(vocab):,} words")
    st.sidebar.info(f"Device: {device}")
    
    # File uploader
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            help="Upload an image to generate a caption"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='Uploaded Image', use_container_width=True)
    
    with col2:
        if uploaded_file is not None:
            if st.button("🚀 Generate Caption", type="primary", use_container_width=True):
                with st.spinner('Generating caption...'):
                    # Preprocess and extract features
                    image_tensor = preprocess_image(image, device)
                    features = extract_features(image_tensor, feature_extractor)
                    
                    # Generate captions
                    if method == "Greedy Search":
                        caption = generate_caption_greedy(
                            encoder, decoder, features, vocab, max_length, device
                        )
                        st.markdown('<div class="caption-box">', unsafe_allow_html=True)
                        st.markdown("### 🎯 Greedy Search Caption:")
                        st.markdown(f"**{caption}**")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    elif method == "Beam Search":
                        caption = generate_caption_beam_search(
                            encoder, decoder, features, vocab, beam_width, max_length, device
                        )
                        st.markdown('<div class="caption-box">', unsafe_allow_html=True)
                        st.markdown("### 🔍 Beam Search Caption:")
                        st.markdown(f"**{caption}**")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    else:  # Both
                        greedy_caption = generate_caption_greedy(
                            encoder, decoder, features, vocab, max_length, device
                        )
                        beam_caption = generate_caption_beam_search(
                            encoder, decoder, features, vocab, beam_width, max_length, device
                        )
                        
                        st.markdown('<div class="caption-box">', unsafe_allow_html=True)
                        st.markdown("### 🎯 Greedy Search:")
                        st.markdown(f"**{greedy_caption}**")
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        st.markdown('<div class="caption-box">', unsafe_allow_html=True)
                        st.markdown("### 🔍 Beam Search:")
                        st.markdown(f"**{beam_caption}**")
                        st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>Image Caption Generator | "
        "Built with PyTorch & Streamlit</p>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()