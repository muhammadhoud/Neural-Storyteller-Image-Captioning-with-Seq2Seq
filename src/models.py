"""
Model architectures for image captioning.

This module contains the Encoder, Decoder, and Attention mechanism
implementations for the image caption generation task.
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """
    Encoder that transforms image features into a lower-dimensional space.
    
    Args:
        feature_size (int): Size of input image features (default: 2048 for ResNet-50)
        hidden_size (int): Size of hidden layer (default: 512)
        dropout (float): Dropout probability (default: 0.5)
    """
    
    def __init__(self, feature_size=2048, hidden_size=512, dropout=0.5):
        super(Encoder, self).__init__()
        
        self.feature_size = feature_size
        self.hidden_size = hidden_size
        
        self.linear = nn.Linear(feature_size, hidden_size)
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, features):
        """
        Forward pass of the encoder.
        
        Args:
            features (torch.Tensor): Image features of shape (batch_size, feature_size)
            
        Returns:
            torch.Tensor: Encoded features of shape (batch_size, hidden_size)
        """
        out = self.linear(features)
        out = self.batch_norm(out)
        out = self.relu(out)
        out = self.dropout(out)
        return out


class Attention(nn.Module):
    """
    Bahdanau (Additive) Attention mechanism.
    
    Args:
        encoder_dim (int): Dimension of encoder output
        decoder_dim (int): Dimension of decoder hidden state
        attention_dim (int): Dimension of attention layer
    """
    
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(Attention, self).__init__()
        
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, encoder_out, decoder_hidden):
        """
        Forward pass of the attention mechanism.
        
        Args:
            encoder_out (torch.Tensor): Encoder output of shape (batch_size, encoder_dim)
            decoder_hidden (torch.Tensor): Decoder hidden state of shape (batch_size, decoder_dim)
            
        Returns:
            tuple: (attention_weighted_encoding, alpha)
                - attention_weighted_encoding: Weighted encoder output (batch_size, encoder_dim)
                - alpha: Attention weights (batch_size, 1)
        """
        att1 = self.encoder_att(encoder_out)  # (batch_size, attention_dim)
        att2 = self.decoder_att(decoder_hidden)  # (batch_size, attention_dim)
        att = self.full_att(self.relu(att1 + att2)).squeeze(1)  # (batch_size)
        alpha = self.softmax(att.unsqueeze(1))  # (batch_size, 1)
        attention_weighted_encoding = encoder_out * alpha  # (batch_size, encoder_dim)
        
        return attention_weighted_encoding, alpha


class AttentionDecoder(nn.Module):
    """
    LSTM Decoder with Attention mechanism for caption generation.
    
    Args:
        embed_size (int): Size of word embeddings (default: 256)
        hidden_size (int): Size of LSTM hidden state (default: 512)
        vocab_size (int): Size of vocabulary
        num_layers (int): Number of LSTM layers (default: 2)
        dropout (float): Dropout probability (default: 0.5)
        attention_dim (int): Dimension of attention layer (default: 256)
    """
    
    def __init__(self, embed_size=256, hidden_size=512, vocab_size=None, 
                 num_layers=2, dropout=0.5, attention_dim=256):
        super(AttentionDecoder, self).__init__()
        
        if vocab_size is None:
            raise ValueError("vocab_size must be provided")
        
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        
        # Word embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # Attention mechanism
        self.attention = Attention(hidden_size, hidden_size, attention_dim)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=embed_size + hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Layer normalization and output layer
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights for embedding and linear layers."""
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.linear.bias.data.fill_(0)
        self.linear.weight.data.uniform_(-0.1, 0.1)
    
    def forward(self, features, captions, lengths):
        """
        Forward pass of the decoder during training.
        
        Args:
            features (torch.Tensor): Encoded image features of shape (batch_size, hidden_size)
            captions (torch.Tensor): Caption token indices of shape (batch_size, seq_len)
            lengths (list): List of caption lengths
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, seq_len, vocab_size)
        """
        batch_size = features.size(0)
        
        # Embed captions
        embeddings = self.embedding(captions)
        embeddings = self.dropout(embeddings)
        
        # Initialize LSTM hidden states
        h = features.unsqueeze(0).repeat(self.num_layers, 1, 1)
        c = torch.zeros_like(h).to(features.device)
        
        outputs = []
        
        # Process each time step
        for t in range(captions.size(1)):
            current_hidden = h[-1]
            context, alpha = self.attention(features, current_hidden)
            
            # Concatenate embedding and context
            lstm_input = torch.cat([embeddings[:, t:t+1, :], context.unsqueeze(1)], dim=2)
            lstm_out, (h, c) = self.lstm(lstm_input, (h, c))
            
            # Apply layer norm and linear projection
            lstm_out = self.layer_norm(lstm_out)
            output = self.linear(lstm_out)
            outputs.append(output)
        
        outputs = torch.cat(outputs, dim=1)
        return outputs


# Model information
def get_model_info(encoder, decoder):
    """
    Get information about the model architecture.
    
    Args:
        encoder (Encoder): Encoder model
        decoder (AttentionDecoder): Decoder model
        
    Returns:
        dict: Dictionary containing model information
    """
    encoder_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    decoder_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    total_params = encoder_params + decoder_params
    
    return {
        'encoder_parameters': encoder_params,
        'decoder_parameters': decoder_params,
        'total_parameters': total_params,
        'encoder_config': {
            'feature_size': encoder.feature_size,
            'hidden_size': encoder.hidden_size,
        },
        'decoder_config': {
            'embed_size': decoder.embed_size,
            'hidden_size': decoder.hidden_size,
            'vocab_size': decoder.vocab_size,
            'num_layers': decoder.num_layers,
        }
    }