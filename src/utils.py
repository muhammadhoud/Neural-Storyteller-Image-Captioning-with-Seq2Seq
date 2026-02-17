"""
Utility functions for image captioning.

This module contains helper functions for caption generation,
vocabulary handling, and other common operations.
"""

import torch
import torch.nn.functional as F
import pickle
import re
from torchvision import transforms
from PIL import Image


def preprocess_caption(caption):
    """
    Preprocess a caption by lowercasing and cleaning.
    
    Args:
        caption (str): Raw caption text
        
    Returns:
        list: List of tokens
    """
    caption = caption.lower()
    caption = re.sub(r'[^\w\s.]', '', caption)
    caption = '<start> ' + caption + ' <end>'
    tokens = caption.split()
    return tokens


def load_vocabulary(vocab_path):
    """
    Load vocabulary from a pickle file.
    
    Args:
        vocab_path (str): Path to vocabulary pickle file
        
    Returns:
        Vocabulary: Vocabulary object
    """
    from .dataset import Vocabulary
    
    with open(vocab_path, 'rb') as f:
        vocab_data = pickle.load(f)
    
    vocab = Vocabulary(
        captions=None,
        word2idx=vocab_data['word2idx'],
        idx2word=vocab_data['idx2word']
    )
    
    return vocab


def save_vocabulary(vocab, save_path):
    """
    Save vocabulary to a pickle file.
    
    Args:
        vocab (Vocabulary): Vocabulary object
        save_path (str): Path to save vocabulary
    """
    vocab_data = {
        'word2idx': vocab.word2idx,
        'idx2word': vocab.idx2word
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(vocab_data, f)
    
    print(f"Vocabulary saved to {save_path}")


def preprocess_image(image, device='cuda'):
    """
    Preprocess an image for the model.
    
    Args:
        image (PIL.Image): Input image
        device (str): Device to load image on
        
    Returns:
        torch.Tensor: Preprocessed image tensor
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor


def generate_caption_greedy(encoder, decoder, image_feature, vocabulary, 
                           max_length=20, device='cuda'):
    """
    Generate caption using greedy search.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        image_feature (torch.Tensor): Image features
        vocabulary (Vocabulary): Vocabulary object
        max_length (int): Maximum caption length
        device (str): Device
        
    Returns:
        str: Generated caption
    """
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


def generate_caption_beam_search(encoder, decoder, image_feature, vocabulary, 
                                 beam_width=5, max_length=20, device='cuda'):
    """
    Generate caption using beam search.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        image_feature (torch.Tensor): Image features
        vocabulary (Vocabulary): Vocabulary object
        beam_width (int): Beam width
        max_length (int): Maximum caption length
        device (str): Device
        
    Returns:
        str: Generated caption
    """
    encoder.eval()
    decoder.eval()
    
    with torch.no_grad():
        image_feature = image_feature.to(device)
        features = encoder(image_feature)
        
        start_token = vocabulary.START_TOKEN
        num_layers = decoder.num_layers
        h = features.unsqueeze(0).repeat(num_layers, 1, 1)
        c = torch.zeros_like(h).to(device)
        
        # Initialize beam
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
            
            # Select top beam_width candidates
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beam = all_candidates[:beam_width]
            
            if len(beam) == 0:
                break
        
        # Add remaining beam hypotheses
        for seq, score, _, _ in beam:
            completed_hypotheses.append((seq, score))
        
        # Select best hypothesis
        if len(completed_hypotheses) == 0:
            best_seq = beam[0][0] if beam else [start_token, vocabulary.END_TOKEN]
        else:
            # Normalize by length
            completed_hypotheses.sort(key=lambda x: x[1] / len(x[0]), reverse=True)
            best_seq = completed_hypotheses[0][0]
        
        generated_caption = vocabulary.decode_caption(best_seq)
    
    return generated_caption


def count_parameters(model):
    """
    Count trainable parameters in a model.
    
    Args:
        model (nn.Module): PyTorch model
        
    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(encoder, decoder, optimizer, epoch, loss, save_path):
    """
    Save model checkpoint.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        optimizer (Optimizer): Optimizer
        epoch (int): Current epoch
        loss (float): Current loss
        save_path (str): Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'encoder_state_dict': encoder.state_dict(),
        'decoder_state_dict': decoder.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


def load_checkpoint(encoder, decoder, optimizer, checkpoint_path, device='cuda'):
    """
    Load model checkpoint.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        optimizer (Optimizer): Optimizer
        checkpoint_path (str): Path to checkpoint
        device (str): Device to load on
        
    Returns:
        tuple: (epoch, loss)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    decoder.load_state_dict(checkpoint['decoder_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"  Epoch: {epoch}, Loss: {loss:.4f}")
    
    return epoch, loss


if __name__ == "__main__":
    print("This is a utility module. Import functions as needed.")