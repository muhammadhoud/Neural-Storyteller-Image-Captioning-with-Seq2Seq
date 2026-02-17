"""
Dataset and vocabulary classes for image captioning.

This module contains the dataset class for loading image-caption pairs
and the vocabulary class for handling text tokenization.
"""

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import re
from collections import Counter


def preprocess_caption(caption):
    """
    Preprocess a caption by lowercasing and adding start/end tokens.
    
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


class Vocabulary:
    """
    Vocabulary class for managing word-to-index mappings.
    
    Args:
        captions (list): List of caption strings
        min_freq (int): Minimum frequency for a word to be included (default: 5)
    """
    
    PAD_TOKEN = 0
    START_TOKEN = 1
    END_TOKEN = 2
    UNK_TOKEN = 3
    
    def __init__(self, captions=None, min_freq=5, word2idx=None, idx2word=None):
        if word2idx is not None and idx2word is not None:
            # Load from existing mappings
            self.word2idx = word2idx
            self.idx2word = idx2word
        elif captions is not None:
            # Build vocabulary from captions
            self._build_vocabulary(captions, min_freq)
        else:
            raise ValueError("Either provide captions or both word2idx and idx2word")
    
    def _build_vocabulary(self, captions, min_freq):
        """Build vocabulary from captions."""
        # Ensure all captions are strings
        captions = [str(c) for c in captions if pd.notna(c)]
        
        # Tokenize all captions and count frequencies
        all_tokens = []
        for caption in captions:
            tokens = preprocess_caption(caption)
            all_tokens.extend(tokens)
        
        word_freq = Counter(all_tokens)
        
        # Initialize vocabulary with special tokens
        self.word2idx = {
            '<pad>': self.PAD_TOKEN,
            '<start>': self.START_TOKEN,
            '<end>': self.END_TOKEN,
            '<unk>': self.UNK_TOKEN
        }
        
        self.idx2word = {
            self.PAD_TOKEN: '<pad>',
            self.START_TOKEN: '<start>',
            self.END_TOKEN: '<end>',
            self.UNK_TOKEN: '<unk>'
        }
        
        # Add words that meet minimum frequency threshold
        idx = 4
        for word, freq in word_freq.items():
            if freq >= min_freq and word not in ['<start>', '<end>', '<pad>', '<unk>']:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        print(f"Vocabulary built: {len(self.word2idx)} words (min_freq={min_freq})")
    
    def encode_caption(self, caption):
        """
        Convert caption string to list of indices.
        
        Args:
            caption (str): Caption text
            
        Returns:
            list: List of token indices
        """
        tokens = preprocess_caption(caption)
        indices = [self.word2idx.get(token, self.UNK_TOKEN) for token in tokens]
        return indices
    
    def decode_caption(self, indices):
        """
        Convert list of indices to caption string.
        
        Args:
            indices (list): List of token indices
            
        Returns:
            str: Caption text
        """
        words = [self.idx2word.get(idx, '<unk>') for idx in indices]
        caption = ' '.join(words)
        caption = caption.replace('<start>', '').replace('<end>', '').strip()
        return caption
    
    def __len__(self):
        """Return vocabulary size."""
        return len(self.word2idx)


class CaptionDataset(Dataset):
    """
    PyTorch Dataset for image-caption pairs.
    
    Args:
        image_features_dict (dict): Dictionary mapping image names to features
        captions_df (pd.DataFrame): DataFrame with 'image' and 'caption' columns
        vocabulary (Vocabulary): Vocabulary object
        transform (callable, optional): Optional transform for image features
    """
    
    def __init__(self, image_features_dict, captions_df, vocabulary, transform=None):
        self.image_features_dict = image_features_dict
        self.vocabulary = vocabulary
        self.transform = transform
        
        # Filter valid data
        valid_data = []
        for idx in range(len(captions_df)):
            img_name = captions_df.iloc[idx]['image']
            caption = captions_df.iloc[idx]['caption']
            
            if img_name in self.image_features_dict and pd.notna(caption) and isinstance(caption, str):
                valid_data.append({
                    'image': img_name,
                    'caption': caption
                })
        
        self.captions_df = pd.DataFrame(valid_data).reset_index(drop=True)
        print(f"Dataset created: {len(self.captions_df):,} valid pairs")
    
    def __len__(self):
        """Return dataset size."""
        return len(self.captions_df)
    
    def __getitem__(self, idx):
        """
        Get a single item from the dataset.
        
        Args:
            idx (int): Index
            
        Returns:
            tuple: (image_feature, caption_tensor, caption_length)
        """
        img_name = self.captions_df.iloc[idx]['image']
        caption = self.captions_df.iloc[idx]['caption']
        
        # Get image features
        image_feature = self.image_features_dict[img_name]
        image_feature_tensor = torch.FloatTensor(image_feature)
        
        if self.transform:
            image_feature_tensor = self.transform(image_feature_tensor)
        
        # Encode caption
        target_indices = self.vocabulary.encode_caption(caption)
        target_caption_tensor = torch.LongTensor(target_indices)
        caption_length = len(target_indices)
        
        return image_feature_tensor, target_caption_tensor, caption_length


def collate_fn(batch, pad_token=0):
    """
    Custom collate function for DataLoader to handle variable-length captions.
    
    Args:
        batch (list): List of (image_feature, caption, length) tuples
        pad_token (int): Padding token index (default: 0)
        
    Returns:
        tuple: (image_features_batch, padded_captions_batch, lengths_list)
    """
    # Sort by caption length (descending)
    batch.sort(key=lambda x: x[2], reverse=True)
    image_features, captions, lengths = zip(*batch)
    
    # Stack image features
    image_features_batch = torch.stack(image_features, dim=0)
    
    # Pad captions
    padded_captions_batch = pad_sequence(captions, batch_first=True, padding_value=pad_token)
    
    lengths_list = list(lengths)
    
    return image_features_batch, padded_captions_batch, lengths_list