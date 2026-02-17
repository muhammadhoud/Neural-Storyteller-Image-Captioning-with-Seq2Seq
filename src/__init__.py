"""
Flickr30k Image Caption Generator - Source Package

This package contains the core functionality for the image captioning model,
including model architectures, dataset handling, training, and evaluation.
"""

__version__ = "1.0.0"
__author__ = "Muhammad Houd"
__email__ = "6240houd@gmail.com"

from .models import Encoder, AttentionDecoder, Attention
from .dataset import CaptionDataset, Vocabulary
from .utils import (
    generate_caption_greedy,
    generate_caption_beam_search,
    load_vocabulary,
    save_vocabulary,
    preprocess_caption
)

__all__ = [
    # Models
    "Encoder",
    "AttentionDecoder",
    "Attention",
    
    # Dataset
    "CaptionDataset",
    "Vocabulary",
    
    # Utils
    "generate_caption_greedy",
    "generate_caption_beam_search",
    "load_vocabulary",
    "save_vocabulary",
    "preprocess_caption",
]