"""
Evaluation script for the image captioning model.

This module contains functions for evaluating model performance
using BLEU scores and other metrics.
"""

import torch
import nltk
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from tqdm import tqdm
import numpy as np
from collections import Counter

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


def calculate_bleu_scores(references_list, hypotheses_list):
    """
    Calculate BLEU scores for generated captions.
    
    Args:
        references_list (list): List of reference caption lists (each image has multiple references)
        hypotheses_list (list): List of generated captions
        
    Returns:
        dict: Dictionary containing BLEU-1, BLEU-2, BLEU-3, BLEU-4 scores
    """
    smoothing = SmoothingFunction().method1
    
    # Corpus-level BLEU scores
    corpus_bleu1 = corpus_bleu(references_list, hypotheses_list, 
                               weights=(1, 0, 0, 0), smoothing_function=smoothing)
    corpus_bleu2 = corpus_bleu(references_list, hypotheses_list, 
                               weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
    corpus_bleu3 = corpus_bleu(references_list, hypotheses_list, 
                               weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing)
    corpus_bleu4 = corpus_bleu(references_list, hypotheses_list, 
                               weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)
    
    # Sentence-level BLEU scores (averaged)
    sentence_bleu_scores = {1: [], 2: [], 3: [], 4: []}
    
    for refs, hyp in zip(references_list, hypotheses_list):
        sentence_bleu_scores[1].append(
            sentence_bleu(refs, hyp, weights=(1, 0, 0, 0), smoothing_function=smoothing)
        )
        sentence_bleu_scores[2].append(
            sentence_bleu(refs, hyp, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
        )
        sentence_bleu_scores[3].append(
            sentence_bleu(refs, hyp, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing)
        )
        sentence_bleu_scores[4].append(
            sentence_bleu(refs, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)
        )
    
    return {
        'corpus_bleu1': corpus_bleu1,
        'corpus_bleu2': corpus_bleu2,
        'corpus_bleu3': corpus_bleu3,
        'corpus_bleu4': corpus_bleu4,
        'avg_bleu1': np.mean(sentence_bleu_scores[1]),
        'avg_bleu2': np.mean(sentence_bleu_scores[2]),
        'avg_bleu3': np.mean(sentence_bleu_scores[3]),
        'avg_bleu4': np.mean(sentence_bleu_scores[4])
    }


def calculate_token_metrics(reference_tokens, predicted_tokens):
    """
    Calculate precision, recall, and F1 score for token overlap.
    
    Args:
        reference_tokens (list): Reference tokens
        predicted_tokens (list): Predicted tokens
        
    Returns:
        dict: Dictionary with precision, recall, F1, and overlap count
    """
    ref_counter = Counter(reference_tokens)
    pred_counter = Counter(predicted_tokens)
    overlap = sum((ref_counter & pred_counter).values())
    
    precision = overlap / len(predicted_tokens) if len(predicted_tokens) > 0 else 0.0
    recall = overlap / len(reference_tokens) if len(reference_tokens) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'overlap': overlap,
        'ref_length': len(reference_tokens),
        'pred_length': len(predicted_tokens)
    }


def get_ngrams(tokens, n):
    """
    Get n-grams from a list of tokens.
    
    Args:
        tokens (list): List of tokens
        n (int): N-gram size
        
    Returns:
        list: List of n-gram tuples
    """
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def calculate_ngram_metrics(reference_tokens, predicted_tokens, n):
    """
    Calculate n-gram precision, recall, and F1.
    
    Args:
        reference_tokens (list): Reference tokens
        predicted_tokens (list): Predicted tokens
        n (int): N-gram size
        
    Returns:
        dict: Dictionary with precision, recall, and F1
    """
    ref_ngrams = get_ngrams(reference_tokens, n)
    pred_ngrams = get_ngrams(predicted_tokens, n)
    
    if len(pred_ngrams) == 0 and len(ref_ngrams) == 0:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    
    ref_counter = Counter(ref_ngrams)
    pred_counter = Counter(pred_ngrams)
    overlap = sum((ref_counter & pred_counter).values())
    
    precision = overlap / len(pred_ngrams) if len(pred_ngrams) > 0 else 0.0
    recall = overlap / len(ref_ngrams) if len(ref_ngrams) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {'precision': precision, 'recall': recall, 'f1': f1}


def evaluate_model(encoder, decoder, val_loader, vocab, device, 
                   generate_caption_fn, max_length=20):
    """
    Evaluate model on validation set.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        val_loader (DataLoader): Validation data loader
        vocab (Vocabulary): Vocabulary object
        device (torch.device): Device
        generate_caption_fn (callable): Caption generation function
        max_length (int): Maximum caption length
        
    Returns:
        dict: Evaluation metrics
    """
    encoder.eval()
    decoder.eval()
    
    all_references = []
    all_hypotheses = []
    
    with torch.no_grad():
        for images, captions, lengths in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            
            batch_size = images.size(0)
            
            for i in range(batch_size):
                # Get reference captions (ground truth)
                ref_caption = vocab.decode_caption(captions[i].tolist())
                ref_tokens = ref_caption.lower().split()
                
                # Generate caption
                image_feature = images[i:i+1]
                features = encoder(image_feature)
                generated = generate_caption_fn(encoder, decoder, features, vocab, max_length, device)
                gen_tokens = generated.lower().split()
                
                all_references.append([ref_tokens])
                all_hypotheses.append(gen_tokens)
    
    # Calculate BLEU scores
    bleu_scores = calculate_bleu_scores(all_references, all_hypotheses)
    
    # Calculate token metrics
    token_metrics = []
    for refs, hyp in zip(all_references, all_hypotheses):
        metrics = calculate_token_metrics(refs[0], hyp)
        token_metrics.append(metrics)
    
    avg_precision = np.mean([m['precision'] for m in token_metrics])
    avg_recall = np.mean([m['recall'] for m in token_metrics])
    avg_f1 = np.mean([m['f1'] for m in token_metrics])
    
    results = {
        **bleu_scores,
        'token_precision': avg_precision,
        'token_recall': avg_recall,
        'token_f1': avg_f1,
        'num_samples': len(all_references)
    }
    
    return results


def print_evaluation_results(results):
    """
    Print evaluation results in a formatted way.
    
    Args:
        results (dict): Dictionary of evaluation metrics
    """
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    print("\nBLEU Scores:")
    print(f"  BLEU-1: Corpus={results['corpus_bleu1']:.4f} | Avg={results['avg_bleu1']:.4f}")
    print(f"  BLEU-2: Corpus={results['corpus_bleu2']:.4f} | Avg={results['avg_bleu2']:.4f}")
    print(f"  BLEU-3: Corpus={results['corpus_bleu3']:.4f} | Avg={results['avg_bleu3']:.4f}")
    print(f"  BLEU-4: Corpus={results['corpus_bleu4']:.4f} | Avg={results['avg_bleu4']:.4f}")
    
    print("\nToken Metrics:")
    print(f"  Precision: {results['token_precision']:.4f}")
    print(f"  Recall:    {results['token_recall']:.4f}")
    print(f"  F1-Score:  {results['token_f1']:.4f}")
    
    print(f"\nTotal samples evaluated: {results['num_samples']:,}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    print("This is a module. Import it in your evaluation script.")