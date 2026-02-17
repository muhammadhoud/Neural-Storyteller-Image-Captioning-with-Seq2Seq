"""
Training script for the image captioning model.

This module contains functions for training the encoder-decoder model
with proper logging, checkpointing, and early stopping.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import shutil
from datetime import datetime


class EarlyStopping:
    """
    Early stopping to stop training when validation loss doesn't improve.
    
    Args:
        patience (int): How many epochs to wait after last improvement (default: 5)
        min_delta (float): Minimum change to qualify as improvement (default: 0.001)
        verbose (bool): Whether to print messages (default: True)
    """
    
    def __init__(self, patience=5, min_delta=0.001, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        """
        Check if training should stop.
        
        Args:
            val_loss (float): Current validation loss
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'  Early stopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_epoch(encoder, decoder, train_loader, criterion, optimizer, device, max_grad_norm=5.0):
    """
    Train for one epoch.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        train_loader (DataLoader): Training data loader
        criterion (nn.Module): Loss function
        optimizer (Optimizer): Optimizer
        device (torch.device): Device to train on
        max_grad_norm (float): Maximum gradient norm for clipping
        
    Returns:
        float: Average training loss
    """
    encoder.train()
    decoder.train()
    
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc="Training")
    
    for images, captions, lengths in pbar:
        images = images.to(device)
        captions = captions.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        features = encoder(images)
        outputs = decoder(features, captions[:, :-1], [l-1 for l in lengths])
        
        # Calculate loss
        targets = captions[:, 1:]
        outputs = outputs.reshape(-1, outputs.shape[2])
        targets = targets.reshape(-1)
        
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(decoder.parameters()),
            max_grad_norm
        )
        
        # Update weights
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches


def validate_epoch(encoder, decoder, val_loader, criterion, device):
    """
    Validate for one epoch.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        val_loader (DataLoader): Validation data loader
        criterion (nn.Module): Loss function
        device (torch.device): Device to validate on
        
    Returns:
        float: Average validation loss
    """
    encoder.eval()
    decoder.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(val_loader, desc="Validation")
    
    with torch.no_grad():
        for images, captions, lengths in pbar:
            images = images.to(device)
            captions = captions.to(device)
            
            # Forward pass
            features = encoder(images)
            outputs = decoder(features, captions[:, :-1], [l-1 for l in lengths])
            
            # Calculate loss
            targets = captions[:, 1:]
            outputs = outputs.reshape(-1, outputs.shape[2])
            targets = targets.reshape(-1)
            
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches


def train_model(encoder, decoder, train_loader, val_loader, vocab, 
                num_epochs=30, learning_rate=0.001, weight_decay=1e-5,
                device='cuda', save_dir='models', patience=5):
    """
    Train the image captioning model.
    
    Args:
        encoder (nn.Module): Encoder model
        decoder (nn.Module): Decoder model
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        vocab (Vocabulary): Vocabulary object
        num_epochs (int): Number of training epochs
        learning_rate (float): Learning rate
        weight_decay (float): Weight decay
        device (str): Device to train on
        save_dir (str): Directory to save models
        patience (int): Early stopping patience
        
    Returns:
        dict: Training history
    """
    # Setup
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(device)
    decoder = decoder.to(device)
    
    # Optimizer and scheduler
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
    )
    
    # Loss and early stopping
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.PAD_TOKEN)
    early_stopping = EarlyStopping(patience=patience, min_delta=0.001, verbose=True)
    
    # Tracking
    history = {
        'train_losses': [],
        'val_losses': [],
        'learning_rates': []
    }
    best_val_loss = float('inf')
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Training: {num_epochs} epochs | LR: {learning_rate} | Device: {device}")
    print(f"Total parameters: {sum(p.numel() for p in params if p.requires_grad):,}")
    print("=" * 80)
    
    # Training loop
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(encoder, decoder, train_loader, criterion, optimizer, device)
        history['train_losses'].append(train_loss)
        
        # Validate
        val_loss = validate_epoch(encoder, decoder, val_loader, criterion, device)
        history['val_losses'].append(val_loss)
        
        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rates'].append(current_lr)
        
        print(f"\nEpoch {epoch+1}: Train={train_loss:.4f} | Val={val_loss:.4f} | LR={current_lr:.6f}")
        
        # Update learning rate
        old_lr = current_lr
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        if old_lr != new_lr:
            print(f"  LR reduced: {old_lr:.6f} → {new_lr:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            
            torch.save(encoder.state_dict(), os.path.join(save_dir, 'encoder_best.pth'))
            torch.save(decoder.state_dict(), os.path.join(save_dir, 'decoder_best.pth'))
            
            print(f"  ✅ Best model saved: {best_val_loss:.4f}")
        
        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"\n🛑 Early stopping triggered at epoch {epoch+1}")
            break
        
        print("-" * 80)
    
    print(f"\n✅ Training complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Total epochs: {len(history['train_losses'])}")
    
    return history


if __name__ == "__main__":
    print("This is a module. Import it in your training script.")