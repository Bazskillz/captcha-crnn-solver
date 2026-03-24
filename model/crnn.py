#!/usr/bin/env python3
"""
CRNN Model for Captcha Recognition
Architecture: CNN (feature extraction) + BiLSTM (sequence modeling) + CTC Loss
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
import random
import argparse
import matplotlib.pyplot as plt

# Configuration
IMG_HEIGHT = 62
IMG_WIDTH = 167
NUM_CLASSES = 11  # 0-9 digits + blank for CTC
MAX_LABEL_LENGTH = 4
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Character mapping
CHARS = '0123456789'
CHAR_TO_IDX = {char: idx + 1 for idx, char in enumerate(CHARS)}  # 0 reserved for CTC blank
IDX_TO_CHAR = {idx + 1: char for idx, char in enumerate(CHARS)}
IDX_TO_CHAR[0] = ''  # blank


class CaptchaDataset(Dataset):
    """Dataset for loading captcha images."""

    def __init__(self, image_dir, transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform

        # Get all png files and extract labels from filenames
        self.samples = []
        for img_path in self.image_dir.glob('*.png'):
            # Extract label from filename (e.g., '0008.png' -> '0008')
            label = img_path.stem.split('_')[0]  # Handle files like '0008_1.png'
            if label.isdigit() and len(label) == 4:
                self.samples.append((img_path, label))

        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert('L')  # Convert to grayscale

        if self.transform:
            image = self.transform(image)

        # Encode label
        encoded_label = [CHAR_TO_IDX[c] for c in label]

        return image, torch.tensor(encoded_label, dtype=torch.long), len(label)


class CRNN(nn.Module):
    """
    CRNN Architecture:
    - CNN for feature extraction
    - BiLSTM for sequence modeling
    - Linear layer for character classification
    """

    def __init__(self, img_height, num_classes, hidden_size=256):
        super(CRNN, self).__init__()

        # CNN layers for feature extraction
        self.cnn = nn.Sequential(
            # Conv block 1
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 62x167 -> 31x83

            # Conv block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 31x83 -> 15x41

            # Conv block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Conv block 4
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 15x41 -> 7x41

            # Conv block 5
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # Conv block 6
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 7x41 -> 3x41

            # Conv block 7
            nn.Conv2d(512, 512, kernel_size=2, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),  # 3x41 -> 2x40
        )

        # Calculate the height after CNN
        # After all pooling: height goes 62 -> 31 -> 15 -> 7 -> 3 -> 2
        self.cnn_output_height = 2
        self.rnn_input_size = 512 * self.cnn_output_height

        # BiLSTM layers (dropout disabled due to ROCm/MIOpen GCC 15 compatibility issue)
        self.rnn = nn.LSTM(
            input_size=self.rnn_input_size,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0
        )

        # Use separate dropout layer instead
        self.rnn_dropout = nn.Dropout(0.2)

        # Output layer
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # CNN feature extraction
        # x: (batch, 1, height, width)
        conv_out = self.cnn(x)

        # Reshape for RNN: (batch, channels, height, width) -> (batch, width, channels*height)
        batch, channels, height, width = conv_out.size()
        conv_out = conv_out.permute(0, 3, 1, 2)  # (batch, width, channels, height)
        conv_out = conv_out.reshape(batch, width, channels * height)

        # RNN sequence modeling
        rnn_out, _ = self.rnn(conv_out)
        rnn_out = self.rnn_dropout(rnn_out)

        # Output projection
        output = self.fc(rnn_out)

        # Log softmax for CTC loss (requires log probabilities)
        output = output.log_softmax(dim=2)

        # Permute for CTC: (batch, seq, classes) -> (seq, batch, classes)
        output = output.permute(1, 0, 2)

        return output


def collate_fn(batch):
    """Custom collate function for variable length targets."""
    images, labels, label_lengths = zip(*batch)

    images = torch.stack(images, dim=0)

    # Flatten all labels into one tensor
    labels = torch.cat(labels)
    label_lengths = torch.tensor(label_lengths, dtype=torch.long)

    return images, labels, label_lengths


def decode_predictions(output, blank=0):
    """
    Decode CTC output using greedy decoding.

    Args:
        output: (seq_len, batch, num_classes) - log probabilities
        blank: index of CTC blank token

    Returns:
        List of decoded strings
    """
    # Get most likely character at each timestep
    _, max_indices = output.max(dim=2)  # (seq_len, batch)
    max_indices = max_indices.permute(1, 0)  # (batch, seq_len)

    decoded = []
    for sequence in max_indices:
        chars = []
        prev_char = blank
        for idx in sequence:
            idx = idx.item()
            # Skip blanks and repeated characters
            if idx != blank and idx != prev_char:
                chars.append(IDX_TO_CHAR.get(idx, ''))
            prev_char = idx
        decoded.append(''.join(chars))

    return decoded


def train_model(model, train_loader, val_loader, epochs, device):
    """Train the CRNN model."""
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_accuracy = 0.0

    # Track training history
    history = {
        'loss': [],
        'val_accuracy': [],
        'lr': []
    }

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch_idx, (images, labels, label_lengths) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)

            optimizer.zero_grad()

            # Forward pass
            output = model(images)  # (seq_len, batch, num_classes)

            # Input lengths for CTC (all sequences have same length after CNN)
            input_lengths = torch.full(
                (images.size(0),),
                output.size(0),
                dtype=torch.long,
                device=device
            )

            # Compute CTC loss
            loss = criterion(output, labels, input_lengths, label_lengths)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)

            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Validation
        val_accuracy = evaluate_model(model, val_loader, device)

        scheduler.step(avg_loss)

        # Record history
        current_lr = optimizer.param_groups[0]['lr']
        history['loss'].append(avg_loss)
        history['val_accuracy'].append(val_accuracy)
        history['lr'].append(current_lr)

        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Accuracy: {val_accuracy:.2%} - LR: {current_lr:.6f}")

        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_captcha_crnn.pth')
            print(f"  -> New best model saved! Accuracy: {best_accuracy:.2%}")

    return model, history


def plot_training_history(history, save_path='training_history.png'):
    """Plot training metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history['loss']) + 1)

    # Plot loss
    axes[0].plot(epochs, history['loss'], 'b-', linewidth=2)
    axes[0].set_title('Training Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('CTC Loss')
    axes[0].grid(True, alpha=0.3)

    # Plot validation accuracy
    axes[1].plot(epochs, [acc * 100 for acc in history['val_accuracy']], 'g-', linewidth=2)
    axes[1].set_title('Validation Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].grid(True, alpha=0.3)

    # Plot learning rate
    axes[2].plot(epochs, history['lr'], 'r-', linewidth=2)
    axes[2].set_title('Learning Rate', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('LR')
    axes[2].set_yscale('log')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nTraining history saved to {save_path}")


def evaluate_model(model, data_loader, device):
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels, label_lengths in data_loader:
            images = images.to(device)

            output = model(images)
            predictions = decode_predictions(output)

            # Reconstruct ground truth labels
            labels_list = labels.tolist()
            offset = 0
            for i, length in enumerate(label_lengths):
                true_label = ''.join([IDX_TO_CHAR[idx] for idx in labels_list[offset:offset+length]])
                offset += length

                if predictions[i] == true_label:
                    correct += 1
                total += 1

    return correct / total if total > 0 else 0


def predict_captcha(model, image_path, device, transform):
    """Predict captcha text from an image."""
    model.eval()

    image = Image.open(image_path).convert('L')
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        prediction = decode_predictions(output)[0]

    return prediction


def main():
    parser = argparse.ArgumentParser(description='CRNN Captcha Recognition')
    parser.add_argument('--cpu', action='store_true', help='Force CPU mode')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help=f'Number of epochs (default: {EPOCHS})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help=f'Batch size (default: {BATCH_SIZE})')
    args = parser.parse_args()

    # Set device
    if args.cpu:
        device = torch.device('cpu')
    else:
        device = DEVICE

    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Load dataset
    script_dir = Path(__file__).parent
    dataset = CaptchaDataset(script_dir, transform=transform)

    # Split into train/val sets (80/20)
    total_samples = len(dataset)
    indices = list(range(total_samples))
    random.seed(42)
    random.shuffle(indices)

    split = int(0.8 * total_samples)
    train_indices = indices[:split]
    val_indices = indices[split:]

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=(device.type == 'cuda')
    )

    # Create model
    model = CRNN(IMG_HEIGHT, NUM_CLASSES).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    print("\nStarting training...")
    model, history = train_model(model, train_loader, val_loader, args.epochs, device)

    # Plot training history
    plot_training_history(history)

    # Final evaluation
    print("\nFinal Evaluation:")
    final_accuracy = evaluate_model(model, val_loader, device)
    print(f"Validation Accuracy: {final_accuracy:.2%}")

    # Test predictions on a few samples
    print("\nSample Predictions:")
    model.load_state_dict(torch.load('best_captcha_crnn.pth', weights_only=True))

    for i in range(min(5, len(val_indices))):
        img_path, true_label = dataset.samples[val_indices[i]]
        prediction = predict_captcha(model, img_path, device, transform)
        status = "✓" if prediction == true_label else "✗"
        print(f"  {img_path.name}: True={true_label}, Pred={prediction} {status}")


if __name__ == '__main__':
    main()
