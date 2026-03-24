#!/usr/bin/env python3
"""
Train a simple CNN to solve these specific captchas.
Uses data augmentation to expand the training set.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
import random
from PIL import Image
import torchvision.transforms as transforms


class CaptchaCNN(nn.Module):
    """Simple CNN for 4-digit captcha recognition."""

    def __init__(self):
        super().__init__()
        # Input: 1x80x180 (grayscale)
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 40x90
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 20x45
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 10x22
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),  # 4x8
        )

        # 4 separate digit classifiers
        self.digit1 = nn.Linear(256 * 4 * 8, 10)
        self.digit2 = nn.Linear(256 * 4 * 8, 10)
        self.digit3 = nn.Linear(256 * 4 * 8, 10)
        self.digit4 = nn.Linear(256 * 4 * 8, 10)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.digit1(x), self.digit2(x), self.digit3(x), self.digit4(x)


class CaptchaDataset(Dataset):
    """Dataset with data augmentation for captcha images."""

    def __init__(self, image_paths, augment=True, augment_factor=100):
        self.samples = []
        self.augment = augment

        for img_path in image_paths:
            # Extract 4-digit label (handle filenames like "1234_1.png")
            label = img_path.stem.split('_')[0]
            if len(label) != 4 or not label.isdigit():
                print(f"Skipping invalid filename: {img_path.name}")
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Failed to load: {img_path.name}")
                continue

            # Check if image needs cropping (full screenshot vs already cropped)
            h, w = img.shape[:2]
            if h > 100 and w > 350:
                # Full screenshot - crop to captcha region
                cropped = img[5:85, 150:330]
            else:
                # Already cropped captcha
                cropped = img

            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)

            # Resize to standard size (80x180)
            gray = cv2.resize(gray, (180, 80))

            # Add original
            self.samples.append((gray, label))

            # Add augmented versions
            if augment:
                for _ in range(augment_factor):
                    aug = self.augment_image(gray.copy())
                    self.samples.append((aug, label))

    def augment_image(self, img):
        """Apply random augmentations."""
        # Random brightness
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            img = np.clip(img * factor, 0, 255).astype(np.uint8)

        # Random noise
        if random.random() > 0.5:
            noise = np.random.normal(0, random.uniform(5, 15), img.shape)
            img = np.clip(img + noise, 0, 255).astype(np.uint8)

        # Random rotation (small)
        if random.random() > 0.5:
            angle = random.uniform(-5, 5)
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            img = cv2.warpAffine(img, M, (w, h), borderValue=255)

        # Random erosion/dilation
        if random.random() > 0.5:
            kernel = np.ones((2, 2), np.uint8)
            if random.random() > 0.5:
                img = cv2.erode(img, kernel, iterations=1)
            else:
                img = cv2.dilate(img, kernel, iterations=1)

        return img

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]

        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # Add channel dim

        # Convert label to 4 digit indices
        digits = [int(d) for d in label]
        return img, torch.tensor(digits)


def train_model(model, train_loader, epochs=50, lr=0.001, device='cuda'):
    """Train the model."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            d1, d2, d3, d4 = model(images)

            loss = (criterion(d1, labels[:, 0]) +
                    criterion(d2, labels[:, 1]) +
                    criterion(d3, labels[:, 2]) +
                    criterion(d4, labels[:, 3]))

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Calculate accuracy (all 4 digits must be correct)
            pred = torch.stack([d1.argmax(1), d2.argmax(1),
                                d3.argmax(1), d4.argmax(1)], dim=1)
            correct += (pred == labels).all(dim=1).sum().item()
            total += labels.size(0)

        scheduler.step()
        acc = 100 * correct / total

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.1f}%")

    return model


def predict(model, image_data, device='cuda'):
    """Predict the captcha digits."""
    model.eval()

    if isinstance(image_data, str):
        img = cv2.imread(image_data)
        # Crop if full screenshot (check both dimensions)
        h, w = img.shape[:2]
        if h > 100 and w > 350:
            img = img[5:85, 150:330]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif isinstance(image_data, bytes):
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    else:
        img = image_data
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Ensure correct size
    if img.shape != (80, 180):
        img = cv2.resize(img, (180, 80))

    # Normalize and convert to tensor
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        d1, d2, d3, d4 = model(img)

    digits = [str(d.argmax().item()) for d in [d1, d2, d3, d4]]
    return ''.join(digits)


def main():
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load training data from all sources
    image_paths = []

    # Example captcha screenshots
    example_dir = Path("Example captcha png screenshot")
    if example_dir.exists():
        image_paths.extend(example_dir.glob("*.png"))
        image_paths.extend(example_dir.glob("**/*.png"))

    # Successful captchas from link collector
    success_dir = Path("successful_captchas")
    if success_dir.exists():
        image_paths.extend(success_dir.glob("*.png"))

    image_paths = list(set(image_paths))  # Remove duplicates
    print(f"Found {len(image_paths)} training images")

    # Create dataset with heavy augmentation
    dataset = CaptchaDataset(image_paths, augment=True, augment_factor=200)
    print(f"Dataset size after augmentation: {len(dataset)}")

    # Create data loader
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    # Create and train model
    model = CaptchaCNN()
    model = train_model(model, train_loader, epochs=100, lr=0.001, device=device)

    # Save model
    torch.save(model.state_dict(), "captcha_model.pth")
    print("\nModel saved to captcha_model.pth")

    # Test on original images
    print("\nTesting on original images:")
    correct = 0
    total = 0
    model.eval()
    for img_path in sorted(image_paths):
        expected = img_path.stem.split('_')[0]  # Handle "1234_1.png" format
        if len(expected) != 4 or not expected.isdigit():
            continue
        total += 1
        predicted = predict(model, str(img_path), device)

        is_correct = predicted == expected
        if is_correct:
            correct += 1

        status = "✓" if is_correct else "✗"
        print(f"{status} {img_path.name}: expected={expected}, got={predicted}")

    print(f"\nFinal accuracy: {correct}/{total} ({100*correct/total:.1f}%)" if total > 0 else "No valid images")


if __name__ == "__main__":
    main()
