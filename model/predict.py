"""
Standalone prediction script for captcha recognition.
Usage: python predict_captcha.py <image_path> [model_path]
"""

import sys
import torch
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms

# Import model from training script
from crnn import CRNN, decode_predictions, IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES, DEVICE


def load_model(model_path='best_captcha_crnn.pth'):
    """Load trained CRNN model."""
    model = CRNN(IMG_HEIGHT, NUM_CLASSES).to(DEVICE)

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model


def predict(model, image_path):
    """Predict captcha text from image."""
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    image = Image.open(image_path).convert('L')
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image)
        prediction = decode_predictions(output)[0]

    return prediction


def predict_batch(model, image_paths):
    """Predict captcha text for multiple images."""
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    images = []
    for path in image_paths:
        image = Image.open(path).convert('L')
        image = transform(image)
        images.append(image)

    batch = torch.stack(images).to(DEVICE)

    with torch.no_grad():
        output = model(batch)
        predictions = decode_predictions(output)

    return predictions


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_captcha.py <image_path> [model_path]")
        print("       python predict_captcha.py <image_dir> [model_path]  # for batch prediction")
        sys.exit(1)

    path = Path(sys.argv[1])
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'best_captcha_crnn.pth'

    print(f"Loading model from: {model_path}")
    model = load_model(model_path)

    if path.is_file():
        # Single image prediction
        prediction = predict(model, path)
        print(f"Predicted captcha: {prediction}")
    elif path.is_dir():
        # Batch prediction for directory
        image_paths = list(path.glob('*.png'))
        print(f"Found {len(image_paths)} images")

        for img_path in image_paths[:10]:  # Show first 10
            prediction = predict(model, img_path)
            true_label = img_path.stem.split('_')[0]
            status = "correct" if prediction == true_label else "wrong"
            print(f"  {img_path.name}: {prediction} ({status}, true: {true_label})")
    else:
        print(f"Error: {path} not found")
        sys.exit(1)


if __name__ == '__main__':
    main()
