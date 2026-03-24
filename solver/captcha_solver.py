#!/usr/bin/env python3
"""
Captcha solver using CRNN model or Ollama vision models.
"""

import cv2
import numpy as np
import base64
from pathlib import Path
from io import BytesIO

# CRNN model imports
import torch
from PIL import Image
import torchvision.transforms as transforms
import sys

# Add model directory to path
MODEL_DIR = Path(__file__).parent.parent / "model"
sys.path.insert(0, str(MODEL_DIR))

from crnn import CRNN, decode_predictions, IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES

# Global CRNN model cache
_crnn_model = None
_crnn_transform = None


def get_crnn_model():
    """Load and cache the CRNN model."""
    global _crnn_model, _crnn_transform

    if _crnn_model is None:
        model_path = MODEL_DIR / "best_captcha_crnn.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"CRNN model not found: {model_path}")

        # Force CPU - LSTM has issues with ROCm/MIOpen
        device = torch.device('cpu')
        _crnn_model = CRNN(IMG_HEIGHT, NUM_CLASSES).to(device)
        _crnn_model.load_state_dict(torch.load(model_path, map_location=device))
        _crnn_model.eval()

        _crnn_transform = transforms.Compose([
            transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        print(f"CRNN model loaded on {device}")

    return _crnn_model, _crnn_transform


def solve_captcha_crnn(image_data: bytes | np.ndarray | str) -> str:
    """
    Solve captcha using CRNN model.

    Args:
        image_data: Image as bytes, numpy array, or file path

    Returns:
        4-digit string with the captcha solution
    """
    model, transform = get_crnn_model()
    device = next(model.parameters()).device

    # Load image as PIL
    if isinstance(image_data, str):
        image = Image.open(image_data).convert('L')
    elif isinstance(image_data, bytes):
        image = Image.open(BytesIO(image_data)).convert('L')
    else:
        # numpy array (BGR from OpenCV)
        if len(image_data.shape) == 3:
            image_data = cv2.cvtColor(image_data, cv2.COLOR_BGR2GRAY)
        image = Image.fromarray(image_data)

    # Transform and predict
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        prediction = decode_predictions(output)[0]

    return prediction


def solve_captcha_ollama(image_data: bytes | np.ndarray | str, model: str = "minicpm-v") -> str:
    """
    Solve captcha using Ollama vision model.

    Args:
        image_data: Image as bytes, numpy array, or file path
        model: Ollama model to use (minicpm-v, llava:7b, etc.)

    Returns:
        4-digit string with the captcha solution
    """
    import ollama

    # Load image as bytes
    if isinstance(image_data, str):
        with open(image_data, 'rb') as f:
            img_bytes = f.read()
    elif isinstance(image_data, bytes):
        img_bytes = image_data
    else:
        _, encoded = cv2.imencode('.png', image_data)
        img_bytes = encoded.tobytes()

    img_b64 = base64.b64encode(img_bytes).decode('utf-8')

    try:
        response = ollama.chat(
            model=model,
            messages=[{
                'role': 'user',
                'content': 'What 4-digit number is shown in this captcha? Reply with only the digits.',
                'images': [img_b64]
            }]
        )
        result = response['message']['content'].strip()
        digits = ''.join(c for c in result if c.isdigit())
        return digits[:4] if len(digits) >= 4 else digits
    except Exception as e:
        print(f"Ollama error: {e}")
        return ""


def solve_captcha(image_data: bytes | np.ndarray | str, model: str = "crnn") -> str:
    """
    Solve captcha using specified method.

    Args:
        image_data: Image as bytes, numpy array, or file path
        model: "crnn" for CRNN model, or Ollama model name (minicpm-v, llava:7b, etc.)

    Returns:
        4-digit string with the captcha solution
    """
    if model == "crnn":
        return solve_captcha_crnn(image_data)
    else:
        return solve_captcha_ollama(image_data, model)


def solve_captcha_from_element(element, model: str = "crnn") -> str:
    """
    Solve captcha from a Selenium WebElement.

    Args:
        element: Selenium WebElement containing the captcha image
        model: "crnn" for CRNN model, or Ollama model name

    Returns:
        4-digit string with the captcha solution
    """
    png_bytes = element.screenshot_as_png
    return solve_captcha(png_bytes, model)


def test_on_examples(model: str = "crnn"):
    """Test the solver on example images."""
    example_dir = Path(__file__).parent.parent / "examples"

    if not example_dir.exists():
        print(f"Example directory not found: {example_dir}")
        return

    correct = 0
    total = 0

    # Test on main folder
    for img_path in sorted(example_dir.glob("*.png")):
        expected = img_path.stem.split('_')[0]
        if not expected.isdigit() or len(expected) != 4:
            continue

        result = solve_captcha(str(img_path), model)

        total += 1
        is_correct = result == expected
        if is_correct:
            correct += 1

        status = "✓" if is_correct else "✗"
        print(f"{status} {img_path.name}: expected={expected}, got={result}")

    print(f"\nAccuracy: {correct}/{total} ({100*correct/total:.1f}%)" if total > 0 else "No valid images")


if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "crnn"
    print(f"Using model: {model}")
    test_on_examples(model)
