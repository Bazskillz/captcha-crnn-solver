# Captcha CRNN Solver

A captcha solver that achieves **99.7% accuracy** on 4-digit numeric captchas using a CRNN (Convolutional Recurrent Neural Network) with CTC loss.

## The Approach

### Problem
I needed to solve 4-digit numeric captchas automatically. No labeled dataset existed for these specific captchas.

### Step 1: Bootstrap Labels with LLaMA Vision (~50% accuracy)

With no training data, I used **LLaMA Vision** (via Ollama) to generate initial labels. The vision model could read captchas with roughly **50% full-sequence accuracy** — not great, but enough to bootstrap a dataset.

By running the vision model against thousands of captchas and keeping only the ones where the solution was verified correct (the target site confirmed the answer), I built a labeled dataset of **~9,500 correctly-solved captcha images** where each filename is its ground truth label (e.g., `1234.png`).

### Step 2: Train a CRNN (99.7% accuracy)

With real labeled data in hand, I trained a purpose-built CRNN model:

- **CNN backbone** (7 conv blocks) extracts visual features from the captcha image
- **Bidirectional LSTM** (2 layers) models the left-to-right sequence of digits
- **CTC Loss** handles alignment between the image and the output sequence without needing character-level bounding boxes

The CRNN converged to **99.7% validation accuracy** on the held-out set — a massive improvement over the vision model's ~50%.

## Architecture

```
Input (1x62x167 grayscale)
    |
    v
[CNN Feature Extractor]
    Conv(64) -> Conv(128) -> Conv(256) -> Conv(256) -> Conv(512) -> Conv(512) -> Conv(512)
    Output: 512x2x40
    |
    v
[Reshape to sequence: 40 timesteps x 1024 features]
    |
    v
[BiLSTM: 2 layers, 256 hidden, bidirectional]
    Output: 40 x 512
    |
    v
[Linear -> LogSoftmax]
    Output: 40 x 11 (10 digits + CTC blank)
    |
    v
[CTC Greedy Decoding] -> "1234"
```

## Project Structure

```
captcha-crnn-solver/
├── model/
│   ├── crnn.py           # CRNN architecture + training script
│   ├── predict.py        # Standalone inference
│   └── visualize.py      # Grad-CAM & feature map visualization
├── solver/
│   └── captcha_solver.py # Unified API (CRNN + Ollama fallback)
├── extension/
│   ├── manifest.json     # Chrome extension manifest
│   ├── background.js     # Tab queue manager
│   └── content.js        # Auto-solve content script
├── legacy/
│   └── train_cnn.py      # Earlier CNN approach (no LSTM)
├── examples/             # Sample captcha images
└── requirements.txt
```

## Usage

### Training

Place labeled captcha images in the `model/` directory (filename = label, e.g., `1234.png`), then:

```bash
cd model
python crnn.py
```

Options:
```
--cpu           Force CPU training
--epochs N      Number of epochs (default: 100)
--batch-size N  Batch size (default: 32)
```

The best model is saved as `best_captcha_crnn.pth`.

### Inference

```python
from solver.captcha_solver import solve_captcha

# From file path
result = solve_captcha("captcha.png")

# From bytes
with open("captcha.png", "rb") as f:
    result = solve_captcha(f.read())

# From numpy array (OpenCV)
import cv2
img = cv2.imread("captcha.png")
result = solve_captcha(img)

# Using Ollama vision model as fallback
result = solve_captcha("captcha.png", model="minicpm-v")
```

### Prediction Script

```bash
# Single image
cd model
python predict.py ../examples/0001.png

# Directory of images
python predict.py ../examples/
```

### Visualization

Generate a multi-panel figure showing CNN feature maps, Grad-CAM heatmap, and CTC probability timeline:

```bash
cd model
python visualize.py ../examples/0001.png --output visualization.png
```

### Chrome Extension

The extension auto-solves captchas on configured websites by communicating with a local HTTP server on `localhost:8765`. It includes tab queuing to process one captcha at a time.

1. Update `extension/manifest.json` with your target site patterns
2. Update selectors in `extension/content.js` to match your target site's DOM
3. Load as unpacked extension in Chrome
4. Run a local server that accepts POST requests at `/solve` with base64 image data

## Model Details

| Parameter | Value |
|-----------|-------|
| Input size | 62 x 167 (grayscale) |
| Output | 4 digits (0-9) |
| CNN channels | 64 -> 128 -> 256 -> 512 |
| LSTM hidden | 256 (bidirectional) |
| LSTM layers | 2 |
| CTC timesteps | 40 |
| Total parameters | ~4.5M |
| Training data | ~9,500 labeled images |
| Train/val split | 80/20 |
| Optimizer | Adam (lr=0.001) |
| LR scheduler | ReduceLROnPlateau |
| Best accuracy | 99.7% |

## Evolution

1. **LLaMA Vision (Ollama)** — Used as a zero-shot captcha reader to bootstrap labeled training data. ~50% accuracy, but correct answers were verified and saved.
2. **Simple CNN** (`legacy/train_cnn.py`) — First trained model using 4 independent digit classifiers with heavy data augmentation. Decent but limited.
3. **CRNN + CTC** (`model/crnn.py`) — Final architecture. The BiLSTM + CTC approach handles the sequential nature of digits much better than independent classifiers, reaching 99.7% accuracy.

## Requirements

```bash
pip install -r requirements.txt
```

For AMD GPU (ROCm) support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.3
```

## License

MIT
