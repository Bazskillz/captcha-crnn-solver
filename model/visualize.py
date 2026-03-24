#!/usr/bin/env python3
"""
CRNN Model Visualization
Generates a multi-panel figure showing how the model arrives at its predictions:
  1. Original input image
  2. CNN feature maps from early and late layers
  3. Grad-CAM heatmap showing where the model looks for each digit
  4. CTC probability timeline across timesteps
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms

from crnn import (
    CRNN, IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES, DEVICE,
    IDX_TO_CHAR, CHARS, decode_predictions,
)


def load_model(model_path, device):
    model = CRNN(IMG_HEIGHT, NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def load_image(image_path, device):
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    img_pil = Image.open(image_path).convert('L')
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    return img_pil, img_tensor


def get_conv_block_outputs(model, img_tensor):
    """Run image through CNN and capture output after each ReLU (end of each conv block)."""
    # The conv blocks end at these Sequential indices (the ReLU of each block):
    # Block 1: 0=Conv, 1=BN, 2=ReLU, 3=MaxPool
    # Block 2: 4=Conv, 5=BN, 6=ReLU, 7=MaxPool
    # Block 3: 8=Conv, 9=BN, 10=ReLU
    # Block 4: 11=Conv, 12=BN, 13=ReLU, 14=MaxPool
    # Block 5: 15=Conv, 16=BN, 17=ReLU
    # Block 6: 18=Conv, 19=BN, 20=ReLU, 21=MaxPool
    # Block 7: 22=Conv, 23=BN, 24=ReLU
    relu_indices = [2, 6, 10, 13, 17, 20, 24]
    block_names = [
        'Block 1 (64ch)',
        'Block 2 (128ch)',
        'Block 3 (256ch)',
        'Block 4 (256ch)',
        'Block 5 (512ch)',
        'Block 6 (512ch)',
        'Block 7 (512ch)',
    ]

    activations = []
    x = img_tensor
    for i, layer in enumerate(model.cnn):
        x = layer(x)
        if i in relu_indices:
            activations.append(x.detach().cpu())

    return activations, block_names


def compute_gradcam(model, img_tensor):
    """Compute Grad-CAM heatmap using the final CNN feature map."""
    final_conv_output = []
    final_conv_grad = []

    def forward_hook(module, input, output):
        final_conv_output.append(output.clone())

    def backward_hook(module, grad_input, grad_output):
        final_conv_grad.append(grad_output[0].clone())

    # Hook the final Conv2d (index 22) to avoid inplace ReLU issues
    target_layer = model.cnn[22]
    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    # Forward pass (need gradients)
    img_tensor.requires_grad_(True)
    output = model(img_tensor)  # (seq_len, batch, num_classes)

    # Decode to get predicted characters
    prediction = decode_predictions(output)[0]

    # Sum the max log-prob at each timestep as the target for Grad-CAM
    target_score = output[:, 0, :].max(dim=1).values.sum()

    model.zero_grad()
    target_score.backward()

    # Compute Grad-CAM
    gradients = final_conv_grad[0][0]  # (channels, h, w)
    activations = final_conv_output[0][0]  # (channels, h, w)

    # Global average pooling of gradients
    weights = gradients.mean(dim=(1, 2))  # (channels,)

    # Weighted combination of activation maps
    cam = torch.zeros(activations.shape[1:], device=activations.device)
    for i, w in enumerate(weights):
        cam += w * activations[i]

    # ReLU and normalize
    cam = F.relu(cam)
    cam = cam.detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    fh.remove()
    bh.remove()
    img_tensor.requires_grad_(False)

    return cam, prediction


def get_ctc_probabilities(model, img_tensor):
    """Get softmax probabilities across all timesteps."""
    with torch.no_grad():
        output = model(img_tensor)  # (seq_len, batch, num_classes) log probs
        probs = output.exp()[:, 0, :].cpu().numpy()  # (seq_len, num_classes)
    return probs


def plot_visualization(img_pil, img_tensor, model, cam, prediction, activations,
                       block_names, ctc_probs, output_path):
    """Create the multi-panel visualization figure."""
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(f'CRNN Visualization  |  Prediction: "{prediction}"',
                 fontsize=18, fontweight='bold', y=0.98)

    # Main grid: 4 rows
    gs = gridspec.GridSpec(4, 1, height_ratios=[1, 1.2, 1, 1.5], hspace=0.35,
                           top=0.93, bottom=0.05, left=0.06, right=0.97)

    # ── Panel 1: Original Input ──
    ax_input = fig.add_subplot(gs[0])
    img_array = np.array(img_pil)
    ax_input.imshow(img_array, cmap='gray', aspect='auto')
    ax_input.set_title('Panel 1: Original Input', fontsize=14, fontweight='bold', loc='left')
    ax_input.set_xlabel(f'Image size: {img_array.shape[1]}x{img_array.shape[0]}')
    ax_input.set_yticks([])

    # ── Panel 2: CNN Feature Maps ──
    # Show selected maps from blocks 1, 3, 5, 7 (early to late)
    selected_blocks = [0, 2, 4, 6]  # blocks 1, 3, 5, 7
    gs_feat = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs[1], hspace=0.3, wspace=0.15)

    for col_idx, block_idx in enumerate(selected_blocks):
        act = activations[block_idx][0]  # (channels, h, w)
        # Pick the most active feature map (highest mean activation)
        mean_act = act.mean(dim=(1, 2))
        top_idx = mean_act.argmax().item()

        # Top row: single most active map
        ax = fig.add_subplot(gs_feat[0, col_idx])
        ax.imshow(act[top_idx].numpy(), cmap='viridis', aspect='auto')
        ax.set_title(f'{block_names[block_idx]}\nMap #{top_idx}', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

        # Bottom row: mean across all channels
        ax2 = fig.add_subplot(gs_feat[1, col_idx])
        ax2.imshow(act.mean(dim=0).numpy(), cmap='inferno', aspect='auto')
        ax2.set_title('Mean activation', fontsize=8)
        ax2.set_xticks([])
        ax2.set_yticks([])

    # Add panel title
    fig.text(0.06, 0.70, 'Panel 2: CNN Feature Maps', fontsize=14,
             fontweight='bold', va='bottom')

    # ── Panel 3: Grad-CAM Heatmap ──
    ax_cam = fig.add_subplot(gs[2])
    # Resize CAM to original image size
    cam_resized = np.array(Image.fromarray(cam).resize(
        (img_array.shape[1], img_array.shape[0]), Image.BILINEAR))

    ax_cam.imshow(img_array, cmap='gray', aspect='auto')
    ax_cam.imshow(cam_resized, cmap='jet', alpha=0.5, aspect='auto')
    ax_cam.set_title('Panel 3: Grad-CAM  (where the model looks)',
                     fontsize=14, fontweight='bold', loc='left')
    ax_cam.set_yticks([])

    # ── Panel 4: CTC Probability Timeline ──
    ax_ctc = fig.add_subplot(gs[3])
    timesteps = np.arange(ctc_probs.shape[0])

    # Plot blank probability as a filled grey area
    ax_ctc.fill_between(timesteps, ctc_probs[:, 0], alpha=0.15, color='gray', label='blank')

    # Plot each digit class with distinct colors
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for digit in range(10):
        class_idx = digit + 1  # class 0 is blank, digits are 1-10
        prob = ctc_probs[:, class_idx]
        if prob.max() > 0.05:  # only plot if it fires meaningfully
            ax_ctc.plot(timesteps, prob, linewidth=2, color=colors[digit],
                        label=f'"{digit}"', alpha=0.85)

    ax_ctc.set_title('Panel 4: CTC Probability Timeline',
                     fontsize=14, fontweight='bold', loc='left')
    ax_ctc.set_xlabel('Timestep (left-to-right across image)', fontsize=11)
    ax_ctc.set_ylabel('Probability', fontsize=11)
    ax_ctc.set_xlim(0, len(timesteps) - 1)
    ax_ctc.set_ylim(0, 1.05)
    ax_ctc.legend(loc='upper right', ncol=6, fontsize=9, framealpha=0.8)
    ax_ctc.grid(True, alpha=0.3)

    # Mark predicted characters on the timeline
    _, max_indices_full = torch.tensor(ctc_probs).max(dim=1)
    prev = 0
    for t, idx in enumerate(max_indices_full):
        idx = idx.item()
        if idx != 0 and idx != prev:
            ax_ctc.axvline(x=t, color=colors[idx - 1], linestyle='--', alpha=0.4)
            ax_ctc.text(t, 1.02, IDX_TO_CHAR[idx], ha='center', fontsize=11,
                        fontweight='bold', color=colors[idx - 1])
        prev = idx

    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Visualization saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize CRNN model internals')
    parser.add_argument('image_path', help='Path to a captcha image')
    parser.add_argument('--model', default='best_captcha_crnn.pth',
                        help='Path to model weights (default: best_captcha_crnn.pth)')
    parser.add_argument('--output', default='visualization.png',
                        help='Output image path (default: visualization.png)')
    parser.add_argument('--cpu', action='store_true', help='Force CPU mode')
    args = parser.parse_args()

    device = torch.device('cpu') if args.cpu else DEVICE
    print(f"Using device: {device}")

    # Resolve model path relative to script dir if not absolute
    script_dir = Path(__file__).parent
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = script_dir / model_path

    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)

    if not Path(args.image_path).exists():
        print(f"Error: Image not found: {args.image_path}")
        sys.exit(1)

    # Load model and image
    model = load_model(model_path, device)
    img_pil, img_tensor = load_image(args.image_path, device)

    # Extract all the data
    print("Extracting CNN feature maps...")
    activations, block_names = get_conv_block_outputs(model, img_tensor)

    print("Computing Grad-CAM...")
    cam, prediction = compute_gradcam(model, img_tensor)

    print("Computing CTC probabilities...")
    ctc_probs = get_ctc_probabilities(model, img_tensor)

    true_label = Path(args.image_path).stem.split('_')[0]
    print(f"True label: {true_label}  |  Prediction: {prediction}")

    # Generate visualization
    print("Generating visualization...")
    plot_visualization(img_pil, img_tensor, model, cam, prediction,
                       activations, block_names, ctc_probs, args.output)


if __name__ == '__main__':
    main()
