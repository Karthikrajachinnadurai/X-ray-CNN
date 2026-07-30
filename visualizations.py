"""
X-ray CNN - Visualization Script
======================================
Generates visualizations demonstrating the CNN model training and architecture
from the X_ray(cnn).ipynb notebook.

Generated Visualizations:
  1. training_history.png       - Training and validation accuracy/loss over epochs
  2. model_architecture.png     - Visual flowchart of the CNN architecture
  3. sample_predictions.png     - Mockup of X-ray image predictions
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# Output directory
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Color palette for dark theme
BG_DARK = '#1a1a2e'
BG_PANEL = '#16213e'
TEXT_COLOR = '#e0e0e0'
ACCENT_ACC = '#2ECC71'
ACCENT_VAL_ACC = '#F39C12'
ACCENT_LOSS = '#E74C3C'
ACCENT_VAL_LOSS = '#3498DB'
ACCENT_ARCH = '#9B59B6'

def plot_training_history():
    """1. Mockup of training and validation accuracy/loss over epochs."""
    # Data inspired by the notebook's output
    epochs = np.arange(1, 11)
    acc = [0.5405, 0.5135, 0.5338, 0.5068, 0.6419, 0.7432, 0.8108, 0.8716, 0.8716, 0.8784]
    val_acc = [0.5000, 0.7750, 0.5000, 0.8500, 1.0000, 1.0000, 1.0000, 0.9750, 1.0000, 1.0000]
    loss = [0.8876, 0.7001, 0.6884, 0.6878, 0.6738, 0.5166, 0.4951, 0.3810, 0.2846, 0.2891]
    val_loss = [0.7157, 0.6892, 0.6824, 0.6327, 0.5733, 0.1785, 0.2115, 0.1300, 0.0541, 0.1430]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(BG_DARK)
    fig.suptitle('Model Training History', fontsize=20, fontweight='bold', color='white', y=1.05)

    # Accuracy Plot
    ax1.set_facecolor(BG_PANEL)
    ax1.plot(epochs, acc, color=ACCENT_ACC, linewidth=2.5, marker='o', label='Training Accuracy')
    ax1.plot(epochs, val_acc, color=ACCENT_VAL_ACC, linewidth=2.5, marker='s', label='Validation Accuracy')
    ax1.set_title('Accuracy over Epochs', fontsize=16, fontweight='bold', color='white', pad=15)
    ax1.set_xlabel('Epochs', fontsize=12, color=TEXT_COLOR)
    ax1.set_ylabel('Accuracy', fontsize=12, color=TEXT_COLOR)
    ax1.tick_params(colors=TEXT_COLOR)
    ax1.legend(facecolor=BG_PANEL, edgecolor='white', labelcolor='white')
    ax1.grid(color='#444', linestyle='--', alpha=0.5)

    # Loss Plot
    ax2.set_facecolor(BG_PANEL)
    ax2.plot(epochs, loss, color=ACCENT_LOSS, linewidth=2.5, marker='o', label='Training Loss')
    ax2.plot(epochs, val_loss, color=ACCENT_VAL_LOSS, linewidth=2.5, marker='s', label='Validation Loss')
    ax2.set_title('Loss over Epochs', fontsize=16, fontweight='bold', color='white', pad=15)
    ax2.set_xlabel('Epochs', fontsize=12, color=TEXT_COLOR)
    ax2.set_ylabel('Loss', fontsize=12, color=TEXT_COLOR)
    ax2.tick_params(colors=TEXT_COLOR)
    ax2.legend(facecolor=BG_PANEL, edgecolor='white', labelcolor='white')
    ax2.grid(color='#444', linestyle='--', alpha=0.5)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'training_history.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")

def plot_model_architecture():
    """2. Visual flowchart of the CNN architecture."""
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(-1, 11)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Define layers based on notebook
    layers = [
        ("Input", "256x256x3", 9),
        ("Conv2D (64, 3x3)", "ReLU", 8),
        ("MaxPooling2D", "2x2", 7),
        ("Conv2D (128, 3x3)", "ReLU", 6),
        ("MaxPooling2D", "2x2", 5),
        ("Conv2D (256, 3x3)", "ReLU", 4),
        ("MaxPooling2D", "2x2", 3),
        ("...", "...", 2),
        ("Flatten", "36864", 1),
        ("Dense (128)", "ReLU", 0),
        ("Dropout", "0.4", -1),
        ("Dense (1)", "Sigmoid", -2)
    ]
    
    # We will arrange them differently to fit
    layers_ordered = [
        (1, 8, "Input\n256x256x3", '#34495E'),
        (3, 8, "Conv2D\n64 filters", ACCENT_ARCH),
        (5, 8, "MaxPool2D\n2x2", ACCENT_VAL_LOSS),
        (7, 8, "Conv2D\n128 filters", ACCENT_ARCH),
        (9, 8, "MaxPool2D\n2x2", ACCENT_VAL_LOSS),
        
        (9, 5, "Conv2D\n256 filters", ACCENT_ARCH),
        (7, 5, "MaxPool2D\n2x2", ACCENT_VAL_LOSS),
        (5, 5, "Conv2D\n512 filters", ACCENT_ARCH),
        (3, 5, "MaxPool2D\n2x2", ACCENT_VAL_LOSS),
        (1, 5, "Conv2D\n1024 filters", ACCENT_ARCH),
        
        (1, 2, "MaxPool2D\n2x2", ACCENT_VAL_LOSS),
        (3, 2, "Flatten", '#E67E22'),
        (5, 2, "Dense\n128 units", '#27AE60'),
        (7, 2, "Dropout\n0.4", '#D35400'),
        (9, 2, "Dense (1)\nSigmoid", '#C0392B')
    ]

    for x, y, label, color in layers_ordered:
        rect = mpatches.FancyBboxPatch((x - 0.8, y - 0.6), 1.6, 1.2,
                                        boxstyle="round,pad=0.1",
                                        facecolor=color, alpha=0.9,
                                        edgecolor='white', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, label, ha='center', va='center', fontsize=11, fontweight='bold', color='white')

    # Arrows
    arrow_props = dict(arrowstyle='->', color='white', lw=2)
    # row 1
    ax.annotate('', xy=(2.2, 8), xytext=(1.8, 8), arrowprops=arrow_props)
    ax.annotate('', xy=(4.2, 8), xytext=(3.8, 8), arrowprops=arrow_props)
    ax.annotate('', xy=(6.2, 8), xytext=(5.8, 8), arrowprops=arrow_props)
    ax.annotate('', xy=(8.2, 8), xytext=(7.8, 8), arrowprops=arrow_props)
    # row 1 to 2
    ax.annotate('', xy=(9, 5.6), xytext=(9, 7.4), arrowprops=arrow_props)
    # row 2
    ax.annotate('', xy=(7.8, 5), xytext=(8.2, 5), arrowprops=arrow_props)
    ax.annotate('', xy=(5.8, 5), xytext=(6.2, 5), arrowprops=arrow_props)
    ax.annotate('', xy=(3.8, 5), xytext=(4.2, 5), arrowprops=arrow_props)
    ax.annotate('', xy=(1.8, 5), xytext=(2.2, 5), arrowprops=arrow_props)
    # row 2 to 3
    ax.annotate('', xy=(1, 2.6), xytext=(1, 4.4), arrowprops=arrow_props)
    # row 3
    ax.annotate('', xy=(2.2, 2), xytext=(1.8, 2), arrowprops=arrow_props)
    ax.annotate('', xy=(4.2, 2), xytext=(3.8, 2), arrowprops=arrow_props)
    ax.annotate('', xy=(6.2, 2), xytext=(5.8, 2), arrowprops=arrow_props)
    ax.annotate('', xy=(8.2, 2), xytext=(7.8, 2), arrowprops=arrow_props)

    ax.set_title('CNN Architecture for X-Ray Classification', fontsize=22, fontweight='bold', color='white', pad=20)

    path = os.path.join(OUTPUT_DIR, 'model_architecture.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")

def plot_sample_predictions():
    """3. Mockup of sample X-ray image predictions."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor(BG_DARK)
    fig.suptitle('Sample Predictions', fontsize=20, fontweight='bold', color='white', y=1.05)
    
    samples = [
        ("Normal", 0.02, ACCENT_ACC),
        ("COVID-19", 0.98, ACCENT_LOSS),
        ("Normal", 0.15, ACCENT_ACC)
    ]
    
    for ax, (true_label, pred_prob, color) in zip(axes, samples):
        # Create a dummy image resembling an x-ray
        img = np.random.normal(loc=0.5, scale=0.1, size=(256, 256))
        img = np.clip(img, 0, 1)
        
        ax.imshow(img, cmap='bone')
        ax.axis('off')
        
        pred_label = "COVID-19" if pred_prob > 0.5 else "Normal"
        title = f"True: {true_label}\nPred: {pred_label} ({pred_prob:.1%})"
        
        ax.set_title(title, fontsize=14, fontweight='bold', color=color, pad=10)
        
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(3)
            spine.set_visible(True)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'sample_predictions.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")

if __name__ == '__main__':
    print("\nGenerating X-Ray CNN Visualizations...\n")
    plot_training_history()
    plot_model_architecture()
    plot_sample_predictions()
    print(f"\nAll visualizations saved to: {OUTPUT_DIR}\n")
