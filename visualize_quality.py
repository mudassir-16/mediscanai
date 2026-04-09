import sys
import os

# Workaround for shadowing matplotlib.py in the system path
shadowing_path = r'C:\Users\MOHAMMED MUZAMMIL\AppData\Local\Programs\Python\Python310'
if shadowing_path in sys.path:
    sys.path.remove(shadowing_path)
    sys.path.append(shadowing_path)

import matplotlib.pyplot as plt
import numpy as np
import cv2
from src.validator import compute_ssim
from PIL import Image

def visualize_synthetic_quality(real_dir, synthetic_dir, class_name, num_samples=3):
    """
    Visualize real vs synthetic images and their SSIM scores.
    """
    real_path = os.path.join(real_dir, class_name)
    synth_path = os.path.join(synthetic_dir, class_name)
    
    if not os.path.exists(real_path) or not os.path.exists(synth_path):
        print("Error: Directories not found.")
        return

    real_imgs = [f for f in os.listdir(real_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:num_samples]
    synth_imgs = [f for f in os.listdir(synth_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:num_samples]
    
    if not real_imgs or not synth_imgs:
        print("Error: No images found.")
        return

    plt.figure(figsize=(15, 10))
    plt.suptitle(f"Synthetic Data Validation: {class_name}", fontsize=16, fontweight='bold')
    
    for i in range(min(len(real_imgs), len(synth_imgs))):
        r_img_path = os.path.join(real_path, real_imgs[i])
        s_img_path = os.path.join(synth_path, synth_imgs[i])
        
        score = compute_ssim(r_img_path, s_img_path)
        
        # Real Image
        plt.subplot(num_samples, 2, 2*i + 1)
        img_r = Image.open(r_img_path).convert('RGB')
        plt.imshow(img_r)
        plt.title(f"Real Image {i+1}")
        plt.axis('off')
        
        # Synthetic Image
        plt.subplot(num_samples, 2, 2*i + 2)
        img_s = Image.open(s_img_path).convert('RGB')
        plt.imshow(img_s)
        plt.title(f"Synthetic Image {i+1} (SSIM: {score:.4f})")
        plt.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = "results/synthetic_validation.png"
    plt.savefig(save_path)
    plt.close()
    print(f"✓ Quality validation plot saved to {save_path}")

if __name__ == "__main__":
    visualize_synthetic_quality("data/real", "data/synthetic", "rare_disease")
