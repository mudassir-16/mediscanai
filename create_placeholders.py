import numpy as np
import cv2
import os
from PIL import Image

def create_synthetic_placeholders(num_images=10, save_dir="data/synthetic", class_name="rare_disease"):
    """
    Creates slightly more realistic synthetic placeholders by adding simple geometric shapes
    and blurring, so they don't look like pure noise and have better SSIM with real X-rays.
    """
    target_dir = os.path.join(save_dir, class_name)
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"Creating {num_images} synthetic placeholders in {target_dir}...")
    
    for i in range(num_images):
        # Start with a dark gray background (typical of X-ray)
        img = np.full((224, 224), 50, dtype=np.uint8)
        
        # Add a central "chest-like" ellipse
        cv2.ellipse(img, (112, 112), (60, 90), 0, 0, 360, 150, -1)
        
        # Add some random internal "ribs" or structures
        for j in range(5):
            y = 50 + j * 30
            cv2.line(img, (70, y), (150, y), 100, 5)
            
        # Add Gaussian noise
        noise = np.random.normal(0, 15, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Apply slight blur to make it less sharp
        img = cv2.GaussianBlur(img, (5, 5), 0)
        
        # Save as PNG
        file_path = os.path.join(target_dir, f"synthetic_{class_name}_{i}.png")
        cv2.imwrite(file_path, img)

if __name__ == "__main__":
    # Create 20 synthetic images for training
    create_synthetic_placeholders(num_images=20)
    print("Done! Use 'python visualize_quality.py' to see them.")
