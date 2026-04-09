import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
import os
from PIL import Image

def compute_ssim(img1_path, img2_path):
    # Load images
    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
    
    # Resize img2 to match img1 if necessary
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
    score, _ = ssim(img1, img2, full=True)
    return score

class ImageValidator:
    def __init__(self, threshold=0.1): # Threshold can be adjusted
        self.threshold = threshold

    def validate_synthetic_images(self, real_dir, synthetic_dir, class_name):
        real_images = [os.path.join(real_dir, class_name, f) for f in os.listdir(os.path.join(real_dir, class_name)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        synthetic_images = [os.path.join(synthetic_dir, class_name, f) for f in os.listdir(os.path.join(synthetic_dir, class_name)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        valid_images = []
        low_quality_images = []

        if not real_images:
            print(f"No real images found for {class_name} to compare.")
            return synthetic_images # Return all if no real images for baseline

        for synth_path in synthetic_images:
            scores = []
            # Compare with a subset of real images for efficiency
            for real_path in real_images[:10]: 
                score = compute_ssim(real_path, synth_path)
                scores.append(score)
            
            avg_score = np.mean(scores)
            if avg_score >= self.threshold:
                valid_images.append(synth_path)
            else:
                low_quality_images.append(synth_path)
                # Optionally delete low quality images
                # os.remove(synth_path)
        
        print(f"Class {class_name}: {len(valid_images)} valid, {len(low_quality_images)} filtered.")
        return valid_images

if __name__ == "__main__":
    # validator = ImageValidator()
    # validator.validate_synthetic_images("data/real", "data/synthetic", "pneumonia")
    pass
