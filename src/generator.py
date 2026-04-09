import torch
from diffusers import StableDiffusionPipeline
import os
from PIL import Image
from tqdm import tqdm

class MedicalImageGenerator:
    def __init__(self, model_id="runwayml/stable-diffusion-v1-5", device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        print(f"Loading Diffusion Model: {model_id} on {device}...")
        self.pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        self.pipe.to(self.device)
        # Disable safety checker for medical images (they might trigger false positives)
        self.pipe.safety_checker = None 

    def generate_images(self, prompt, num_images, save_dir, class_name):
        os.makedirs(os.path.join(save_dir, class_name), exist_ok=True)
        print(f"Generating {num_images} images for class: {class_name}...")
        
        for i in tqdm(range(num_images)):
            image = self.pipe(prompt).images[0]
            image.save(os.path.join(save_dir, class_name, f"synthetic_{class_name}_{i}.png"))

if __name__ == "__main__":
    # Example usage (can be called from main.py)
    # generator = MedicalImageGenerator()
    # generator.generate_images("A high resolution chest X-ray showing rare pulmonary fibrosis", 5, "data/synthetic", "pulmonary_fibrosis")
    pass
