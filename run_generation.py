from src.generator import MedicalImageGenerator
from src.validator import ImageValidator
import os

def run_synthetic_pipeline():
    # 1. Configuration
    prompt = "A high-resolution chest X-ray image showing signs of rare pulmonary disease"
    class_name = "rare_disease"
    num_to_generate = 5
    synthetic_dir = "data/synthetic"
    real_dir = "data/real"

    # 2. Generation
    print("Step 1: Generating Synthetic Images...")
    generator = MedicalImageGenerator()
    generator.generate_images(prompt, num_to_generate, synthetic_dir, class_name)

    # 3. Validation
    print("\nStep 2: Validating Synthetic Images using SSIM...")
    validator = ImageValidator(threshold=0.1)
    valid_images = validator.validate_synthetic_images(real_dir, synthetic_dir, class_name)

    print(f"\nPipeline Complete. {len(valid_images)} valid images generated in {synthetic_dir}/{class_name}")

if __name__ == "__main__":
    # Ensure directories exist
    os.makedirs("data/real/rare_disease", exist_ok=True)
    os.makedirs("data/synthetic/rare_disease", exist_ok=True)
    
    # Check if there are real images for SSIM
    real_images = [f for f in os.listdir("data/real/rare_disease") if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    if not real_images:
        print("Notice: No real images found in data/real/rare_disease. Skipping SSIM validation.")
        # We can still generate images to test the diffusion model
        from src.generator import MedicalImageGenerator
        generator = MedicalImageGenerator()
        generator.generate_images(
            "A high-resolution chest X-ray image showing signs of rare pulmonary disease", 
            1, # Just 1 for now since it's on CPU
            "data/synthetic", 
            "rare_disease"
        )
    else:
        run_synthetic_pipeline()
