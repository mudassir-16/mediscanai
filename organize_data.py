import os
import shutil
from tqdm import tqdm

def organize_pneumonia_data(kaggle_path, project_data_dir="data/real", samples_per_class=200):
    """
    Organizes a subset of the Pneumonia dataset for the mini project.
    
    kaggle_path: Path where kagglehub downloaded the files
    project_data_dir: Target directory in the project
    samples_per_class: Number of images to copy for each class
    """
    
    # Structure of this dataset is usually: kaggle_path/chest_xray/train/NORMAL and PNEUMONIA
    base_path = os.path.join(kaggle_path, 'chest_xray', 'train')
    if not os.path.exists(base_path):
        # Search for 'chest_xray' folder
        for root, dirs, files in os.walk(kaggle_path):
            if 'chest_xray' in dirs:
                base_path = os.path.join(root, 'chest_xray', 'train')
                break
    
    if not os.path.exists(base_path):
        print(f"Error: Could not find 'chest_xray/train' in {kaggle_path}")
        return

    # Map dataset classes to project classes
    mapping = {
        "NORMAL": "healthy",
        "PNEUMONIA": "rare_disease"
    }

    # Create target directories
    for cls_name in mapping.values():
        os.makedirs(os.path.join(project_data_dir, cls_name), exist_ok=True)

    # Copy images
    for src_cls, dst_cls in mapping.items():
        src_dir = os.path.join(base_path, src_cls)
        if not os.path.exists(src_dir):
            print(f"Warning: Source directory {src_dir} not found.")
            continue
            
        images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        sampled_images = images[:samples_per_class]
        
        print(f"Copying {len(sampled_images)} images for class: {dst_cls}...")
        for img_name in tqdm(sampled_images):
            src = os.path.join(src_dir, img_name)
            dst = os.path.join(project_data_dir, dst_cls, img_name)
            shutil.copy(src, dst)
        
        print(f"Successfully copied {len(sampled_images)} images to {dst_cls}")

if __name__ == "__main__":
    # This will be used manually after download or integrated into a main script
    pass
