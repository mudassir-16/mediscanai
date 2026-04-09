import kagglehub
import os
import shutil

def download_and_setup():
    print("Downloading NIH Chest X-ray dataset...")
    # Download latest version
    path = kagglehub.dataset_download("nih-chest-xrays/data")
    print("Path to dataset files:", path)

    # The NIH dataset is huge. For a mini project, we might want to move only a few images
    # to our data/real directory or just link to it.
    
    # We will look for images and create a basic structure in data/real
    # Note: NIH dataset usually has images in multiple folders or one big folder with a CSV.
    
    # Let's check the downloaded path structure
    print("Files in downloaded path:", os.listdir(path))
    
    # We can add logic here to organize the data into data/real/healthy and data/real/disease
    # but since it's a huge dataset (42GB+), we should be careful.
    
    return path

if __name__ == "__main__":
    dataset_path = download_and_setup()
    print(f"\nDataset downloaded to: {dataset_path}")
    print("Please check the dataset structure and move relevant images to 'data/real/' class-wise.")
