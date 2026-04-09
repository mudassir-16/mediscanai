import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class MedicalDataset(Dataset):
    def __init__(self, root_dirs, transform=None):
        """
        root_dirs: Str or List of strings pointing to dataset roots.
                   Each root should contain subfolders for each class.
        """
        if isinstance(root_dirs, str):
            root_dirs = [root_dirs]
            
        self.root_dirs = root_dirs
        self.transform = transform
        
        # We assume the first directory determines the valid classes
        self.classes = sorted(os.listdir(root_dirs[0]))
        self.image_paths = []
        self.labels = []

        for root_dir in root_dirs:
            if not os.path.exists(root_dir):
                print(f"Warning: Directory {root_dir} does not exist. Skipping.")
                continue
                
            for idx, cls in enumerate(self.classes):
                cls_path = os.path.join(root_dir, cls)
                if not os.path.isdir(cls_path):
                    continue
                for img_name in os.listdir(cls_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.image_paths.append(os.path.join(cls_path, img_name))
                        self.labels.append(idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_dataloader(data_dir, synthetic_dir=None, batch_size=32, img_size=224, is_train=True):
    if is_train:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    roots = [data_dir]
    if is_train and synthetic_dir and os.path.exists(synthetic_dir):
        roots.append(synthetic_dir)

    dataset = MedicalDataset(roots, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=is_train)
    return loader, dataset.classes
