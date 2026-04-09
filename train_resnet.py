import os
import torch
import torch.nn as nn
import torch.optim as optim
from src.data_loader import get_dataloader
from src.classifier import DiseaseClassifier, train_model

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    real_data_dir = "data/real"
    synthetic_data_dir = "data/synthetic"
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    # 1. Loading data
    print("Loading data...")
    train_loader, classes = get_dataloader(real_data_dir, synthetic_dir=synthetic_data_dir, batch_size=4, is_train=True)
    val_loader, _ = get_dataloader(real_data_dir, synthetic_dir=None, batch_size=4, is_train=False)

    print(f"Classes: {classes}")

    # 2. Training ResNet Baseline
    print("\n--- Training ResNet Baseline ---")
    resnet_clf = DiseaseClassifier(model_type='resnet', num_classes=len(classes), freeze_backbone=True)
    model_resnet = resnet_clf.get_model()
    
    criterion = nn.CrossEntropyLoss()
    optimizer_rn = optim.Adam(filter(lambda p: p.requires_grad, model_resnet.parameters()), lr=1e-4)
    
    model_resnet, history_resnet = train_model(model_resnet, train_loader, val_loader, criterion, optimizer_rn, device, num_epochs=3)
    
    # 3. Save the trained ResNet model
    resnet_save_path = os.path.join(models_dir, "resnet_model.pth")
    torch.save(model_resnet.state_dict(), resnet_save_path)
    print(f"✓ ResNet model saved to {resnet_save_path}")

if __name__ == "__main__":
    main()
