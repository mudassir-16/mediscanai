import torch
import torch.nn as nn
from torchvision import models
from transformers import ViTForImageClassification, ViTConfig

class DiseaseClassifier:
    def __init__(self, model_type='vit', num_classes=2, pretrained=True, freeze_backbone=False):
        self.model_type = model_type
        self.num_classes = num_classes
        
        if model_type == 'vit':
            # Using HuggingFace ViT
            if pretrained:
                # Using ViT-Base to match the 343MB checkpoint (DeiT-Tiny is only ~20MB)
                self.model = ViTForImageClassification.from_pretrained(
                    'google/vit-base-patch16-224',
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True
                )
                if freeze_backbone:
                    print("Freezing ViT backbone for few-shot learning...")
                    for param in self.model.vit.parameters():
                        param.requires_grad = False
            else:
                config = ViTConfig(num_labels=num_classes)
                self.model = ViTForImageClassification(config)
                
        elif model_type == 'resnet':
            # Using Torchvision ResNet
            self.model = models.resnet18(pretrained=pretrained)
            if freeze_backbone:
                print("Freezing ResNet backbone for few-shot learning...")
                for param in self.model.parameters():
                    param.requires_grad = False
            
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, num_classes)
            # Ensure the head is trainable
            for param in self.model.fc.parameters():
                param.requires_grad = True
            
        else:
            raise ValueError("Unsupported model type. Choose 'vit' or 'resnet'.")

    def get_model(self):
        return self.model

def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=10):
    model.to(device)
    history = {'train_loss': [], 'val_acc': []}

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            if 'ViT' in model.__class__.__name__: # For HuggingFace ViT
                outputs = model(pixel_values=images).logits
            else:
                outputs = model(images)
                
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            if (i+1) % 10 == 0:
                print(f"Batch {i+1}/{len(train_loader)} completed...")
            
        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                if 'ViT' in model.__class__.__name__:
                    outputs = model(pixel_values=images).logits
                else:
                    outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        history['val_acc'].append(val_acc)
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f} - Val Acc: {val_acc:.2f}%")
        
    return model, history
