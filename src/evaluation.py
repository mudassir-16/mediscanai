import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

class ModelEvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def evaluate(self, test_loader, class_names):
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                if 'ViT' in self.model.__class__.__name__: # ViT
                    outputs = self.model(pixel_values=images).logits
                else: # CNN
                    outputs = self.model(images)
                
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                # For binary classification, we take the probability of the positive class (1)
                all_probs.extend(probs[:, 1].cpu().numpy())

        # Calculate metrics
        metrics = {
            "Accuracy": accuracy_score(all_labels, all_preds),
            "Precision": precision_score(all_labels, all_preds, average='weighted'),
            "Recall": recall_score(all_labels, all_preds, average='weighted'),
            "F1-Score": f1_score(all_labels, all_preds, average='weighted')
        }
        
        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        return metrics, cm, all_labels, all_probs

    def plot_results(self, metrics, cm, class_names, save_path="results/metrics.png"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.figure(figsize=(15, 10))
        
        # 1. Performance Metrics Bar Chart
        plt.subplot(2, 2, 1)
        names = list(metrics.keys())
        values = list(metrics.values())
        plt.bar(names, values, color=['#4e79a7', '#f28e2b', '#e15759', '#76b7b2'])
        plt.ylim(0, 1.1)
        plt.title("Performance Metrics", fontsize=14, fontweight='bold')
        for i, v in enumerate(values):
            plt.text(i, v + 0.02, f"{v:.2f}", ha='center')
        
        # 2. Confusion Matrix
        plt.subplot(2, 2, 2)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title("Confusion Matrix", fontsize=14, fontweight='bold')
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        
        # We need probabilities for ROC/PR curves
        # Let's add them as separate plots later or modify the evaluate method
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Metrics plot saved to {save_path}")

    def plot_advanced_curves(self, all_labels, all_probs, save_path="results/advanced_curves.png"):
        """
        Plot ROC and Precision-Recall curves.
        all_probs should be the probabilities for the positive class (rare disease)
        """
        from sklearn.metrics import roc_curve, auc, precision_recall_curve
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.figure(figsize=(12, 5))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        roc_auc = auc(fpr, tpr)
        
        plt.subplot(1, 2, 1)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        
        # PR Curve
        precision, recall, _ = precision_recall_curve(all_labels, all_probs)
        
        plt.subplot(1, 2, 2)
        plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Advanced curves saved to {save_path}")

def save_summary(history_vit, history_resnet, save_path="results/comparison.csv"):
    df_vit = pd.DataFrame(history_vit)
    df_vit['Model'] = 'Vision Transformer'
    
    df_resnet = pd.DataFrame(history_resnet)
    df_resnet['Model'] = 'ResNet-18 (Baseline)'
    
    summary = pd.concat([df_vit, df_resnet])
    summary.to_csv(save_path, index=False)
    print(f"Comparison results saved to {save_path}")
