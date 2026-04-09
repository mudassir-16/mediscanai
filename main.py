import sys
import os

# Workaround for shadowing matplotlib.py in the system path
shadowing_path = r'C:\Users\MOHAMMED MUZAMMIL\AppData\Local\Programs\Python\Python310'
if shadowing_path in sys.path:
    # We move it to the end of the path so it doesn't shadow installed packages
    sys.path.remove(shadowing_path)
    sys.path.append(shadowing_path)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from src.data_loader import get_dataloader
    from src.generator import MedicalImageGenerator
    from src.validator import ImageValidator
    from src.classifier import DiseaseClassifier, train_model
    from src.explainability import XAIVisualizer, save_explanation
    from src.evaluation import ModelEvaluator, save_summary
    from torchvision import transforms
    from PIL import Image
    import numpy as np
    import pandas as pd
except Exception as e:
    import traceback
    print(f"CRITICAL IMPORT ERROR: {e}")
    traceback.print_exc()
    sys.exit(1)

def main():
    # Optimizations for low memory environments
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    
    # 1. Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    real_data_dir = "data/real"
    synthetic_data_dir = "data/synthetic"
    results_dir = "results"
    print("Making results dir...")
    os.makedirs(results_dir, exist_ok=True)

    # 2. Check for data
    print("Checking for data...")
    if not os.path.exists(real_data_dir) or len(os.listdir(real_data_dir)) < 2:
        print("Real data not found. Please run 'organize_data.py' after the download finishes.")
        # For demo purposes, we can create dummy data if needed, but we'll wait for the user.
        return
    print("Data check passed.")

    # 3. Data Loading
    print("Loading data with batch_size=1 to save memory...")
    # Train on Real + Synthetic
    train_loader, classes = get_dataloader(real_data_dir, synthetic_dir=synthetic_data_dir, batch_size=1, is_train=True)
    # Validate on Real only
    val_loader, _ = get_dataloader(real_data_dir, synthetic_dir=None, batch_size=1, is_train=False)

    print(f"Successfully loaded {len(classes)} classes: {classes}")

    # 4. Model Training (Vision Transformer - Few-Shot Mode)
    print("\n--- Phase 1: Training Vision Transformer (Few-Shot) ---")
    vit_clf = DiseaseClassifier(model_type='vit', num_classes=len(classes), freeze_backbone=True)
    model_vit = vit_clf.get_model()
    
    criterion = nn.CrossEntropyLoss()
    # Only optimize parameters that are not frozen
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model_vit.parameters()), lr=1e-4)
    
    model_vit, history_vit = train_model(model_vit, train_loader, val_loader, criterion, optimizer, device, num_epochs=3)
    
    # Save the trained model
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    model_save_path = os.path.join(models_dir, "vit_model.pth")
    torch.save(model_vit.state_dict(), model_save_path)
    print(f"✓ Model saved to {model_save_path}")

    # 5. Model Evaluation (ViT)
    print("\n--- Phase 2: Evaluating ViT ---")
    evaluator_vit = ModelEvaluator(model_vit, device)
    metrics_vit, cm_vit, labels_vit, probs_vit = evaluator_vit.evaluate(val_loader, classes)
    evaluator_vit.plot_results(metrics_vit, cm_vit, classes, save_path=os.path.join(results_dir, "metrics_vit.png"))
    evaluator_vit.plot_advanced_curves(labels_vit, probs_vit, save_path=os.path.join(results_dir, "advanced_curves_vit.png"))
    
    # Free up memory
    print("Freeing memory after ViT...")
    del model_vit
    del vit_clf
    del optimizer
    import gc
    gc.collect()

    # 6. Baseline Comparison (ResNet)
    print("\n--- Phase 3: Training ResNet Baseline ---")
    resnet_clf = DiseaseClassifier(model_type='resnet', num_classes=len(classes), freeze_backbone=True)
    model_resnet = resnet_clf.get_model()
    optimizer_rn = optim.Adam(filter(lambda p: p.requires_grad, model_resnet.parameters()), lr=1e-4)
    
    model_resnet, history_resnet = train_model(model_resnet, train_loader, val_loader, criterion, optimizer_rn, device, num_epochs=3)
    
    # Save the trained ResNet model
    resnet_save_path = os.path.join(models_dir, "resnet_model.pth")
    torch.save(model_resnet.state_dict(), resnet_save_path)
    print(f"✓ ResNet model saved to {resnet_save_path}")

    # 7. Model Evaluation (ResNet)
    print("\n--- Phase 4: Evaluating ResNet ---")
    evaluator_rn = ModelEvaluator(model_resnet, device)
    metrics_rn, cm_rn, labels_rn, probs_rn = evaluator_rn.evaluate(val_loader, classes)
    evaluator_rn.plot_results(metrics_rn, cm_rn, classes, save_path=os.path.join(results_dir, "metrics_resnet.png"))
    evaluator_rn.plot_advanced_curves(labels_rn, probs_rn, save_path=os.path.join(results_dir, "advanced_curves_resnet.png"))
    
    # Free up memory
    del model_resnet
    del resnet_clf
    del optimizer_rn
    gc.collect()

    # 8. Comparison Summary
    save_summary(history_vit, history_resnet, save_path=os.path.join(results_dir, "comparison.csv"))

    # 9. Explainability (XAI)
    print("\n--- Phase 5: Generating Visual Explanations (XAI) ---")
    # Reload model for XAI since we deleted it
    print("Reloading model for XAI...")
    vit_clf = DiseaseClassifier(model_type='vit', num_classes=len(classes))
    model_vit = vit_clf.get_model()
    model_vit.load_state_dict(torch.load(model_save_path, map_location=device))
    model_vit.to(device)
    model_vit.eval()

    visualizer = XAIVisualizer(model_vit, model_type='vit')
    
    # Take the first image from the rare_disease class for explanation
    rare_class_dir = os.path.join(real_data_dir, classes[1])
    sample_img_name = [f for f in os.listdir(rare_class_dir) if f.endswith(('.png', '.jpg', '.jpeg'))][0]
    sample_img_path = os.path.join(rare_class_dir, sample_img_name)
    
    original_img = Image.open(sample_img_path).convert('RGB').resize((224, 224))
    img_array = np.array(original_img) / 255.0
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = transform(original_img).unsqueeze(0).to(device)
    
    # Target index 1 (rare_disease)
    visualization = visualizer.generate_heatmap(input_tensor, img_array, target_category=1)
    save_explanation(visualization, original_img, os.path.join(results_dir, "explanation_xai.png"))
    print(f"XAI result saved to {results_dir}/explanation_xai.png")

if __name__ == "__main__":
    main()
