import sys
import os

# Workaround for shadowing matplotlib.py in the system path
shadowing_path = r'C:\Users\MOHAMMED MUZAMMIL\AppData\Local\Programs\Python\Python310'
if shadowing_path in sys.path:
    sys.path.remove(shadowing_path)
    sys.path.append(shadowing_path)

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
from src.classifier import DiseaseClassifier
from src.explainability import XAIVisualizer, save_explanation

def load_trained_model(model_path='models/vit_model.pth', num_classes=2):
    """Load the trained Vision Transformer model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model architecture
    clf = DiseaseClassifier(model_type='vit', num_classes=num_classes)
    model = clf.get_model()
    
    # Load trained weights if they exist
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✓ Loaded trained model from {model_path}")
    else:
        print(f"\n❌ ERROR: No trained model found at {model_path}")
        print("   Please run 'python main.py' first to train the model.\n")
        return None, None
    
    model.to(device)
    model.eval()
    
    return model, device

def preprocess_image(image_path):
    """Preprocess the input image for the model"""
    try:
        # Load and convert to RGB
        image = Image.open(image_path).convert('RGB')
        original_img = image.resize((224, 224))
        
        # Prepare for model input
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(image).unsqueeze(0)
        img_array = np.array(original_img) / 255.0
        
        return input_tensor, img_array, original_img
    except Exception as e:
        print(f"\n❌ ERROR: Could not load image: {e}")
        return None, None, None

def predict_disease(image_path, model_path='models/vit_model.pth', save_explanation_path=None):
    """
    Predict disease from a chest X-ray image
    
    Args:
        image_path: Path to the input image
        model_path: Path to the trained model weights
        save_explanation_path: Optional path to save the XAI visualization
    
    Returns:
        prediction: Class index (0=healthy, 1=rare_disease)
        confidence: Prediction confidence (0-100%)
        class_name: Human-readable class name
    """
    # Class names
    class_names = ['Healthy', 'Rare Disease (Pneumonia)']
    
    # Load model
    model, device = load_trained_model(model_path)
    if model is None:
        return None, None, None
    
    # Preprocess image
    input_tensor, img_array, original_img = preprocess_image(image_path)
    if input_tensor is None:
        return None, None, None
    
    input_tensor = input_tensor.to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(pixel_values=input_tensor).logits
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        prediction = predicted.item()
        confidence_pct = confidence.item() * 100
    
    # Generate explanation if requested
    if save_explanation_path:
        print("\n🔍 Generating visual explanation (Grad-CAM++)...")
        try:
            visualizer = XAIVisualizer(model, model_type='vit')
            visualization = visualizer.generate_heatmap(input_tensor, img_array, target_category=prediction)
            save_explanation(visualization, original_img, save_explanation_path)
            print(f"✓ Explanation saved to {save_explanation_path}")
        except Exception as e:
            print(f"⚠ Warning: Could not generate explanation: {e}")
    
    return prediction, confidence_pct, class_names[prediction]

def interactive_mode():
    """Run in interactive mode with user input"""
    print("\n" + "="*60)
    print("🏥 RARE DISEASE DETECTION SYSTEM")
    print("   Vision Transformer-based Medical Image Analysis")
    print("="*60)
    
    # Get image path from user
    print("\n📸 Please provide the chest X-ray image:")
    image_path = input("   Enter image path: ").strip().strip('"').strip("'")
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"\n❌ ERROR: Image not found at '{image_path}'")
        print("   Please check the path and try again.\n")
        return
    
    # Ask if user wants explanation
    print("\n🔍 Would you like a visual explanation (Grad-CAM++ heatmap)?")
    want_explanation = input("   (y/n): ").strip().lower()
    
    explanation_path = None
    if want_explanation in ['y', 'yes']:
        default_path = "results/explanation.png"
        print(f"\n💾 Save explanation to (press Enter for default: {default_path}):")
        custom_path = input("   Path: ").strip().strip('"').strip("'")
        explanation_path = custom_path if custom_path else default_path
    
    # Make prediction
    print("\n" + "="*60)
    print("🔬 ANALYZING IMAGE...")
    print("="*60)
    
    prediction, confidence, class_name = predict_disease(
        image_path,
        save_explanation_path=explanation_path
    )
    
    if prediction is None:
        return
    
    # Display results
    print("\n" + "="*60)
    print("🎯 PREDICTION RESULTS")
    print("="*60)
    print(f"\n   📋 Diagnosis: {class_name}")
    print(f"   📊 Confidence: {confidence:.2f}%")
    
    # Confidence interpretation
    if confidence >= 90:
        conf_level = "High"
    elif confidence >= 70:
        conf_level = "Moderate"
    else:
        conf_level = "Low"
    print(f"   🎚️  Confidence Level: {conf_level}")
    
    print("\n" + "="*60)
    
    # Recommendation
    if prediction == 1:
        print("\n⚠️  ALERT: Potential rare disease detected!")
        print("   📌 Recommendation: Consult with a medical professional")
        print("   ⚕️  This is a screening tool, not a diagnostic device")
    else:
        print("\n✅ No rare disease indicators detected")
        print("   📌 Note: Regular medical checkups are still recommended")
    
    print("\n" + "="*60)
    print("✓ Analysis complete!")
    if explanation_path:
        print(f"✓ Visual explanation saved to: {explanation_path}")
    print("="*60 + "\n")

def main():
    """Main entry point"""
    # Check if running in command-line mode with arguments
    if len(sys.argv) > 1:
        # Command-line mode (for backward compatibility)
        import argparse
        parser = argparse.ArgumentParser(description='Predict rare disease from chest X-ray image')
        parser.add_argument('image_path', type=str, help='Path to the chest X-ray image')
        parser.add_argument('--model', type=str, default='models/vit_model.pth', 
                            help='Path to trained model weights')
        parser.add_argument('--explain', type=str, default=None,
                            help='Path to save XAI explanation image (optional)')
        
        args = parser.parse_args()
        
        if not os.path.exists(args.image_path):
            print(f"❌ Error: Image not found at {args.image_path}")
            return
        
        print(f"\n🏥 Rare Disease Detection System")
        print(f"{'='*50}")
        print(f"📸 Analyzing image: {args.image_path}")
        
        prediction, confidence, class_name = predict_disease(
            args.image_path, 
            args.model,
            args.explain
        )
        
        if prediction is not None:
            print(f"\n{'='*50}")
            print(f"🎯 PREDICTION RESULTS")
            print(f"{'='*50}")
            print(f"Diagnosis: {class_name}")
            print(f"Confidence: {confidence:.2f}%")
            print(f"{'='*50}\n")
            
            if prediction == 1:
                print("⚠️  ALERT: Potential rare disease detected!")
                print("   Recommendation: Consult with a medical professional")
            else:
                print("✓ No rare disease indicators detected")
            print()
    else:
        # Interactive mode (no command-line arguments)
        interactive_mode()

if __name__ == "__main__":
    main()
