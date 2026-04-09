# User Inference Guide

## Overview
This system allows users to upload a chest X-ray image and receive:
1. **Diagnosis**: Whether the image shows signs of rare disease (Pneumonia)
2. **Confidence Score**: How certain the AI is about its prediction
3. **Visual Explanation**: A heatmap showing which parts of the X-ray influenced the decision

## How It Works

### Step 1: Training (One-time setup)
```bash
python main.py
```
This trains the Vision Transformer model on your dataset and saves it to `models/vit_model.pth`

### Step 2: Inference (For each new image)

**Option 1: Interactive Mode (Recommended)**
```bash
python predict.py
```

The system will prompt you for:
1. **Image path**: Enter the path to your chest X-ray
2. **Visual explanation**: Choose whether to generate a heatmap (y/n)
3. **Save location**: Where to save the explanation (optional)

**Example interaction:**
```
============================================================
🏥 RARE DISEASE DETECTION SYSTEM
   Vision Transformer-based Medical Image Analysis
============================================================

📸 Please provide the chest X-ray image:
   Enter image path: C:\Users\...\my_xray.jpg

🔍 Would you like a visual explanation (Grad-CAM++ heatmap)?
   (y/n): y

💾 Save explanation to (press Enter for default: results/explanation.png):
   Path: [Press Enter or type custom path]
```

**Option 2: Command-Line Mode**
```bash
python predict.py path/to/xray_image.jpg --explain results/my_explanation.png
```

### Step 3: Interpret Results

The system outputs:
```
🏥 Rare Disease Detection System
==================================================
📸 Analyzing image: my_xray.jpg

==================================================
🎯 PREDICTION RESULTS
==================================================
Diagnosis: Rare Disease (Pneumonia)  OR  Healthy
Confidence: XX.XX%
==================================================
```

**Understanding the Output:**
- **Diagnosis**: The predicted class
  - "Healthy": No disease detected
  - "Rare Disease (Pneumonia)": Potential pneumonia detected
- **Confidence**: Percentage (0-100%) indicating model certainty
  - >90%: High confidence
  - 70-90%: Moderate confidence
  - <70%: Low confidence (consult expert)

### Visual Explanation (Grad-CAM++)

If you use the `--explain` flag, the system generates a side-by-side comparison:
- **Left**: Original X-ray
- **Right**: Heatmap overlay
  - **Red/Yellow regions**: Areas the AI focused on for diagnosis
  - **Blue/Green regions**: Less important areas

## Technical Details

### Model Architecture
- **Base Model**: Vision Transformer (ViT-Base-Patch16-224)
- **Pre-training**: ImageNet-21k
- **Fine-tuning**: Chest X-ray dataset (Healthy vs Pneumonia)
- **Input Size**: 224x224 pixels
- **Output**: 2 classes (Binary classification)

### Performance Metrics
- **Validation Accuracy**: 99.0%
- **Training Loss**: 0.057 (final epoch)
- **Comparison**: Outperforms ResNet-50 baseline by 2.5%

### Preprocessing Pipeline
1. Convert image to RGB
2. Resize to 224x224
3. Normalize using ImageNet statistics
   - Mean: [0.485, 0.456, 0.406]
   - Std: [0.229, 0.224, 0.225]

## Example Workflow

```bash
# 1. Train the model (first time only)
python main.py

# 2. Test with a sample image
python predict.py data/real/rare_disease/person1000_bacteria_2931.jpeg --explain results/test.png

# 3. Run the demo
python demo.py
```

## Limitations

⚠️ **Important Disclaimers:**
1. This is a **research prototype**, not a medical diagnostic tool
2. Always consult qualified medical professionals for diagnosis
3. The model is trained on a specific dataset and may not generalize to all X-ray types
4. Confidence scores are probabilistic estimates, not certainties

## Troubleshooting

**Problem**: "No module named 'torch'"
- **Solution**: Install requirements: `pip install -r requirements.txt`

**Problem**: "No saved model found"
- **Solution**: Run `python main.py` first to train and save the model

**Problem**: "Image not found"
- **Solution**: Check the file path is correct and the image exists

**Problem**: Low confidence predictions
- **Solution**: Ensure the input image is a chest X-ray (not other body parts)

## API Usage (For Developers)

You can also use the prediction function programmatically:

```python
from predict import predict_disease

# Make prediction
prediction, confidence, class_name = predict_disease(
    image_path="my_xray.jpg",
    model_path="models/vit_model.pth",
    save_explanation_path="results/explanation.png"
)

print(f"Prediction: {class_name} ({confidence:.2f}% confidence)")
```

## Future Enhancements

Potential improvements for production deployment:
1. **Web Interface**: Flask/FastAPI web app for easy upload
2. **Batch Processing**: Analyze multiple images at once
3. **Multi-class**: Detect multiple disease types
4. **Uncertainty Quantification**: Bayesian deep learning for better confidence estimates
5. **DICOM Support**: Handle medical imaging standard formats
