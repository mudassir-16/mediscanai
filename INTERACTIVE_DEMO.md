# Interactive Mode Demo

## How to Use the System

### Step 1: Simply run the prediction script
```bash
python predict.py
```

### Step 2: Follow the interactive prompts

The system will guide you through:

```
============================================================
🏥 RARE DISEASE DETECTION SYSTEM
   Vision Transformer-based Medical Image Analysis
============================================================

📸 Please provide the chest X-ray image:
   Enter image path: data/real/rare_disease/person1000_bacteria_2931.jpeg

🔍 Would you like a visual explanation (Grad-CAM++ heatmap)?
   (y/n): y

💾 Save explanation to (press Enter for default: results/explanation.png):
   Path: 

============================================================
🔬 ANALYZING IMAGE...
============================================================

✓ Loaded trained model from models/vit_model.pth

🔍 Generating visual explanation (Grad-CAM++)...
✓ Explanation saved to results/explanation.png

============================================================
🎯 PREDICTION RESULTS
============================================================

   📋 Diagnosis: Rare Disease (Pneumonia)
   📊 Confidence: 98.75%
   🎚️  Confidence Level: High

============================================================

⚠️  ALERT: Potential rare disease detected!
   📌 Recommendation: Consult with a medical professional
   ⚕️  This is a screening tool, not a diagnostic device

============================================================
✓ Analysis complete!
✓ Visual explanation saved to: results/explanation.png
============================================================
```

## Key Features

✅ **No coding required** - Just run and follow prompts
✅ **User-friendly** - Clear instructions at each step  
✅ **Flexible paths** - Works with any valid file path
✅ **Optional explanations** - Choose whether to generate heatmaps
✅ **Error handling** - Clear error messages if something goes wrong

## Tips

1. **Copy-paste paths**: You can copy the full path from File Explorer
2. **Drag and drop**: In some terminals, you can drag a file to get its path
3. **Relative paths**: You can use relative paths like `data/real/healthy/image.jpg`
4. **Press Enter for defaults**: When asked for save location, just press Enter to use the default

## Example Paths

Windows:
```
C:\Users\YourName\Desktop\xray.jpg
data\real\rare_disease\person1000_bacteria_2931.jpeg
```

The system handles both forward slashes (/) and backslashes (\).
