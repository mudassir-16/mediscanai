# Rare Disease Detection: Vision Transformer & Diffusion Model

This project implements a research-oriented prototype for detecting rare diseases from medical images using advanced AI techniques.

   ```

## Usage
1. **Prepare Data**: Place your medical images in `data/real/` structured by class folders (e.g., `data/real/healthy/` and `data/real/rare_disease/`).
2. **Train Models**:
   ```bash
   python main.py
   ```
   *Note: On the first run, it will create dummy data if none is found.*
   
3. **Predict on New Images** (Interactive Mode):
   ```bash
   python predict.py
   ```
   Simply run the script and follow the prompts:
   - Enter the path to your chest X-ray image
   - Choose whether to generate a visual explanation
   - View the diagnosis and confidence score
   
   Or use command-line mode:
   ```bash
   python predict.py path/to/xray.jpg --explain results/explanation.png
   ```
   
4. **Web Interface (New!)**:
   Launch the user-friendly web interface:
   ```bash
   python app.py
   ```
   Or simply double-click `run_app.bat` on Windows.
   Then open `http://localhost:5000` in your browser.

5. **Run Demo**:
   ```bash
   python demo.py
   ```

## Example Output
```
🏥 Rare Disease Detection System
==================================================
📸 Analyzing image: data/real/rare_disease/person1000_bacteria_2931.jpeg

==================================================
🎯 PREDICTION RESULTS
==================================================
Diagnosis: Rare Disease (Pneumonia)
Confidence: 98.75%
==================================================

⚠️  ALERT: Potential rare disease detected!
   Recommendation: Consult with a medical professional
```

## Customization
- To change the pre-trained diffusion model, update `model_id` in `src/generator.py`.
- To adjust classification targets, modify `num_classes` in `main.py`.
- SSIM threshold can be adjusted in `src/validator.py`.

## Technology Stack
- **Languages**: Python
- **Frameworks**: PyTorch, Hugging Face (Transformers, Diffusers)
- **XAI**: Grad-CAM++
- **Metrics**: Accuracy, Precision, Recall, F1-Score, SSIM

---
*Created as a Mini Project Prototype.*
