import sys
import os

# Workaround for shadowing matplotlib.py in the system path
shadowing_path = r'C:\Users\MOHAMMED MUZAMMIL\AppData\Local\Programs\Python\Python310'
if shadowing_path in sys.path:
    sys.path.remove(shadowing_path)
    sys.path.append(shadowing_path)

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import base64
from io import BytesIO
import traceback
import subprocess
import threading
from generate_report import create_report

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Global model variables
model_vit = None
model_resnet = None
device = None

def load_models():
    """Load both trained models"""
    global model_vit, model_resnet, device
    
    import torch
    from src.classifier import DiseaseClassifier

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load ViT
    if model_vit is None:
        vit_path = 'models/vit_model.pth'
        if os.path.exists(vit_path):
            clf = DiseaseClassifier(model_type='vit', num_classes=2)
            model_vit = clf.get_model()
            model_vit.load_state_dict(torch.load(vit_path, map_location=device))
            model_vit.to(device)
            model_vit.eval()
    
    # Load ResNet
    if model_resnet is None:
        resnet_path = 'models/resnet_model.pth' # We need to make sure main.py saves this
        if os.path.exists(resnet_path):
            clf = DiseaseClassifier(model_type='resnet', num_classes=2)
            model_resnet = clf.get_model()
            model_resnet.load_state_dict(torch.load(resnet_path, map_location=device))
            model_resnet.to(device)
            model_resnet.eval()
    
    return model_vit, model_resnet, device

def preprocess_image(image):
    """Preprocess PIL image for model"""
    from torchvision import transforms
    from PIL import Image
    import numpy as np

    original_img = image.resize((224, 224))
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(image).unsqueeze(0)
    img_array = np.array(original_img) / 255.0
    
    return input_tensor, img_array, original_img

def image_to_base64(image):
    """Convert PIL image to base64 string"""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/favicon.ico')
def favicon():
    """Handle favicon requests to avoid 404s"""
    return '', 204

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    import torch
    from src.explainability import XAIVisualizer
    try:
        # Check if models are loaded
        m_vit, m_resnet, device = load_models()
        
        # Determine which model to use
        model_type = request.form.get('model_type', 'vit')
        
        if model_type == 'vit':
            model = m_vit
        else:
            model = m_resnet

        if model is None:
            return jsonify({
                'success': False,
                'error': f'Model {model_type} not found. Please train models first.'
            })
        
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        # Read and preprocess image
        image = Image.open(file.stream).convert('RGB')
        input_tensor, img_array, original_img = preprocess_image(image)
        input_tensor = input_tensor.to(device)
        
        # Make prediction
        with torch.no_grad():
            if model_type == 'vit':
                outputs = model(pixel_values=input_tensor).logits
            else:
                outputs = model(input_tensor)
                
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            prediction = predicted.item()
            confidence_pct = confidence.item() * 100
        
        # Class names
        class_names = ['Healthy', 'Rare Disease (Pneumonia)']
        
        # Generate explanation
        visualizer = XAIVisualizer(model, model_type=model_type)
        visualization = visualizer.generate_heatmap(input_tensor, img_array, target_category=prediction)
        
        # Convert images to base64
        original_b64 = image_to_base64(original_img)
        
        # Ensure visualization is uint8
        if visualization.dtype != np.uint8:
            visualization = (visualization * 255).astype(np.uint8) if visualization.max() <= 1.0 else visualization.astype(np.uint8)
            
        explanation_img = Image.fromarray(visualization)
        explanation_b64 = image_to_base64(explanation_img)
        
        # Determine confidence level
        if confidence_pct >= 90:
            conf_level = "High"
            conf_color = "#10b981"
        elif confidence_pct >= 70:
            conf_level = "Moderate"
            conf_color = "#f59e0b"
        else:
            conf_level = "Low"
            conf_color = "#ef4444"
        
        return jsonify({
            'success': True,
            'prediction': class_names[prediction],
            'confidence': round(confidence_pct, 2),
            'confidence_level': conf_level,
            'confidence_color': conf_color,
            'is_disease': prediction == 1,
            'model_name': "Vision Transformer" if model_type == 'vit' else "ResNet-18 (Baseline)",
            'original_image': original_b64,
            'explanation_image': explanation_b64
        })
        
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        print(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': f'Error processing image: {str(e)}'
        })



@app.route('/health')
def health():
    """Health check endpoint"""
    m_vit, m_resnet, _ = load_models()
    return jsonify({
        'status': 'healthy',
        'vit_loaded': m_vit is not None,
        'resnet_loaded': m_resnet is not None
    })

@app.route('/run_training', methods=['POST'])
def run_training():
    """Run model training and metric generation in background"""
    try:
        def run_pipeline():
            print("Starting background training pipeline...")
            subprocess.run([sys.executable, "main.py"], check=True)
            print("Training complete. Starting evaluation...")
            subprocess.run([sys.executable, "visualize_quality.py"])
            print("Evaluation complete. Generating report...")
            subprocess.run([sys.executable, "generate_report.py"])
            print("Pipeline finished entirely.")
        
        thread = threading.Thread(target=run_pipeline)
        thread.daemon = True
        thread.start()
        
        return jsonify({"success": True, "message": "Training pipeline started in background. Check server console for progress."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/generate_report', methods=['POST'])
def api_generate_report():
    """Generate the research report"""
    try:
        create_report()
        return jsonify({"success": True, "message": "Report successfully generated as RESEARCH_REPORT.md"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/get_report', methods=['GET'])
def get_report():
    """Fetch the generated research report content"""
    try:
        if not os.path.exists('RESEARCH_REPORT.md'):
            return jsonify({"success": False, "error": "Report not found. Please generate it first."})
        with open('RESEARCH_REPORT.md', 'r', encoding='utf-8') as f:
            content = f.read()
        return jsonify({"success": True, "content": content})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/get_metrics')
def get_metrics():
    """Get paths to available metric visualizations"""
    metrics = {
        'vit_metrics': 'metrics_vit.png',
        'resnet_metrics': 'metrics_resnet.png',
        'vit_curves': 'advanced_curves_vit.png',
        'resnet_curves': 'advanced_curves_resnet.png',
        'synthetic_validation': 'synthetic_validation.png'
    }
    
    available = {}
    for key, filename in metrics.items():
        filepath = os.path.join(app.config['RESULTS_FOLDER'], filename)
        if os.path.exists(filepath):
            available[key] = f"/results/{filename}"
            
    return jsonify({"success": True, "metrics": available})

@app.route('/results/<path:filename>')
def serve_results(filename):
    """Serve files from the results directory"""
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏥 RARE DISEASE DETECTION WEB APPLICATION")
    print("="*60)
    print("\n🚀 Starting Flask server...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("\n⚠️  Make sure you have trained the model first (python main.py)")
    print("="*60 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000)
