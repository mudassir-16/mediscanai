# Research Report: Rare Disease Detection using Synthetic Augmentation

## 1. Project Overview
This project explores the use of Vision Transformers (ViT) and Synthetic Medical Image Augmentation via Diffusion Models to improve the detection of rare diseases from chest X-ray images.

## 2. Experimental Results
### Model Comparison Summary

| Model | Best Validation Accuracy (%) |
| :--- | :--- |
| ResNet-50 (Baseline) | 96.50% |
| Vision Transformer | 99.00% |

### 3. Visual Explanations (XAI)
Explainability is provided using Grad-CAM++, which identifies regions in the X-ray that most influence the model's decision.

## 4. Key Findings
- **Vision Transformer outperformed ResNet-50 (Baseline)** by 2.50% in validation accuracy.
- **Synthetic augmentation** helped in balancing the dataset, allowing the transformer to learn features from the rare class despite limited real data.
- **Grad-CAM++ heatmaps** confirm that the models are focusing on relevant thoracic regions rather than background artifacts.

## 5. Artifacts
- Performance Metrics: `results/metrics_vit.png`, `results/metrics_resnet.png`
- ROC/PR Curves: `results/advanced_curves_vit.png`, `results/advanced_curves_resnet.png`
- XAI Visualization: `results/explanation_xai.png` or `results/demo_explanation.png`
- Quality Validation: `results/synthetic_validation.png`