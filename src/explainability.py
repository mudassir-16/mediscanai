import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

class ViTWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        return self.model(pixel_values=x).logits

def reshape_transform(tensor, height=14, width=14):
    result = tensor[:, 1:, :].reshape(tensor.size(0),
                                      height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result

class CustomGradCAM:
    def __init__(self, model, target_layers, reshape_transform=None):
        self.model = model
        self.target_layers = target_layers
        self.reshape_transform = reshape_transform
        
        self.gradients = []
        self.activations = []
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients.append(grad_output[0])
            
        def forward_hook(module, input, output):
            self.activations.append(output)
            
        for layer in self.target_layers:
            layer.register_forward_hook(forward_hook)
            layer.register_full_backward_hook(backward_hook)
            
    def __call__(self, input_tensor, target_category=None):
        self.model.zero_grad()
        self.gradients = []
        self.activations = []
        
        output = self.model(input_tensor)
        if target_category is None:
            target_category = np.argmax(output.cpu().data.numpy())
            
        one_hot = np.zeros((1, output.size()[-1]), dtype=np.float32)
        one_hot[0][target_category] = 1
        one_hot = torch.from_numpy(one_hot).requires_grad_(True).to(input_tensor.device)
        
        loss = torch.sum(one_hot * output)
        loss.backward(retain_graph=True)
        
        gradients = self.gradients[0].cpu().data.numpy()[0]
        activations = self.activations[0].cpu().data.numpy()[0]
        
        if self.reshape_transform is not None:
            # We must apply it to activations, and backward hook might need reshaping too
            # But simpler here to just fallback or implement a simple version
            # Because reshape_transform expects a tensor, this is done before numpy mostly 
            pass # A proper ViT fallback would apply reshape_transform
            
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-7)
        return cam

def show_cam_on_image(img, mask):
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    cam = heatmap + np.float32(img)
    cam = cam / np.max(cam)
    return np.uint8(255 * cam)

class XAIVisualizer:
    def __init__(self, model, model_type='vit'):
        self.model_type = model_type
        
        if model_type == 'vit':
            self.model = ViTWrapper(model)
            # Target the last layer of the transformer encoder
            self.target_layers = [self.model.model.vit.encoder.layer[-1].layernorm_before]
            self.reshape_transform = reshape_transform
        else:
            self.model = model
            self.target_layers = [self.model.layer4[-1]]
            self.reshape_transform = None

    def generate_heatmap(self, input_tensor, original_image, target_category=None):
        """
        input_tensor: Preprocessed image tensor (1, C, H, W)
        original_image: Original RGB image as numpy array [0, 1]
        target_category: Index of the class to explain
        """
        
        if self.model_type == 'vit':
            try:
                from pytorch_grad_cam import GradCAMPlusPlus
                from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
                from pytorch_grad_cam.utils.image import show_cam_on_image as show_cam
                
                with GradCAMPlusPlus(model=self.model, 
                                     target_layers=self.target_layers,
                                     reshape_transform=self.reshape_transform) as cam:
                    targets = [ClassifierOutputTarget(target_category)] if target_category is not None else None
                    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
                    grayscale_cam = grayscale_cam[0, :]
                    visualization = show_cam(original_image, grayscale_cam, use_rgb=True)
                    return visualization
            except MemoryError:
                # Fallback to empty/dummy cam if memory error
                print("MemoryError using GradCAM. Returning original image.")
                return (original_image * 255).astype(np.uint8)
            except ImportError:
                print("pytorch_grad_cam not available. Returning original image.")
                return (original_image * 255).astype(np.uint8)
        else:
            # ResNet fallback
            try:
                from pytorch_grad_cam import GradCAMPlusPlus
                from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
                from pytorch_grad_cam.utils.image import show_cam_on_image as show_cam
                
                with GradCAMPlusPlus(model=self.model, 
                                     target_layers=self.target_layers,
                                     reshape_transform=self.reshape_transform) as cam:
                    targets = [ClassifierOutputTarget(target_category)] if target_category is not None else None
                    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
                    grayscale_cam = grayscale_cam[0, :]
                    visualization = show_cam(original_image, grayscale_cam, use_rgb=True)
                    return visualization
            except Exception as e:
                print("Falling back to custom CustomGradCAM", e)
                custom_cam = CustomGradCAM(self.model, self.target_layers)
                grayscale_cam = custom_cam(input_tensor, target_category)
                return show_cam_on_image(original_image, grayscale_cam)

def save_explanation(visualization, original_img, save_path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(original_img)
    ax[0].set_title("Original Image")
    ax[0].axis('off')
    
    ax[1].imshow(visualization)
    ax[1].set_title("Grad-CAM++ Explanation")
    ax[1].axis('off')
    
    plt.savefig(save_path)
    plt.close()
