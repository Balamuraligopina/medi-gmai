import torch
import torch.nn.functional as F
import numpy as np
import cv2

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.model.eval()
        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(image_tensor=input_tensor, text_input_ids=None, text_attention_mask=None)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        target_output = output[0, class_idx]
        target_output.backward(retain_graph=True)

        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]

        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        
        return cam, output.detach().cpu().numpy()

def generate_text_justification(text_attention_scores, tokens):
    """
    Generates a textual justification based on attention scores.
    (Simplified for demonstration)
    """
    # In a real model, you would extract attention scores from the transformer
    # Here, we will just simulate it by picking important words
    important_words = ["fever", "cough", "opacities", "pneumonia"]
    return f"The model focused on keywords like '{', '.join(important_words)}' to arrive at the diagnosis."