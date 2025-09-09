import torch
import torch.nn as nn
from transformers import ViTModel

class VisualEncoder(nn.Module):
    def __init__(self, vit_model_name='google/vit-base-patch16-224-in21k'):
        super(VisualEncoder, self).__init__()
        self.vit = ViTModel.from_pretrained(vit_model_name)
        # Freeze the weights to use it as a fixed feature extractor
        for param in self.vit.parameters():
            param.requires_grad = False

    def forward(self, pixel_values):
        return self.vit(pixel_values=pixel_values).last_hidden_state