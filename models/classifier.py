import torch
import torch.nn as nn

from .layers.basics import *
from .layers.attention import *

class ClassificationHead(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.num_classes = args.num_classes

        self.model = MLPHead(args.n_levels, args.d_model, args.cn_layers, self.num_classes)

    def forward(self, v_embds, z, k_mask):
        return self.model(v_embds, z, k_mask)

class MLPHead(nn.Module):
    def __init__(self, n_levels, d_model, n_layers, num_classes, dropout=0.2):
        super().__init__()

        d_layer = (n_levels+1) * d_model

        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_layer, d_layer),
                nn.LayerNorm(d_layer),
                nn.ReLU(),
                nn.Dropout(dropout)
            ) for _ in range(n_layers)])
        
        self.layers.append(nn.Linear(d_layer, num_classes))

    def forward(self, v_embds, z, k_mask):
        v_embds = v_embds.flatten(start_dim=1)
        x = torch.cat([v_embds, z], dim=1)

        x = torch.flatten(x, start_dim=1)
        
        for block in self.layers: x = block(x)

        logits = x

        return logits
