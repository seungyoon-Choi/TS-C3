import torch
import torch.nn as nn
import torch.nn.functional as F

class ResMLPBlock(nn.Module):
    def __init__(self, dim, hidden_dim=None, dropout=0.1):
        super().__init__()
        hidden_dim = hidden_dim or dim * 2
        
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return x + self.net(self.norm(x))

class DeltaEncoder(nn.Module):
    def __init__(self, emb_dim, cat_dim, delta_dim, class_dim, hidden_dim=256):
        super().__init__()
        input_dim = (emb_dim * 2) + cat_dim + class_dim
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(
            ResMLPBlock(hidden_dim),
            ResMLPBlock(hidden_dim)
        )
        self.output_proj = nn.Linear(hidden_dim, delta_dim)

    def forward(self, z_norm, z_abn, z_cat, z_class):
        x = torch.cat([z_norm, z_abn, z_cat, z_class], dim=1)
        x = self.input_proj(x)
        x = self.blocks(x)
        delta = self.output_proj(x)
        return delta


class DeltaDecoder(nn.Module):
    def __init__(self, emb_dim, cat_dim, delta_dim, class_dim, hidden_dim=256):
        super().__init__()
        
        input_dim = emb_dim + delta_dim + cat_dim + class_dim
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(
            ResMLPBlock(hidden_dim),
            ResMLPBlock(hidden_dim)
        )
        self.output_proj = nn.Linear(hidden_dim, emb_dim)
        
        self.final_scale = nn.Parameter(torch.zeros(1))

    def forward(self, z_norm, delta, z_cat, z_class):
        x = torch.cat([z_norm, delta, z_cat, z_class], dim=1)
        
        x = self.input_proj(x)
        x = self.blocks(x)
        offset = self.output_proj(x)
        
        z_abn_hat = z_norm + offset
        z_abn_hat = F.normalize(z_abn_hat, p=2, dim=1)
        
        return z_abn_hat


class DeltaModel(nn.Module):
    def __init__(self, emb_dim=128, cat_dim=32, delta_dim=64, class_dim=128):
        super().__init__()
        self.encoder = DeltaEncoder(emb_dim, cat_dim, delta_dim, class_dim)
        self.decoder = DeltaDecoder(emb_dim, cat_dim, delta_dim, class_dim)

    def forward(self, z_norm, z_abn, z_cat, z_class):
        delta = self.encoder(z_norm, z_abn, z_cat, z_class)
        z_abn_hat = self.decoder(z_norm, delta, z_cat, z_class)
        return z_abn_hat, delta