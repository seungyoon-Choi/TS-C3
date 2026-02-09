import torch
import torch.nn as nn

from .layers.basics import *
from .layers.attention import *

class Variable(nn.Module):
    def __init__(self, n_levels, idx_container, d_model,
                 en_layers, n_heads, d_ff, pool_layers,
                 res_attn=False, pre_norm=False, store_attn=False, norm='LayerNorm', 
                 dropout=0.2, head_dropout=0.2, attn_dropout=0., act='gelu'):
        super().__init__()
        self.n_levels = n_levels

        self.embd_list = nn.ModuleList([
            Codebook(idx_container[i], d_model, dropout) for i in range(n_levels)
        ])
        self.encoder = VariableEncoder(d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=en_layers,
                                    norm=norm, attn_dropout=attn_dropout, dropout=dropout,
                                    pre_norm=pre_norm, act=act, res_attn=res_attn, store_attn=store_attn)
        self.pooler = PoolHead(n_layers=pool_layers, n_levels=n_levels, dropout=head_dropout, d_model=d_model)

    def forward(self, embd_ids, seq_embds, key_padding_mask):
        per_level = [
            self.embd_list[i](embd_ids[:,i]) for i in range(self.n_levels)
        ]
        embds = torch.stack(per_level, dim=1)     
        embd = self.pooler(embds)              

        return embd
    
    def negative_forward(self, neg_embd_ids, seq_embds, key_padding_mask):
        bs, n_levels, n_neg = neg_embd_ids.shape
        d_model = seq_embds.shape[-1]

        seq_embds = seq_embds.unsqueeze(1).expand(-1,n_neg,-1,-1).reshape(bs*n_neg,-1,d_model)
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(1).expand(-1,n_neg,-1).reshape(bs*n_neg,-1)

        per_level = [
            self.embd_list[i].codebook(neg_embd_ids[:,i]) for i in range(n_levels)
        ]
        neg_embds = torch.stack(per_level, dim=-2).view(-1, n_levels, d_model)
        neg_embd = self.pooler(neg_embds)
        neg_embd = neg_embd.reshape(bs, n_neg, d_model)

        return neg_embd

class Codebook(nn.Module):
    def __init__(self, shown_idx, d_model, dropout):
        super().__init__()
        
        self.max_idx = max(shown_idx).item()
        self.shown_idx = torch.tensor(shown_idx)
        self.codebook = nn.Embedding(self.max_idx+2, d_model, padding_idx=-1)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, embd_ids):
        mask = (embd_ids > self.max_idx) | ~torch.isin(embd_ids, self.shown_idx.to(embd_ids.device))
        embd_ids = torch.where(mask, self.max_idx+1, embd_ids)

        return self.codebook(embd_ids)
    
class PoolHead(nn.Module):
    def __init__(self, n_layers, n_levels, dropout, d_model):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_levels, n_levels),
                nn.LayerNorm(n_levels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ) for _ in range(n_layers-1)])
        
        self.layers.append(nn.Linear(n_levels, 1))

    def forward(self, embds):
        embds = embds.permute(0, 2, 1)
        for block in self.layers: embds = block(embds)
        embds = embds.permute(0, 2, 1)

        embd = embds.squeeze()

        return embd
    
class VariableEncoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, n_layers,
                 norm, attn_dropout, dropout,
                 pre_norm, act, res_attn, store_attn):
        
        super().__init__()

        self.layers = nn.ModuleList([EncoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                                                  norm=norm, attn_dropout=attn_dropout, dropout=dropout,
                                                  pre_norm=pre_norm, act=act, res_attn=res_attn, store_attn=store_attn) for _ in range(n_layers)])
        self.res_attn = res_attn

    def forward(self, target, src, key_padding_mask):
        if self.res_attn:
            scores = None
            for block in self.layers: target, scores = block(target, src, key_padding_mask, scores)
        else:
            for block in self.layers: target = block(target, src, key_padding_mask)

        return target
    
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff,
                 norm, attn_dropout, dropout,
                 pre_norm, act, res_attn, store_attn,
                 bias=True):

        super().__init__()
        assert not d_model%n_heads, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        d_k = d_model // n_heads
        d_v = d_model // n_heads

        # Multi-Head attention
        self.res_attn = res_attn
        self.cross_attn = MultiheadAttention(d_model, n_heads, d_k, d_v, attn_dropout=attn_dropout, proj_dropout=dropout, res_attn=res_attn)

        # Add & Norm
        self.dropout_attn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_attn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
        else:
            self.norm_attn = nn.LayerNorm(d_model)

        # Position-wise Feed-Forward
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff, bias=bias),
                                get_activation_fn(act),
                                nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model, bias=bias))

        # Add & Norm
        self.dropout_ffn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_ffn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
        else:
            self.norm_ffn = nn.LayerNorm(d_model)

        self.pre_norm = pre_norm
        self.store_attn = store_attn

    def forward(self, target, src, key_padding_mask, prev=None):
        """
        target: [bs, n_levels, d_model]
        src: [bs, patch_num+1, d_model]
        """
        # Multi-Head attention sublayer
        if self.pre_norm:
            target = self.norm_attn(target)
        ## Multi-Head attention
        if self.res_attn:
            target2, attn, scores = self.cross_attn(target, src, src, prev, key_padding_mask=key_padding_mask)
        else:
            target2, attn = self.cross_attn(target, src, src, key_padding_mask=key_padding_mask)
        if self.store_attn:
            self.attn = attn
        ## Add & Norm
        target = target + self.dropout_attn(target2) # Add: residual connection with residual dropout
        if not self.pre_norm:
            target = self.norm_attn(target)

        # Feed-forward sublayer
        if self.pre_norm:
            target = self.norm_ffn(target)
        ## Position-wise Feed-Forward
        target2 = self.ff(target)
        ## Add & Norm
        target = target + self.dropout_ffn(target2) # Add: residual connection with residual dropout
        if not self.pre_norm:
            target = self.norm_ffn(target)

        if self.res_attn:
            return target, scores
        else:
            return target