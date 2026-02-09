import torch
from torch import nn
from torch import Tensor

from .layers.pos_encoding import *
from .layers.basics import *
from .layers.attention import *
from utils.mask import *

class PatchTST(nn.Module):
    def __init__(self, num_patch, patch_len, tst_flag, mask_scheme, mask_ratio,
                 d_model, n_layers, n_heads, use_rope, d_ff,
                 res_attn=False, pre_norm=False, store_attn=False,
                 norm='LayerNorm', attn_dropout=0.,
                 pe='zeros', learn_pe=True, head_dropout=0.2, dropout=0.2, act='gelu'):

        super().__init__()

        self.cls = nn.Parameter(torch.randn(d_model))

        if mask_scheme == 'zero_out_aft_patch':
            self.mask_token = nn.Parameter(torch.zeros(1,1,d_model), requires_grad=False)
        elif mask_scheme == 'mask_token':
            self.mask_token = nn.Parameter(torch.randn(1,1,d_model))
        elif mask_scheme == 'zero_out_bf_patch':
            self.mask_token = None
        else:
            raise NotImplementedError

        self.tst_flag = tst_flag
        self.backbone = PatchTSTEncoder(num_patch, patch_len=patch_len, mask_ratio=mask_ratio,
                                        n_layers=n_layers, d_model=d_model, n_heads=n_heads, use_rope=use_rope, d_ff=d_ff,
                                        res_attn=res_attn, pre_norm=pre_norm, 
                                        store_attn=store_attn, attn_dropout=attn_dropout,
                                        pe=pe, learn_pe=learn_pe, dropout=dropout, act=act, norm=norm)
        
        if self.tst_flag:
            self.head = ProjectionHead(d_model, patch_len, head_dropout)

    def forward(self, z, key_padding_mask):  
        """
        z: [bs, n_vars, num_patch, patch_len]
        """
        
        bs, n_vars, num_patch, patch_len = z.shape
        z = z.view(bs * n_vars, num_patch, patch_len)

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.repeat_interleave(n_vars, dim=0)

        z, mask = self.backbone(z, self.cls, self.mask_token, key_padding_mask)
        
        cls, z = z[:, 0], z[:, 1:] 

        if self.tst_flag:
            z = self.head(z) # [bs * n_vars, num_patch, patch_len]

        cls = cls.view(bs, n_vars, -1)
        cls = cls.mean(dim=1) 
        z = z.view(bs, n_vars, num_patch, -1)
        
        if mask is not None:
            mask = mask.view(bs, n_vars, num_patch)

        return cls, z, mask

class ProjectionHead(nn.Module):
    def __init__(self, d_model, patch_len, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model, patch_len)

    def forward(self, x):
        """
        x: [bs, d_model, num_patch]
        output: [bs, num_patch, patch_len]
        """

        x = self.linear(self.dropout(x))

        return x

class PatchTSTEncoder(nn.Module):
    def __init__(self, num_patch, patch_len, mask_ratio,
                 n_layers, d_model, n_heads, use_rope, d_ff,
                 res_attn, pre_norm, store_attn, pe, learn_pe,
                 dropout, act, norm, attn_dropout):
        
        super().__init__()

        self.mask_ratio = mask_ratio
        self.W_p = nn.Linear(patch_len, d_model)

        self.use_rope = use_rope
        if not self.use_rope:
            self.W_pos = positional_encoding(pe, learn_pe, 1+num_patch, d_model)

        self.dropout = nn.Dropout(dropout)

        self.encoder = TSTEncoder(d_model, n_heads, use_rope, d_ff=d_ff, n_layers=n_layers,
                                  norm=norm, attn_dropout=attn_dropout, dropout=dropout,
                                  pre_norm=pre_norm, act=act, res_attn=res_attn, store_attn=store_attn)
    
    def forward(self, x, cls, mask_token, key_padding_mask):
        """
        x: [bs, num_patch, patch_len]
        cls: [d_model, ]
        key_padding_mask: [bs, 1+num_patch], True for padding patches
        """

        if mask_token == None:
            x, mask_flag = random_masking(x, self.mask_ratio, key_padding_mask[:,1:])
            x = self.W_p(x)
        else:
            x, mask_flag = random_masking(self.W_p(x), self.mask_ratio, key_padding_mask[:,1:])
            x = torch.where(mask_flag[...,None], mask_token.expand_as(x), x)

        cls = cls[None,:].expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1)              # [bs, 1+num_patch, d_model]

        if not self.use_rope:
            x += self.W_pos

        x = self.dropout(x)
        x = self.encoder(x, key_padding_mask)

        return x, mask_flag

class TSTEncoder(nn.Module):
    def __init__(self, d_model, n_heads, use_rope, d_ff, n_layers,
                 norm, attn_dropout, dropout, 
                 pre_norm, act, res_attn, store_attn):
        
        super().__init__()

        self.layers = nn.ModuleList([TSTEncoderLayer(d_model=d_model, n_heads=n_heads, use_rope=use_rope, d_ff=d_ff,
                                                     norm=norm, attn_dropout=attn_dropout, dropout=dropout,
                                                     pre_norm=pre_norm, act=act, res_attn=res_attn, store_attn=store_attn) for _ in range(n_layers)])
        self.res_attn = res_attn

    def forward(self, src, key_padding_mask):
        
        if self.res_attn:
            scores = None
            for block in self.layers: src, scores = block(src, key_padding_mask, scores)
        else:
            for block in self.layers: src = block(src, key_padding_mask)

        return src
    
class TSTEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, use_rope, d_ff,
                 norm, attn_dropout, dropout,
                 pre_norm, act, res_attn, store_attn, 
                 bias=True):
        
        super().__init__()
        assert not d_model%n_heads, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        d_k = d_model // n_heads
        d_v = d_model // n_heads

        self.res_attn = res_attn
        self.self_attn = MultiheadAttention(d_model, n_heads, d_k, d_v, attn_dropout=attn_dropout, proj_dropout=dropout, res_attn=res_attn, use_rope=use_rope)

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

    def forward(self, src, key_padding_mask, prev=None):
        """
        src: tensor [bs, q_len, d_model]
        """
        # Multi-Head attention sublayer
        if self.pre_norm:
            src = self.norm_attn(src)
        ## Multi-Head attention
        if self.res_attn:
            src2, attn, scores = self.self_attn(src, src, src, prev, key_padding_mask=key_padding_mask)
        else:
            src2, attn = self.self_attn(src, src, src, key_padding_mask=key_padding_mask)
        if self.store_attn:
            self.attn = attn
        ## Add & Norm
        src = src + self.dropout_attn(src2) # Add: residual connection with residual dropout
        if not self.pre_norm:
            src = self.norm_attn(src)

        # Feed-forward sublayer
        if self.pre_norm:
            src = self.norm_ffn(src)
        ## Position-wise Feed-Forward
        src2 = self.ff(src)
        ## Add & Norm
        src = src + self.dropout_ffn(src2) # Add: residual connection with residual dropout
        if not self.pre_norm:
            src = self.norm_ffn(src)

        if self.res_attn:
            return src, scores
        else:
            return src