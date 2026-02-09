import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch.fft

import lightning as L
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from sklearn.metrics import roc_auc_score, average_precision_score

from momentfm import MOMENTPipeline
from chronos import ChronosPipeline
from uni2ts.model.moirai import MoiraiModule
from transformers import AutoModelForCausalLM
import inspect



class Chronos(nn.Module):
    def __init__(self, model_name="amazon/chronos-t5-base"):
        super().__init__()
        
        self.pipeline = ChronosPipeline.from_pretrained(
            model_name,
            device_map="cpu", 
            torch_dtype=torch.float32,
        )
        
        self.pipeline.model.requires_grad_(False)
        self.pipeline.model.eval()
        
        self.tokenizer = self.pipeline.tokenizer
        self.t5_encoder = self.pipeline.model.model.encoder 
        self.hidden_dim = self.pipeline.model.model.config.d_model
        
        print(f"Loaded {model_name} with hidden dimension: {self.hidden_dim}")

    def forward(self, seq, mask=None):
        target_device = seq.device 

        if seq.dim() == 2: seq = seq.unsqueeze(1)
        b, c, l = seq.shape
        
        if mask is None: mask = torch.ones((b, l), device=target_device)
        if mask.dim() == 2: mask = mask.unsqueeze(1).expand(b, c, l)
            
        # Flatten
        flat_seq = seq.reshape(b * c, l)
        flat_mask = mask.reshape(b * c, l) # [B*C, 512]

        flat_seq_cpu = flat_seq.to('cpu')
        
        token_ids_cpu, _, _ = self.tokenizer.context_input_transform(flat_seq_cpu)
        token_ids = token_ids_cpu.to(target_device)
        
        seq_len_diff = token_ids.shape[1] - flat_mask.shape[1]
        
        if seq_len_diff > 0:
            pad_mask = torch.ones(
                (flat_mask.shape[0], seq_len_diff), 
                device=target_device, 
                dtype=flat_mask.dtype
            )
            attention_mask = torch.cat([flat_mask, pad_mask], dim=1)
        else:
            attention_mask = flat_mask

        encoder_outputs = self.t5_encoder(
            input_ids=token_ids,
            attention_mask=attention_mask 
        )
        flat_embeddings = encoder_outputs.last_hidden_state # [B*C, 513, Dim]
        
        flat_embeddings = flat_embeddings[:, :l, :] # [B*C, 512, Dim]

        embeddings = flat_embeddings.reshape(b, c, l, self.hidden_dim)
        expanded_mask = flat_mask.reshape(b, c, l).unsqueeze(-1)
        
        masked_embeddings = embeddings * expanded_mask 
        sum_embeddings = masked_embeddings.sum(dim=(1, 2))
        
        valid_token_count = expanded_mask.sum(dim=(1, 2))
        valid_token_count = torch.clamp(valid_token_count, min=1e-9)
        
        pooled_embedding = sum_embeddings / valid_token_count
        
        return pooled_embedding

import torch
import torch.nn as nn
import torch.nn.functional as F
from uni2ts.model.moirai import MoiraiModule

class Moirai(nn.Module):

    def __init__(self, model_name="Salesforce/moirai-1.0-R-base", patch_size=8, max_patch=128):
        super().__init__()

        # Load pretrained Moirai (frozen)
        self.model = MoiraiModule.from_pretrained(model_name)
        self.model.requires_grad_(False)
        self.model.eval()

        if not hasattr(self.model, "encoder"):
            raise RuntimeError("MoiraiModule has no attribute 'encoder'. Cannot capture encoder representations.")

        self.patch_size = int(patch_size)
        self.max_patch = int(max_patch)

        # Capture encoder output here
        self._last_h = None
        self.model.encoder.register_forward_hook(self._encoder_hook)

        # Expose representation dimension for downstream heads
        self.d_model = self._infer_d_model(self.model.encoder)

        print(f"[MoiraiEncoderRep] Loaded {model_name} | patch_size={self.patch_size} | max_patch={self.max_patch} | d_model={self.d_model}")

    @staticmethod
    def _infer_d_model(encoder: nn.Module) -> int:
        # Find a Linear/LayerNorm to infer encoder hidden size.
        for m in encoder.modules():
            if isinstance(m, nn.Linear):
                return int(m.in_features)
            if isinstance(m, nn.LayerNorm):
                ns = m.normalized_shape
                if isinstance(ns, (tuple, list)):
                    return int(ns[0])
                return int(ns)
        raise RuntimeError("Could not infer encoder hidden size (d_model).")

    def _encoder_hook(self, module, inp, out):
        # encoder output is typically a Tensor [B, time_len, d_model]
        self._last_h = out[0] if isinstance(out, (tuple, list)) else out

    @torch.no_grad()
    def forward(self, seq: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        device = seq.device

        if seq.dim() == 2:
            seq = seq.unsqueeze(1)
        if seq.dim() != 3:
            raise ValueError(f"seq must be [B,C,L] or [B,L]. Got {seq.shape}")

        b, c, l = seq.shape

        if mask is not None:
            if mask.dim() != 2 or mask.shape[0] != b or mask.shape[1] != l:
                raise ValueError(f"mask must be [B,L] matching seq length. Got mask={mask.shape}, seq={seq.shape}")

        ps = self.patch_size
        mp = self.max_patch

        rem = l % ps
        if rem != 0:
            pad_len = ps - rem
            seq = F.pad(seq, (0, pad_len), value=0.0)
            if mask is not None:
                mask = F.pad(mask, (0, pad_len), value=0)

        b, c, l = seq.shape
        num_patches = l // ps
        time_len = num_patches * c  # token length (patches × variates)

        x_ps = seq.view(b, c, num_patches, ps)
        x_ps = x_ps.permute(0, 2, 1, 3).reshape(b, time_len, ps).contiguous()

        target = torch.zeros((b, time_len, mp), device=device, dtype=seq.dtype)
        target[:, :, :ps] = x_ps

        if mask is None:
            m = torch.ones((b, l), device=device, dtype=torch.bool)  # [B,L]
        else:
            m = mask.to(device).bool()  # [B,L]

        m = m.unsqueeze(1).expand(b, c, l)

        m_ps = m.view(b, c, num_patches, ps)
        m_ps = m_ps.permute(0, 2, 1, 3).reshape(b, time_len, ps).contiguous()

        observed_mask = torch.zeros((b, time_len, mp), device=device, dtype=torch.bool)
        observed_mask[:, :, :ps] = m_ps

        time_id = torch.arange(num_patches, device=device).view(1, num_patches, 1).expand(b, num_patches, c).reshape(b, time_len)
        variate_id = torch.arange(c, device=device).view(1, 1, c).expand(b, num_patches, c).reshape(b, time_len)

        sample_id = torch.zeros((b, time_len), device=device, dtype=torch.long)
        prediction_mask = torch.zeros((b, time_len), device=device, dtype=torch.bool)
        patch_size = torch.full((b, time_len), ps, device=device, dtype=torch.long)

        self._last_h = None
        _ = self.model(
            target=target,
            observed_mask=observed_mask,
            sample_id=sample_id,
            time_id=time_id,
            variate_id=variate_id,
            prediction_mask=prediction_mask,
            patch_size=patch_size,
        )

        if self._last_h is None:
            raise RuntimeError("Encoder output was not captured. Encoder may not have been executed.")

        h = self._last_h  # [B, time_len, d_model]

        rep = h.mean(dim=1)  # [B, d_model]
        return rep


class TimeMoE(nn.Module):

    def __init__(self, model_name="Maple728/TimeMoE-50M", device_map="cpu", torch_dtype=None):
        super().__init__()

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.config.use_cache = False

        self.d_model = getattr(self.model.config, "hidden_size", None)
        if self.d_model is None:
            self.d_model = getattr(self.model.config, "n_embd", None)

    @staticmethod
    def _masked_mean_std(x: torch.Tensor, m: torch.Tensor, eps: float = 1e-6):

        m_f = m.to(x.dtype)
        denom = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean = (x * m_f).sum(dim=-1, keepdim=True) / denom
        var = ((x - mean) ** 2 * m_f).sum(dim=-1, keepdim=True) / denom
        std = torch.sqrt(var.clamp_min(eps))
        return mean, std

    @torch.no_grad()
    def forward(self, seq: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:

        if seq.dim() == 3:
            b, c, l = seq.shape
            x = seq.reshape(b * c, l)
            
            if mask is not None:
                m_bool = mask.unsqueeze(1).repeat(1, c, 1).reshape(b * c, l).bool()
            else:
                m_bool = torch.ones_like(x, dtype=torch.bool)
                
        elif seq.dim() == 2:
            b, l = seq.shape
            c = 1
            x = seq # [B, L]
            if mask is not None:
                m_bool = mask.bool()
            else:
                m_bool = torch.ones_like(x, dtype=torch.bool)
        else:
            raise ValueError(f"seq must be [B,C,L] or [B,L]. Got {seq.shape}")

        device = next(self.model.parameters()).device
        x = x.to(device)
        m_bool = m_bool.to(device)
        attn = m_bool.long() # Attention Mask (1=Valid, 0=Pad)

        mean, std = self._masked_mean_std(x, m_bool)
        x_norm = (x - mean) / std  # [B*C, L]

        out = None
        try:
            out = self.model(
                x_norm,
                attention_mask=attn,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
        except TypeError:
            out = self.model(
                input_ids=x_norm,
                attention_mask=attn,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False
            )

        if not hasattr(out, "hidden_states") or out.hidden_states is None:
            raise RuntimeError("Model output has no hidden_states.")

        h = out.hidden_states[-1]  # Last layer output: [B*C, L, d_model]

        if self.d_model is None:
            self.d_model = h.shape[-1]

        w = m_bool.unsqueeze(-1).to(h.dtype)  # [B*C, L, 1]
        denom = w.sum(dim=1).clamp_min(1.0)   # [B*C, 1]
        
        rep_flat = (h * w).sum(dim=1) / denom 

        rep_multi = rep_flat.view(b, c, self.d_model)
        
        rep = rep_multi.mean(dim=1)

        return rep



class TSTEncoder(nn.Module):
    def __init__(self, c_in, d_model, max_len, n_heads, d_ff, n_layers, mask_ratio, dropout=0.1):
        super(TSTEncoder, self).__init__()
        
        self.input_projection = nn.Linear(c_in, d_model)
        
        self.pos_enc = nn.Parameter(torch.zeros(max_len, d_model))
        
        # Dropout
        self.dropout = nn.Dropout(dropout)

        self.d_model = d_model
        self.mask_ratio = mask_ratio
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_ff, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.projection_head = nn.Linear(d_model, c_in)

    def forward(self, x, padding_mask=None):
        x = x.permute(0, 2, 1)
        bs, seq_len, c_in = x.shape
        rand = torch.rand(bs, seq_len, device=x.device)
        rand = rand.masked_fill(~padding_mask.bool(), 1.0)

        mask = rand < self.mask_ratio

        mask_expanded = mask.unsqueeze(-1).expand_as(x)
        seq_masked = x.masked_fill(mask_expanded, 0)


        u = self.input_projection(seq_masked)
        
        u = u + self.pos_enc[:seq_len, :]
        
        u = self.dropout(u)

        t_mask = ~padding_mask.bool() if padding_mask is not None else None
        z = self.transformer_encoder(u, src_key_padding_mask=t_mask)

        if padding_mask is not None:
             mask_float = padding_mask.unsqueeze(-1).float() # [B, L, 1]
             cls = (z * mask_float).sum(dim=1) / (mask_float.sum(dim=1) + 1e-9)
        else:
             cls = z.mean(dim=1)

        z = self.projection_head(z)
        z = z.permute(0,2,1)
        mask_expanded = mask_expanded.permute(0, 2, 1)

        return cls, z, mask_expanded



class TS2VecEncoder(nn.Module):
    def __init__(self, c_in, d_model, hidden_dim=64, n_layers=10, kernel_size=3, dropout=0.1, mask_ratio=0.5):
        """
        [AAAI'22] TS2Vec with Hierarchical Contrastive Loss & Representation Output
        """
        super(TS2VecEncoder, self).__init__()
        self.c_in = c_in
        self.d_model = d_model
        self.mask_ratio = mask_ratio

        # 1. Input Projection
        self.input_projection = nn.Linear(c_in, hidden_dim)
        
        # 2. Dilated CNN Backbone
        self.net = nn.Sequential()
        for i in range(n_layers):
            dilation = 2 ** i
            self.net.add_module(
                f"layer_{i}", 
                DilatedConvBlock(hidden_dim, kernel_size, dilation, dropout)
            )
            
        # 3. Output Projection
        self.output_projection = nn.Linear(hidden_dim, d_model)

    def forward(self, x, padding_mask=None):
        x_perm = x.permute(0, 2, 1) 
        u = self.input_projection(x_perm) 

        z = self.encode(u.permute(0, 2, 1)) # [B, L, d_model]

        if padding_mask is not None:
            z_filled = z.masked_fill(~padding_mask.unsqueeze(-1).bool(), -1e9)
            cls, _ = z_filled.max(dim=1)
        else:
            cls, _ = z.max(dim=1)


        mask1 = self.generate_mask(x, padding_mask) # [B, L]
        u1 = u.masked_fill(mask1.unsqueeze(-1), 0)  # Apply Mask on Latent Vector
        z1 = self.encode(u1.permute(0, 2, 1))       # [B, L, d_model]

        mask2 = self.generate_mask(x, padding_mask)
        u2 = u.masked_fill(mask2.unsqueeze(-1), 0)
        z2 = self.encode(u2.permute(0, 2, 1))

        loss = self.hierarchical_contrastive_loss(z1, z2, padding_mask)
        
        return loss, cls, z

    def generate_mask(self, x, padding_mask):
        bs, _, seq_len = x.shape
        rand = torch.rand(bs, seq_len, device=x.device)
        if padding_mask is not None:
            rand = rand.masked_fill(~padding_mask.bool(), 1.0)
        mask = rand < self.mask_ratio # [B, L] (True=Masked)
        return mask

    def encode(self, u_masked):
        z_hidden = self.net(u_masked)
        
        z_hidden = z_hidden.permute(0, 2, 1)
        
        z = self.output_projection(z_hidden)
        return z

    def hierarchical_contrastive_loss(self, z1, z2, padding_mask=None, alpha=0.5, temporal_unit=0):
        loss = torch.tensor(0., device=z1.device)
        d = 0
        
        while z1.size(1) > 1:
            if alpha != 0:
                loss += alpha * self.instance_contrastive_loss(z1, z2)
            if alpha != 1:
                loss += (1 - alpha) * self.temporal_contrastive_loss(z1, z2)
            
            d += 1
            
            if z1.size(1) % 2 == 1:
                z1 = F.pad(z1, (0, 0, 0, 1))
                z2 = F.pad(z2, (0, 0, 0, 1))
            
            z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
            z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)

        if z1.size(1) == 1:
            if alpha != 0:
                loss += alpha * self.instance_contrastive_loss(z1, z2)
            d += 1
            
        return loss / d

    def instance_contrastive_loss(self, z1, z2):
        B, T = z1.size(0), z1.size(1)
        if B == 1: return z1.new_tensor(0.)
        
        z = torch.cat([z1, z2], dim=0)  # [2B, T, D]
        z = z.transpose(0, 1)           # [T, 2B, D]
        
        sim = torch.matmul(z, z.transpose(1, 2))  # [T, 2B, 2B]
        
        # Positive Pair: (i, i+B) and (i+B, i)
        logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
        logits += torch.triu(sim, diagonal=1)[:, :, 1:]
        logits = -F.log_softmax(sim, dim=-1)
        
        target = torch.arange(2 * B, device=z1.device)
        target[0:B] = torch.arange(B, 2 * B, device=z1.device)
        target[B:2 * B] = torch.arange(0, B, device=z1.device)
        
        loss = F.cross_entropy(sim.view(-1, 2*B), target.repeat(T))
        return loss

    def temporal_contrastive_loss(self, z1, z2):
        B, T = z1.size(0), z1.size(1)
        if T == 1: return z1.new_tensor(0.)
        
        z = torch.cat([z1, z2], dim=1)  # [B, 2T, D]
        sim = torch.matmul(z, z.transpose(1, 2))  # [B, 2T, 2T]
        
        target = torch.arange(2 * T, device=z1.device)
        target[0:T] = torch.arange(T, 2 * T, device=z1.device)
        target[T:2 * T] = torch.arange(0, T, device=z1.device)
        
        loss = F.cross_entropy(sim.view(-1, 2*T), target.repeat(B))
        return loss


class DilatedConvBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout):
        super(DilatedConvBlock, self).__init__()
        self.padding = (kernel_size - 1) * dilation
        
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=0, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=0, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        residual = x
        pad_left = self.padding // 2
        pad_right = self.padding - pad_left
        
        out = F.pad(x, (pad_left, pad_right))
        out = self.activation(out)
        out = self.conv1(out)
        out = self.dropout(out)
        
        out = F.pad(out, (pad_left, pad_right))
        out = self.activation(out)
        out = self.conv2(out)
        out = self.dropout(out)
        
        return out + residual


def masked_mean_pooling(x, mask):
    mask_expanded = mask.unsqueeze(-1).float() 
    x_masked = x * mask_expanded
    
    sum_x = x_masked.sum(dim=1) # [B, Hidden]
    
    lens = mask_expanded.sum(dim=1).clamp(min=1e-9)
    mean_x = sum_x / lens
    
    return mean_x

class TimeSeriesMLP(nn.Module):
    def __init__(self, c_in, d_model, num_classes, dropout=0.1):
        super(TimeSeriesMLP, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(c_in, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, seq, k_mask):
        x = seq.permute(0, 2, 1) 
        
        # 1. Point-wise MLP
        out = self.net(x) # [B, L, D]
        
        # 2. Masked Mean Pooling
        global_repr = masked_mean_pooling(out, k_mask) # [B, D]
        
        # 3. Classification
        logits = self.classifier(global_repr)
        return logits

class TimeSeriesLSTM(nn.Module):
    def __init__(self, c_in, hidden_dim, num_classes, n_layers=2, dropout=0.1):
        super(TimeSeriesLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=c_in,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, seq, k_mask):
        x = seq.permute(0, 2, 1) # [B, L, 1]
        
        lengths = k_mask.sum(dim=1).cpu()
        lengths = lengths.clamp(min=1)

        packed_input = pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        
        packed_output, (h_n, c_n) = self.lstm(packed_input)
        
        last_hidden = h_n[-1] # [B, Hidden]
        
        logits = self.classifier(last_hidden)
        return logits
    
class ResBlock1d(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock1d, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class TimeSeriesResNet(nn.Module):
    def __init__(self, c_in, d_model, num_classes):
        super(TimeSeriesResNet, self).__init__()
        
        self.initial_conv = nn.Sequential(
            nn.Conv1d(c_in, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        
        self.layer1 = ResBlock1d(64, 64, stride=1)
        self.layer2 = ResBlock1d(64, 128, stride=2)
        self.layer3 = ResBlock1d(128, d_model, stride=2)
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, seq, k_mask):
        mask_expanded = k_mask.unsqueeze(1).float() 
        x = seq * mask_expanded # [B, 1, L]
        
        # Forward Layers
        x = self.initial_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x) # [B, d_model, Reduced_L]
        
        # GAP & Classifier
        x = self.avg_pool(x) # [B, d_model, 1]
        x = x.squeeze(-1)    # [B, d_model]
        logits = self.classifier(x)
        
        return logits
    
class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=2):
        super(InceptionBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_kernels = num_kernels
        
        kernels = []
        for i in range(self.num_kernels):
            kernels.append(nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i))
        self.kernels = nn.ModuleList(kernels)

    def forward(self, x):
        res_list = []
        for i in range(self.num_kernels):
            res_list.append(self.kernels[i](x))
        res = torch.stack(res_list, dim=-1).mean(-1)
        return res

class TimesBlock(nn.Module):
    def __init__(self, seq_len, d_model, top_k=5, num_kernels=6):
        super(TimesBlock, self).__init__()
        self.seq_len = seq_len
        self.k = top_k
        
        self.conv = nn.Sequential(
            InceptionBlock(d_model, d_model, num_kernels),
            nn.GELU(),
            InceptionBlock(d_model, d_model, num_kernels)
        )

    def forward(self, x):
        B, T, N = x.size()
        x_fft = torch.fft.rfft(x.permute(0, 2, 1).contiguous(), dim=-1)
        
        frequency_list = abs(x_fft).mean(0).mean(0)
        frequency_list[0] = 0
        _, top_list = torch.topk(frequency_list, self.k)
        
        top_list = top_list.detach().cpu().numpy()
        avg_score = torch.zeros_like(x).to(x.device)
        
        for i in range(self.k):
            period = self.seq_len // top_list[i]
            
            if period == 0 or period > self.seq_len:
                continue
                
            new_len = int(period * (self.seq_len // period + 1))
            pad_len = new_len - self.seq_len
            
            if pad_len > 0:
                x_pad = torch.cat([x, torch.zeros(B, pad_len, N).to(x.device)], dim=1)
            else:
                x_pad = x
                
            x_2d = x_pad.reshape(B, new_len // period, period, N).permute(0, 3, 1, 2).contiguous()
            
            out_2d = self.conv(x_2d)
            
            out_1d = out_2d.permute(0, 2, 3, 1).reshape(B, -1, N)
            
            weight = frequency_list[top_list[i]]
            avg_score += out_1d[:, :self.seq_len, :] * weight

        return x + avg_score

class TimesNet(nn.Module):
    def __init__(self, c_in, num_classes, seq_len, d_model=64, top_k=3, num_layers=2):
        super(TimesNet, self).__init__()
        
        self.embedding = nn.Linear(c_in, d_model)
        
        self.layers = nn.ModuleList([
            TimesBlock(seq_len, d_model, top_k=top_k) for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        self.projection = nn.Linear(d_model, num_classes)

    def forward(self, seq, k_mask=None):
        
        x = seq.transpose(1, 2) 
        
        x = self.embedding(x)
        
        if k_mask is not None:
            mask_expanded = k_mask.unsqueeze(-1)
            x = x * mask_expanded
            
        for layer in self.layers:
            x = layer(x)
            
        if k_mask is not None:
            mask_expanded = k_mask.unsqueeze(-1)
            sum_features = torch.sum(x * mask_expanded, dim=1)
            count_features = torch.sum(mask_expanded, dim=1)
            x_pool = sum_features / (count_features + 1e-8)
        else:
            x_pool = x.mean(dim=1)
            
        output = self.projection(self.dropout(self.act(self.norm(x_pool))))
        
        return output
    

class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context, context_key_padding_mask=None):
        attn_out, _ = self.cross_attn(
            query=self.norm1(x), 
            key=context, 
            value=context,
            key_padding_mask=context_key_padding_mask 
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x

class TimeMAE(nn.Module):
    def __init__(
        self, 
        input_dim, 
        seq_len, 
        patch_size=4, 
        embed_dim=64, 
        depth=4, 
        num_heads=4, 
        decoder_depth=2, 
        mask_ratio=0.6, 
        dropout=0.1
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.embed_dim = embed_dim
        self.mask_ratio = mask_ratio
        self.input_dim = input_dim 

        # 1. Feature Encoding
        self.patch_embed = nn.Conv1d(
            in_channels=input_dim, 
            out_channels=embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )

        # Embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # 2. Encoders
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=int(embed_dim * 4), 
            dropout=dropout, 
            batch_first=True
        )
        self.visible_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.decoupled_encoder = nn.ModuleList([
            CrossAttentionBlock(embed_dim, num_heads, dropout=dropout) 
            for _ in range(decoder_depth)
        ])

        # 3. Output Projection
        self.output_projection = nn.Linear(embed_dim, patch_size * input_dim)

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=.02)
        nn.init.normal_(self.mask_token, std=.02)
        nn.init.normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify_input(self, seq):
        x = self.patch_embed(seq)
        x = x.transpose(1, 2)
        return x

    def random_masking(self, x, patch_valid_mask):
        B, N, D = x.shape
        len_keep = int(N * (1 - self.mask_ratio))
        
        noise = torch.rand(B, N, device=x.device)
        
        ids_shuffle = torch.argsort(noise, dim=1) 
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        ids_mask = ids_shuffle[:, len_keep:]

        x_vis = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        
        mask_vis = torch.gather(patch_valid_mask, dim=1, index=ids_keep)
        
        return x_vis, mask_vis, ids_keep, ids_mask, ids_restore, len_keep

    def forward(self, seq, k_mask):
        B, C, L = seq.shape
        
        x = self.patchify_input(seq) # (B, N, D)
        x = x + self.pos_embed

        k_mask_float = k_mask.unsqueeze(1).float()
        patch_valid_mask = F.max_pool1d(k_mask_float, kernel_size=self.patch_size, stride=self.patch_size)
        patch_valid_mask = patch_valid_mask.squeeze(1).bool() 

        x_vis, mask_vis, ids_keep, ids_mask, ids_restore, len_keep = self.random_masking(x, patch_valid_mask)

        mask_patch = torch.ones([B, self.num_patches], device=x.device)
        mask_patch[:, :len_keep] = 0 # Visible = 0
        mask_patch = torch.gather(mask_patch, dim=1, index=ids_restore) # Restore Order

        mask_point = mask_patch.repeat_interleave(self.patch_size, dim=1)
        mask_expanded = mask_point.unsqueeze(1).repeat(1, C, 1).bool() # (B, C, L)
        
        mask_expanded = mask_expanded & k_mask.unsqueeze(1).bool()
        cls_token = self.cls_token.expand(B, -1, -1)
        x_vis_with_cls = torch.cat((cls_token, x_vis), dim=1)
        
        cls_valid_mask = torch.ones((B, 1), device=x.device, dtype=torch.bool)
        vis_padding_mask = torch.cat((cls_valid_mask, mask_vis), dim=1) 
        src_key_padding_mask = ~vis_padding_mask # True = Ignore

        h_vis_output = self.visible_encoder(
            x_vis_with_cls, 
            src_key_padding_mask=src_key_padding_mask
        )
        
        cls_out = h_vis_output[:, 0, :] 
        h_vis = h_vis_output[:, 1:, :] 

        context = torch.cat((cls_out.unsqueeze(1), h_vis), dim=1)
        
        context_padding_mask = torch.cat((cls_valid_mask, mask_vis), dim=1) 
        cross_attn_padding_mask = ~context_padding_mask # True = Ignore

        mask_tokens = self.mask_token.repeat(B, ids_mask.shape[1], 1)
        pos_embed_mask = torch.gather(
            self.pos_embed.expand(B, -1, -1), 
            dim=1, 
            index=ids_mask.unsqueeze(-1).repeat(1, 1, self.embed_dim)
        )
        x_mask_input = mask_tokens + pos_embed_mask

        h_mask = x_mask_input
        for blk in self.decoupled_encoder:
            h_mask = blk(
                h_mask, 
                context, 
                context_key_padding_mask=cross_attn_padding_mask
            )

        h_full = torch.cat([h_vis, h_mask], dim=1)
        h_full = torch.gather(h_full, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, self.embed_dim))

        z_patches = self.output_projection(h_full)
        z = z_patches.view(B, self.num_patches, C, self.patch_size)
        z = z.permute(0, 2, 1, 3).reshape(B, C, L)

        return cls_out, z, mask_expanded
    

class TSTCCEncoder(nn.Module):
    def __init__(
        self, 
        c_in, 
        d_model=128, 
        seq_len=128,
        tc_hidden=100, 
        num_heads=4, 
        num_layers=4, 
        dropout=0.1,
        lambda1=1.0, 
        lambda2=0.7  
    ):
        """
        [IJCAI'21] TS-TCC: Time-Series Representation Learning via Temporal and Contextual Contrasting
        """
        super(TSTCCEncoder, self).__init__()
        self.c_in = c_in
        self.d_model = d_model
        self.seq_len = seq_len
        self.lambda1 = lambda1
        self.lambda2 = lambda2

        self.encoder = nn.Sequential(
            nn.Conv1d(c_in, d_model // 4, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(d_model // 4),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2, padding=1), # Length / 2

            nn.Conv1d(d_model // 4, d_model // 2, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(d_model // 2),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2, padding=1), # Length / 4

            nn.Conv1d(d_model // 2, d_model, kernel_size=8, stride=1, padding=4),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2, padding=1), # Length / 8
        )
        # --------------------------------------------------------
        self.projection_tc = nn.Linear(d_model, tc_hidden) 
        self.cls_token = nn.Parameter(torch.randn(1, 1, tc_hidden)) 
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=tc_hidden, 
            nhead=num_heads, 
            dim_feedforward=2*tc_hidden, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.K = 10 
        self.W_k = nn.ModuleList([nn.Linear(tc_hidden, d_model) for _ in range(self.K)])

        self.projector_cc = nn.Sequential(
            nn.Linear(tc_hidden, tc_hidden // 2),
            nn.ReLU(),
            nn.Linear(tc_hidden // 2, tc_hidden // 2)
        )

    def get_augmentation(self, x):
        noise = torch.randn_like(x) * 0.01
        x_weak = (x + noise) * 1.1 # Scale up

        x_strong = x_weak + torch.randn_like(x) * 0.1 # Stronger Jitter
        
        return x_weak, x_strong

    def forward_backbone(self, x):
        z = self.encoder(x) # [B, d_model, L_enc]
        z = z.transpose(1, 2) # [B, L_enc, d_model]

        feat = self.projection_tc(z) 
        
        # Add CLS Token
        B, L_enc, _ = feat.shape
        cls_tokens = self.cls_token.expand(B, -1, -1)
        feat = torch.cat((cls_tokens, feat), dim=1) # [B, 1+L_enc, tc_hidden]

        out = self.transformer(feat)
        
        cls_out = out[:, 0, :] # [B, tc_hidden] -> CC Module Input [cite: 1075]
        c_seq = out[:, 1:, :]  # [B, L_enc, tc_hidden] -> TC Module Context [cite: 1046]

        return z, c_seq, cls_out

    def calc_tc_loss(self, z_target, c_source):
        B, L, _ = c_source.shape
        loss = 0
        for k in range(self.K):
            c_p = self.W_k[k](c_source) # [B, L, d_model]
            
            c_p = c_p[:, :-(k+1), :]
            z_t = z_target[:, (k+1):, :]
            
            logits = torch.sum(c_p * z_t, dim=-1) 
            
            c_flat = c_p.reshape(-1, self.d_model)
            z_flat = z_t.reshape(-1, self.d_model)
            
            scores = torch.matmul(c_flat, z_flat.T) 
            labels = torch.arange(scores.shape[0], device=scores.device)
            
            loss += F.cross_entropy(scores, labels)
            
        return loss / self.K

    def calc_cc_loss(self, cls_weak, cls_strong):
        z_w = self.projector_cc(cls_weak)
        z_s = self.projector_cc(cls_strong)
        
        z_w = F.normalize(z_w, dim=1)
        z_s = F.normalize(z_s, dim=1)
        
        batch_size = z_w.shape[0]
        temperature = 0.2
        
        features = torch.cat([z_w, z_s], dim=0)
        
        sim_matrix = torch.matmul(features, features.T) / temperature
        
        mask = torch.eye(2 * batch_size, device=features.device).bool()
        sim_matrix.masked_fill_(mask, -9e15)
        
        labels = torch.cat([torch.arange(batch_size, device=features.device) + batch_size,
                            torch.arange(batch_size, device=features.device)], dim=0)
        
        loss = F.cross_entropy(sim_matrix, labels)
        return loss

    def forward(self, x, padding_mask=None):
        if padding_mask is not None:
            mask_enc = padding_mask.float().unsqueeze(1) # [B, 1, L]
            mask_enc = F.interpolate(mask_enc, scale_factor=0.125, mode='nearest') 
            mask_enc = mask_enc.squeeze(1).bool() # [B, L_enc]
        
        z_orig, c_seq, cls_orig = self.forward_backbone(x)
        
        z_out = z_orig.transpose(1, 2) # [B, D, L_enc]
        z_out = F.interpolate(z_out, size=x.shape[2], mode='linear')
        z_out = z_out.transpose(1, 2) # [B, L, D]

        loss = torch.tensor(0.0, device=x.device)
        
        x_w, x_s = self.get_augmentation(x)
        
        z_w, c_w, cls_w = self.forward_backbone(x_w)
        z_s, c_s, cls_s = self.forward_backbone(x_s)
        
        loss_tc_s = self.calc_tc_loss(z_w, c_s)
        loss_tc_w = self.calc_tc_loss(z_s, c_w)
        
        loss_tc = loss_tc_s + loss_tc_w
        
        loss_cc = self.calc_cc_loss(cls_w, cls_s)
        
        loss = self.lambda1 * loss_tc + self.lambda2 * loss_cc

        return loss, cls_orig, z_out