import torch
import torch.nn as nn
import torch.nn.functional as F


class RankingLoss(nn.Module):
    def __init__(self, margin): 
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negatives):
        dist_pos = F.pairwise_distance(anchor, positive, p=2)
        dist_neg = F.pairwise_distance(anchor.unsqueeze(1), negatives, p=2)
        losses = F.relu(self.margin + dist_pos.unsqueeze(1) - dist_neg)

        active_losses = losses[losses > 0]

        if active_losses.numel() == 0:
            return torch.tensor(0.0, requires_grad=True, device=anchor.device)

        return active_losses.mean() 
        

class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2):
        super().__init__()
        self.alpha = alpha 
        self.gamma = gamma 

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p = torch.sigmoid(inputs)
        p_t = p * targets + (1 - p) * (1 - targets)
        modulating_factor = (1.0 - p_t).pow(self.gamma)

        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * modulating_factor * bce_loss

        return focal_loss.mean()

class Multiclass_FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super(Multiclass_FocalLoss, self).__init__()
        self.gamma = gamma
        
        if alpha is not None:
            if isinstance(alpha, (list, tuple)):
                self.alpha = torch.tensor(alpha).float()
            else:
                self.alpha = alpha.float()
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        p_t = inputs.gather(1, targets.long().view(-1, 1))

        modulating_factor = (1.0 - p_t).pow(self.gamma)

        eps = 1e-8
        p_t_safe = p_t.clamp(min=eps, max=1.0)
        ce_loss = -torch.log(p_t_safe)

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            
            alpha_t = self.alpha.gather(0, targets.long().view(-1))
            alpha_t = alpha_t.view(-1, 1) # (Batch_Size, 1)
            
            loss = alpha_t * modulating_factor * ce_loss
        else:
            loss = modulating_factor * ce_loss

        return loss.mean()