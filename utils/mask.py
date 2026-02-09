import torch

def random_masking(x, mask_ratio, key_padding_mask):
    bs, N, _ = x.shape
    device = x.device

    if mask_ratio == 0.:
        return x, torch.zeros_like(x[...,0],dtype=bool)

    valid = key_padding_mask.to(device)
    n_valid = valid.sum(dim=1)

    n_mask = (n_valid.float() * mask_ratio).floor().long()

    assert n_mask.min().item() > 0, "There exists a sequence with no mask"
    
    rand = torch.rand(bs, N, device=device)
    rand = torch.where(valid, rand, torch.ones_like(rand))
    
    perm = rand.argsort(dim=1)
    rank = perm.argsort(dim=1)

    mask = (rank < n_mask[:,None]) & valid
    masked_x = x * ~mask[...,None]

    return masked_x, mask