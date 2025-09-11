import torch, torch.nn as nn

@torch.no_grad()
def channel_wise_migration_to_weights(conv_w: torch.Tensor, act_range_per_channel):
    scales = torch.tensor(act_range_per_channel, device=conv_w.device).view(-1,1,1,1)
    return conv_w / (scales + 1e-8)

@torch.no_grad()
def filter_wise_shift(x: torch.Tensor):
    mean = x.mean(dim=(0,2,3), keepdim=True)
    return x - mean, mean.squeeze()

class Log2Quant(nn.Module):
    def __init__(self, bits=4):
        super().__init__()
        self.levels = 2 ** bits
    def forward(self, x):
        eps = 1e-12
        sign = torch.sign(x)
        mag = torch.clamp(x.abs(), min=eps)
        k = torch.round(torch.log2(mag))
        return sign * torch.pow(2.0, k)
