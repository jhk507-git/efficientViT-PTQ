import torch, torch.nn as nn

@torch.no_grad()
def fold_all_bn(model: nn.Module):
    prev = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            prev = m
        elif isinstance(m, nn.BatchNorm2d) and prev is not None:
            conv = prev
            gamma, beta = m.weight.data, m.bias.data
            mean, var, eps = m.running_mean, m.running_var, m.eps
            w = conv.weight.data
            if conv.bias is None:
                conv.bias = nn.Parameter(torch.zeros(conv.out_channels, device=w.device))
            b = conv.bias.data
            denom = torch.sqrt(var + eps)
            w *= (gamma/denom).view(-1,1,1,1)
            b = (b - mean) * (gamma/denom) + beta
            conv.bias.data.copy_(b)
            m.weight.data.fill_(1.0); m.bias.data.zero_()
            m.running_mean.zero_(); m.running_var.fill_(1.0)
            m.eval(); prev = None
