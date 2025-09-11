import torch, torch.nn as nn
from .observers import MinMaxObserver

class FakeQuantAct(nn.Module):
    def __init__(self, bit=8, percentile=99.9):
        super().__init__()
        self.bit = bit
        self.obs = MinMaxObserver(percentile=percentile)
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zp', torch.tensor(0))
        self.calibrated = False

    @torch.no_grad()
    def _calc_qparams(self):
        mn, mx = self.obs.calc_range()
        qmin, qmax = 0, (1<<self.bit)-1
        scale = (mx - mn) / max(qmax - qmin, 1)
        zp = int(round(mn/scale)) if scale > 0 else 0
        self.scale.fill_(max(scale, 1e-8))
        self.zp.fill_(max(min(zp, qmax), qmin))
        self.calibrated = True

    def forward(self, x):
        if not self.calibrated:
            self.obs.observe(x); return x
        q = torch.clamp(torch.round(x/self.scale + self.zp), 0, (1<<self.bit)-1)
        return (q - self.zp) * self.scale

class FakeQuantWeight(nn.Module):
    def __init__(self, bit=8, per_channel=True):
        super().__init__()
        self.bit = bit; self.per_channel = per_channel

    def forward(self, w: torch.Tensor):
        qmax = (1<<(self.bit-1)) - 1
        qmin = - (1<<(self.bit-1))
        if self.per_channel:
            # per-out-channel (dim=0) — transpose 없이 안전
            w_flat = w.reshape(w.size(0), -1)
            maxv = w_flat.abs().max(dim=1)[0]              # [Cout]
            scale = torch.clamp(maxv / max(qmax, 1), min=1e-8)  # [Cout]
            scale4d = scale.view(-1,1,1,1)                 # [Cout,1,1,1]
            q = torch.round(w / scale4d)
            q = torch.clamp(q, qmin, qmax)
            return q * scale4d
        else:
            maxv = w.abs().max()
            scale = max(maxv / max(qmax, 1), 1e-8)
            q = torch.clamp(torch.round(w/scale), qmin, qmax)
            return q * scale
