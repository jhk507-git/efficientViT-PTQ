# === file: scripts/quant_modules.py ===
import torch, torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class QConv2d(nn.Module):
    """Float32 conv executed with Q/DQ around input & weights.
    - We store **int8** weights (w_q) and **float** scales (w_scale, a_scale).
    - Per-channel weights (axis=0 = out_channels) and per-tensor activations by default.
    - Optional input_shift (1,C,1,1) to subtract **before** activation quant.
    """
    def __init__(self,
                 in_channels:int, out_channels:int, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias:bool=True,
                 w_bits:int=8, a_bits:int=8,
                 w_per_tensor:bool=False, a_per_tensor:bool=True,
                 w_q:Optional[torch.Tensor]=None, w_scale:Optional[torch.Tensor]=None,
                 a_scale:Optional[torch.Tensor]=None,
                 bias_f:Optional[torch.Tensor]=None,
                 input_shift:Optional[torch.Tensor]=None):
        super().__init__()
        # conv hyper-params
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, int): kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int): stride = (stride, stride)
        if isinstance(padding, int): padding = (padding, padding)
        if isinstance(dilation, int): dilation = (dilation, dilation)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        # quant setup
        self.w_bits = int(w_bits)
        self.a_bits = int(a_bits)
        self.w_per_tensor = bool(w_per_tensor)
        self.a_per_tensor = bool(a_per_tensor)
        # params
        assert w_q is not None and w_scale is not None, "QConv2d needs precomputed int8 weights & scale"
        self.register_buffer('w_q', w_q.to(torch.int8))
        self.register_buffer('w_scale', w_scale.to(torch.float32))
        if bias and bias_f is not None:
            self.register_parameter('bias', nn.Parameter(bias_f.detach().clone().to(torch.float32)))
        else:
            self.register_parameter('bias', None)
        if a_scale is not None:
            self.register_buffer('a_scale', a_scale.to(torch.float32))  # scalar
        else:
            self.a_scale = None
        if input_shift is not None:
            self.register_buffer('input_shift', input_shift.to(torch.float32))  # (1,Cin,1,1)
        else:
            self.input_shift = None

    @staticmethod
    def _calc_w_qdq_params(w: torch.Tensor, bits:int=8, per_tensor:bool=False):
        qmax = (1 << (bits-1)) - 1
        qmin = - (1 << (bits-1))
        if per_tensor:
            s = torch.amax(torch.abs(w)) / qmax
            s = s.clamp(min=1e-8)
            w_q = torch.clamp(torch.round(w / s), qmin, qmax).to(torch.int8)
            return w_q, s.view(1,1,1,1)
        else:
            # per-out-channel
            s = torch.amax(torch.abs(w), dim=(1,2,3), keepdim=True) / qmax
            s = s.clamp(min=1e-8)
            w_q = torch.clamp(torch.round(w / s), qmin, qmax).to(torch.int8)
            return w_q, s

    @staticmethod
    def _calc_a_scale_from_absmax(absmax: torch.Tensor, bits:int=8):
        qmax = (1 << (bits-1)) - 1
        s = torch.max(absmax).clamp(min=1e-8) / qmax
        return s  # scalar

    @classmethod
    def from_conv(cls, conv: nn.Conv2d, a_absmax: Optional[torch.Tensor],
                  w_bits=8, a_bits=8, w_per_tensor=False, a_per_tensor=True,
                  input_shift: Optional[torch.Tensor]=None):
        w = conv.weight.detach().to(torch.float32)
        b = conv.bias.detach().to(torch.float32) if conv.bias is not None else None
        w_q, w_scale = cls._calc_w_qdq_params(w, bits=w_bits, per_tensor=w_per_tensor)
        a_scale = None
        if a_absmax is not None:
            a_scale = cls._calc_a_scale_from_absmax(a_absmax.detach().to(torch.float32), bits=a_bits)
        return cls(
            in_channels=conv.in_channels, out_channels=conv.out_channels,
            kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding,
            dilation=conv.dilation, groups=conv.groups, bias=(b is not None),
            w_bits=w_bits, a_bits=a_bits,
            w_per_tensor=w_per_tensor, a_per_tensor=a_per_tensor,
            w_q=w_q, w_scale=w_scale, a_scale=a_scale, bias_f=b,
            input_shift=input_shift,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # optional input centering
        if self.input_shift is not None:
            x = x - self.input_shift
        # activation Q/DQ
        if self.a_scale is not None:
            qmax = (1 << (self.a_bits-1)) - 1
            qmin = - (1 << (self.a_bits-1))
            s = self.a_scale.view(1,1,1,1)
            x = torch.clamp(torch.round(x / s), qmin, qmax) * s
        # weight DQ
        w = self.w_q.to(torch.float32) * self.w_scale
        y = F.conv2d(x, w, bias=self.bias, stride=self.stride, padding=self.padding,
                     dilation=self.dilation, groups=self.groups)
        return y

