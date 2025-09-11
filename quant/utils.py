import torch
import torch.nn as nn
from .quant_modules import FakeQuantAct, FakeQuantWeight

def attach_observers(model: nn.Module, allow_prefixes=None):
    """
    allow_prefixes: ['backbone', 'head', ...] 처럼 모듈 name prefix 화이트리스트.
      비워두면 전체 Conv/Linear에 후크 부착.
    """
    act_modules = []
    allow_prefixes = allow_prefixes or []

    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            if allow_prefixes and not any(name.startswith(p) for p in allow_prefixes):
                continue

            # Weight fake-quant (per-channel)
            fq_w = FakeQuantWeight(bit=8, per_channel=True)
            def pre_hook(mod, inp, fq=fq_w):
                mod.weight = nn.Parameter(fq(mod.weight))
            m.register_forward_pre_hook(pre_hook)

            # Activation fake-quant (percentile min-max)
            fq_a = FakeQuantAct(bit=8, percentile=99.9)
            def post_hook(mod, inp, out, fq=fq_a):
                return fq(out)
            m.register_forward_hook(post_hook)
            act_modules.append(fq_a)

            # NaN/Inf detector (post-quant 출력 기준)
            def nan_guard(mod, inp, out, n=name):
                if torch.isnan(out).any() or torch.isinf(out).any():
                    print(f"[NAN/INF] at {n}")
            m.register_forward_hook(nan_guard)

    return act_modules
