# quant/trio_algos.py
import torch
import torch.nn as nn
from dataclasses import dataclass

_EPS = 1e-6


@dataclass
class CalibStat:
    C: int
    device: torch.device | str = "cpu"

    def __post_init__(self):
        dev = torch.device(self.device)
        self.max = torch.full((self.C,), -1e9, device=dev)
        self.min = torch.full((self.C,),  1e9, device=dev)
        self.sum = torch.zeros(self.C, device=dev)
        self.sqsum = torch.zeros(self.C, device=dev)
        self.count_pix = torch.tensor(0.0, device=dev)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        # x: (N,C,H,W)
        if x.dim() != 4 or x.size(1) != self.C:
            return
        mx = x.amax(dim=(0, 2, 3))
        mn = x.amin(dim=(0, 2, 3))
        self.max = torch.maximum(self.max, mx)
        self.min = torch.minimum(self.min, mn)
        self.sum += x.sum(dim=(0, 2, 3))
        self.sqsum += (x * x).sum(dim=(0, 2, 3))
        self.count_pix += float(x.size(0) * x.size(2) * x.size(3))

    @property
    def mean(self) -> torch.Tensor:
        return self.sum / (self.count_pix + _EPS)

    @property
    def absmax(self) -> torch.Tensor:
        return torch.maximum(self.max.abs(), self.min.abs())

    def to(self, device: torch.device | str):
        device = torch.device(device)
        self.max    = self.max.to(device)
        self.min    = self.min.to(device)
        self.sum    = self.sum.to(device)
        self.sqsum  = self.sqsum.to(device)
        self.count_pix = self.count_pix.to(device)
        return self


@torch.no_grad()
def _is_depthwise(conv: nn.Conv2d) -> bool:
    return (
        isinstance(conv, nn.Conv2d)
        and conv.groups == conv.in_channels
        and conv.out_channels == conv.in_channels
        and conv.kernel_size[0] > 1  # 3x3 depthwise in EfficientViT
    )


@torch.no_grad()
def _is_pointwise(conv: nn.Conv2d) -> bool:
    return isinstance(conv, nn.Conv2d) and conv.kernel_size == (1, 1)


@torch.no_grad()
def find_target_convs(model: nn.Module, allow_stages=(2, 3, 4)):
    """
    EfficientViT-Seg에서 depthwise→pointwise(=PW2) 페어를 안정적으로 찾는다.
    - DW: 3x3 depthwise conv (...main.depth_conv.conv or ...local_module.main.depth_conv.conv)
    - PW2: 뒤따르는 1x1 point conv (...main.point_conv.conv or ...local_module.main.point_conv.conv)
    """
    name2mod: dict[str, nn.Module] = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            name2mod[name] = m

    def _stage_ok(nm: str) -> bool:
        # 'backbone.stages.{k}.' 가 포함되어 있고 k가 허용 stage인 경우만
        for k in allow_stages:
            if f"backbone.stages.{k}." in nm:
                return True
        return False

    # 1) 후보 수집
    dw_candidates: dict[str, tuple[str, nn.Conv2d]] = {}
    pw2_candidates: dict[str, tuple[str, nn.Conv2d]] = {}

    for nm, conv in name2mod.items():
        if not _stage_ok(nm):
            continue
        if _is_depthwise(conv) and (".depth_conv.conv" in nm):
            # 블록 키: depth_conv 앞부분(동일 블록 매칭 용)
            key = nm.split(".depth_conv.")[0]
            dw_candidates[key] = (nm, conv)
        elif _is_pointwise(conv) and (".point_conv.conv" in nm):
            key = nm.split(".point_conv.")[0]
            pw2_candidates[key] = (nm, conv)

    # 2) 페어 매칭
    pairs: list[tuple[str, nn.Conv2d, str, nn.Conv2d]] = []
    for key, (dw_name, dw_conv) in dw_candidates.items():
        if key in pw2_candidates:
            pw2_name, pw2_conv = pw2_candidates[key]
            pairs.append((dw_name, dw_conv, pw2_name, pw2_conv))

    # 평면 리스트도 함께 반환(호환성)
    dw_list = [(a, b) for (a, b, _, _) in pairs]
    pw2_list = [(c, d) for (_, _, c, d) in pairs]
    return dw_list, pw2_list, name2mod, pairs


@torch.no_grad()
def move_stats_to_modules(lst, stats: dict):
    """
    기존 ptq_eval_trio.py의 align_stats_devices 대체.
    각 모듈 파라미터 디바이스로 통계 텐서를 옮긴다.
    """
    for name, mod in lst:
        dev = next((p.device for p in mod.parameters(recurse=False)), torch.device("cpu"))
        st = stats.get(name, None)
        if st is not None:
            st.to(dev)


@torch.no_grad()
def apply_dw_channel_migration(pairs, stats: dict, eps: float = 1e-6):
    """
    Trio-ViT의 채널 scale migration을 **등가 변환**으로 수행.
    - s_i = 1 / (absmax_i + eps)
    - W_dw[i]  *= s_i
    - W_pw2[:,i] /= s_i
    => 중간 activation 스케일만 바꾸고, 전체 함수는 동일.
    """
    for dw_name, dw_conv, pw2_name, pw2_conv in pairs:
        st = stats.get(dw_name, None)
        if st is None:
            continue
        s = 1.0 / (st.absmax + eps)                 # (Cin,)
        s = s.to(dw_conv.weight.device)

        # scale DW weights (C,1,k,k)
        wdw = dw_conv.weight
        if wdw.dim() == 4 and wdw.size(0) == s.numel():
            wdw.mul_(s.view(-1, 1, 1, 1))

        # compensate on PW2 weights (Cout,Cin,1,1) ← divide by s_i
        wpw = pw2_conv.weight
        if wpw.dim() == 4 and wpw.size(1) == s.numel():
            wpw.mul_((1.0 / s).view(1, -1, 1, 1))


@torch.no_grad()
def compute_pw2_shift_bias(pw2_list, stats: dict):
    """
    PW2 입력 평균 μ를 이용해 bias 보정량 Δb = (W @ μ)을 계산한다.
    이 보정은 **런타임에서 x := x - μ** 를 수행할 때, 전체 함수가 동일하도록 맞춰준다.
    (즉, hook로 μ를 빼면 bias는 +Wμ)
    """
    info: dict[str, dict[str, torch.Tensor]] = {}
    for name, conv in pw2_list:
        st = stats.get(name, None)
        if st is None:
            continue
        mu = st.mean.to(conv.weight.device)                          # (Cin,)
        W = conv.weight.view(conv.out_channels, conv.in_channels)    # (Cout,Cin)
        delta_b = W @ mu                                             # (Cout,)  ← **플러스** 부호
        info[name] = {"mu": mu, "delta_b": delta_b}
    return info


@torch.no_grad()
def install_pw2_shift(model: nn.Module, pw2_info: dict, name2mod: dict[str, nn.Module]):
    """
    각 PW2 conv에 대해:
      1) pre-hook: 입력에서 μ 빼기  (x := x - μ)
      2) bias   : b := b + (W @ μ)  ← **플러스**
    """
    for name, obj in pw2_info.items():
        if name not in name2mod:
            continue
        conv: nn.Conv2d = name2mod[name]  # type: ignore[assignment]
        mu = obj["mu"].to(conv.weight.device)           # (Cin,)
        delta_b = obj["delta_b"].to(conv.weight.device) # (Cout,)

        # bias 보정(파라미터 보장)
        if conv.bias is None:
            conv.register_parameter("bias", nn.Parameter(torch.zeros(conv.out_channels, device=conv.weight.device)))
        conv.bias.data.add_(delta_b)

        # pre-hook(입력 μ 빼기)
        def _make_pre(m: nn.Module, mu_vec: torch.Tensor):
            def _pre(module, inp):
                x = inp[0]
                return (x - mu_vec.view(1, -1, 1, 1),)
            return _pre

        conv.register_forward_pre_hook(_make_pre(conv, mu))
