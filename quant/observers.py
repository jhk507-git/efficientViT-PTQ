import torch
import torch.nn as nn

class MinMaxObserver(nn.Module):
    def __init__(self, percentile=None, eps=1e-8, max_elems=500_000, sample_stride=16):
        """
        percentile: 예) 99.9 → 상하단 퍼센타일 범위 사용
        max_elems: 샘플을 CPU에 누적할 때 총 요소 수 상한(메모리 보호)
        sample_stride: 관측 시 다운샘플 간격(평탄화 후 [::stride])
        """
        super().__init__()
        self.register_buffer('min_val', torch.tensor(float('inf')))
        self.register_buffer('max_val', torch.tensor(float('-inf')))
        self.percentile = percentile
        self.eps = eps
        self.max_elems = max_elems
        self.sample_stride = max(1, int(sample_stride))
        self.samples = [] if percentile is not None else None
        self._elems = 0

    @torch.no_grad()
    def observe(self, x):
        if self.percentile is None:
            self.min_val = torch.minimum(self.min_val, x.min())
            self.max_val = torch.maximum(self.max_val, x.max())
        else:
            # GPU 메모리 보호: CPU로 옮기고 다운샘플해서 누적
            s = x.detach().float().flatten()[::self.sample_stride].cpu()
            remain = max(self.max_elems - self._elems, 0)
            if remain <= 0:
                return
            if s.numel() > remain:
                s = s[:remain]
            self.samples.append(s)
            self._elems += s.numel()

    @torch.no_grad()
    def calc_range(self):
        if self.percentile is None:
            return self.min_val.item(), self.max_val.item()
        if len(self.samples) == 0:
            return -1.0, 1.0
        s = torch.cat(self.samples, dim=0)
        lo_q = (100 - self.percentile)/200
        hi_q = 1 - lo_q
        lo = torch.quantile(s, lo_q)
        hi = torch.quantile(s, hi_q)
        # 안전장치: 이상치로 뒤집히면 min/max로 대체
        if hi <= lo:
            lo = s.min(); hi = s.max()
        return lo.item(), hi.item()
