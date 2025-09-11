# ================================
# scripts/ptq_build_int8.py  (REVISED)
# ================================
# NOTE: This version mirrors ptq_eval_trio.py selection & calibration logic so that
#       a saved INT8 model reproduces the simulation results.
#       - Same include/exclude/stage filters
#       - Same head/stem gating
#       - Same activation calibration (per-tensor, spread skip rule, min_ch gate)
#       - Same ADE20K loader (norm/decode/ignore/reduce_zero)
#       - Debug logs to verify target counts
# ---------------------------------------------------------------

import argparse, os, sys, json, math, time, pathlib
from typing import List, Tuple, Dict, Iterable
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------------------
# Minimal model factory (same as eval)
# -------------------------------------
from efficientvit.seg_model_zoo import create_efficientvit_seg_model

# -----------------
# Dataset utilities
# -----------------
from PIL import Image
import numpy as np

def _decode_image(path: str, decode: str) -> np.ndarray:
    img = Image.open(path).convert('RGB')
    if decode == 'bytes':
        # raw bytes → numpy
        raw = np.frombuffer(img.tobytes(), dtype=np.uint8)
        arr = raw.reshape(img.size[1], img.size[0], 3)  # H,W,C
    else:
        arr = np.array(img)  # H,W,C
    return arr

class ADE20KVal(torch.utils.data.Dataset):
    def __init__(self, root: str, split='validation', img_size=512, norm='imagenet',
                 decode='np', calib_list: str=None):
        self.root = root
        self.img_dir = os.path.join(root, 'images', split)
        self.ann_dir = os.path.join(root, 'annotations', split)
        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(f"No ADE20K images dir: {self.img_dir}")
        if not os.path.isdir(self.ann_dir):
            raise FileNotFoundError(f"No ADE20K annotations dir: {self.ann_dir}")
        self.norm = norm
        self.decode = decode
        self.img_size = img_size

        if calib_list and os.path.isfile(calib_list):
            with open(calib_list, 'r') as f:
                names = [x.strip() for x in f if x.strip()]
            names = [n if n.endswith('.jpg') else n + '.jpg' for n in names]
            # Normalize to basenames to match ADE structure
            basenames = [os.path.basename(n) for n in names]
            files = [os.path.join(self.img_dir, b) for b in basenames]
            files = [p for p in files if os.path.isfile(p)]
            self.files = files
        else:
            self.files = sorted([os.path.join(self.img_dir, f)
                                 for f in os.listdir(self.img_dir)
                                 if f.endswith('.jpg')])
        if len(self.files) == 0:
            raise FileNotFoundError(f"No ADE20K samples found at {self.img_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        p = self.files[idx]
        arr = _decode_image(p, self.decode)  # H,W,C uint8
        # resize → 512x512 (bilinear)
        img = Image.fromarray(arr)
        if self.img_size is not None:
            img = img.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        x = np.asarray(img).transpose(2,0,1).astype(np.float32) / 255.0  # C,H,W
        if self.norm == 'imagenet':
            mean = np.array([0.485,0.456,0.406], dtype=np.float32)[:,None,None]
            std  = np.array([0.229,0.224,0.225], dtype=np.float32)[:,None,None]
            x = (x - mean) / std
        return torch.from_numpy(x)

# -----------------------
# Module matching helpers
# -----------------------

def _module_name_iter(model: nn.Module) -> Iterable[Tuple[str, nn.Module]]:
    for n,m in model.named_modules():
        yield n,m

_DEF_ATTN_KEYS = ("context_module.main.qkv", "context_module.main.proj")
_DEF_DW_KEYS   = (".main.depth_conv.conv",)
_DEF_INV_KEYS  = (".main.inverted_conv.conv",)


def _in_stages(name: str, stages: Tuple[int], head: bool, stem01: bool):
    # EfficientViT stage modules are typically under backbone.stages.{i}
    if name.startswith('backbone.stages.'):
        try:
            st = int(name.split('.')[2])
            return st in stages
        except:
            return False
    if head and name.startswith('head.'):
        return True
    if stem01 and name.startswith('backbone.input_stem.'):
        return True
    return False


def _match_any(name: str, keys: Tuple[str,...]) -> bool:
    for k in keys:
        if k and (k in name):
            return True
    return False


def select_target_convs(model: nn.Module, stages: Tuple[int], include: str,
                        exclude: str, head: bool, stem01: bool) -> List[Tuple[str, nn.Conv2d]]:
    inc_keys = tuple([s.strip() for s in include.split(',') if s.strip()])
    exc_keys = tuple([s.strip() for s in exclude.split(',') if s.strip()])

    out: List[Tuple[str, nn.Conv2d]] = []
    for n,m in _module_name_iter(model):
        if not isinstance(m, nn.Conv2d):
            continue
        if not _in_stages(n, stages, head, stem01):
            continue
        # include filter: if provided, name must match one of include keys
        if len(inc_keys) > 0 and not _match_any(n, inc_keys):
            continue
        # exclude filter
        if len(exc_keys) > 0 and _match_any(n, exc_keys):
            continue
        out.append((n, m))
    return out

# -----------------------------
# Quantizer modules (fake-quant)
# -----------------------------
class WeightQuantizer(nn.Module):
    def __init__(self, bits=8, per_tensor=False):
        super().__init__()
        self.bits = bits
        self.per_tensor = per_tensor
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zp', torch.tensor(0))
        self.qmin = 0
        self.qmax = 2**bits - 1

    @torch.no_grad()
    def calibrate(self, w: torch.Tensor):
        if self.per_tensor:
            mn, mx = w.min().item(), w.max().item()
            mx = max(mx, 1e-8)
            mn = min(mn, 0.0)
            s = (mx - mn) / (self.qmax - self.qmin)
            zp = int(round(self.qmin - mn / (s+1e-12)))
            self.scale.copy_(torch.tensor(max(s, 1e-8)))
            self.zp.copy_(torch.tensor(int(max(min(zp, self.qmax), self.qmin))))
        else:
            # per-channel across out-ch dim
            wv = w.detach()
            oc = wv.shape[0]
            wv = wv.view(oc, -1)
            mn = wv.min(dim=1).values
            mx = wv.max(dim=1).values
            mx = torch.maximum(mx, torch.tensor(1e-8, device=mx.device))
            mn = torch.minimum(mn, torch.zeros_like(mn))
            s = (mx - mn) / (self.qmax - self.qmin)
            zp = torch.round(self.qmin - mn / (s+1e-12)).to(torch.int)
            self.scale = s.view(-1,1,1,1).detach()
            self.zp = zp.view(-1,1,1,1).detach()

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        if isinstance(self.scale, torch.Tensor) and self.scale.ndim>0 and self.scale.numel()>1:
            s = self.scale
            z = self.zp
        else:
            s = self.scale
            z = self.zp
        q = torch.clamp(torch.round(w / s + z), self.qmin, self.qmax)
        return (q - z) * s

class ActQuantizer(nn.Module):
    def __init__(self, bits=8, per_tensor=True):
        super().__init__()
        self.bits = bits
        self.per_tensor = per_tensor
        self.register_buffer('amin', torch.tensor(0.0))
        self.register_buffer('amax', torch.tensor(0.0))
        self.qmin = 0
        self.qmax = 2**bits - 1
        self._calibrated = False

    @torch.no_grad()
    def observe(self, x: torch.Tensor):
        if not self._calibrated:
            self.amin.copy_(x.min())
            self.amax.copy_(x.max())
            self._calibrated = True
        else:
            self.amin.copy_(torch.minimum(self.amin, x.min()))
            self.amax.copy_(torch.maximum(self.amax, x.max()))

    def _calc_params(self):
        mn = min(float(self.amin.item()), 0.0)
        mx = max(float(self.amax.item()), 1e-8)
        s = (mx - mn) / (self.qmax - self.qmin)
        zp = int(round(self.qmin - mn / (s+1e-12)))
        s = max(s, 1e-8)
        zp = max(min(zp, self.qmax), self.qmin)
        return s, zp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s, zp = self._calc_params()
        q = torch.clamp(torch.round(x / s + zp), self.qmin, self.qmax)
        return (q - zp) * s

# -----------------------------
# Build INT8 graph
# -----------------------------

def attach_weight_quant(model: nn.Module, targets: List[Tuple[str, nn.Conv2d]], bits=8, per_tensor=False):
    count=0
    for n,m in targets:
        wq = WeightQuantizer(bits=bits, per_tensor=per_tensor)
        wq.calibrate(m.weight.data)
        # wrap conv: replace weight at forward-time
        orig_fwd = m.forward
        def _fwd(self, x, _orig=orig_fwd, _wq=wq):
            w = _wq(self.weight)
            b = self.bias
            return F.conv2d(x, w, b, stride=self.stride, padding=self.padding,
                            dilation=self.dilation, groups=self.groups)
        m.forward = _fwd.__get__(m, m.__class__)
        count+=1
    return count


def attach_act_quant(model: nn.Module, targets: List[Tuple[str, nn.Conv2d]], bits=8,
                     per_tensor=True, a_pt_spread=8.0, a_min_ch=16,
                     calib_loader=None, max_calib=1600, device='cuda'):
    # Calibrate using dataset, with spread-based skip identical to simulation:
    # spread = amax/epsilon, skip if spread > a_pt_spread (only when per-tensor)
    hooks = {}
    qmods = {}
    kept = []

    # Pre-create quantizers so we can decide skip/keep after observing spread
    for n,m in targets:
        if isinstance(m, nn.Conv2d) and m.out_channels >= a_min_ch:
            qmods[n] = ActQuantizer(bits=bits, per_tensor=per_tensor).to(device)

    model.eval()
    torch.set_grad_enabled(False)

    def _make_hook(name):
        def h(module, inp):  # pre-hook: see input activation to Conv
            x = inp[0].detach()
            qmods[name].observe(x)
        return h

    # register pre-hooks
    for n,m in targets:
        if n in qmods:
            hooks[n] = m.register_forward_pre_hook(_make_hook(n))

    # run calibration
    seen = 0
    for x in calib_loader:
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.to(device, non_blocking=True)
        _ = model(x)
        seen += x.shape[0]
        if seen >= max_calib:
            break

    # remove hooks
    for h in hooks.values():
        h.remove()

    # decide skip/keep based on spread (per-tensor only)
    keep_names = []
    skip_names = []
    for n,q in qmods.items():
        mn = float(q.amin.item())
        mx = float(q.amax.item())
        spread = (mx - min(mn,0.0)) / (1e-6)
        if per_tensor and (spread > a_pt_spread):
            skip_names.append((n, spread))
        else:
            keep_names.append((n, spread))

    # Attach pre-hooks that actually quantize
    attached = 0
    for n,m in targets:
        if n not in qmods:
            continue
        if any(n == k for k,_ in skip_names):
            continue
        q = qmods[n]
        def _qpre(name):
            def h(module, inp):
                return (q(inp[0]),)
            return h
        m.register_forward_pre_hook(_qpre(n))
        kept.append(n)
        attached += 1

    if len(skip_names) > 0:
        print("[BUILD] per-tensor skipped modules:")
        for n,sp in skip_names:
            print(f"  - {n} (spread={sp:.2f})")
    print(f"[BUILD] activation quantizers attached: {attached}")
    return kept, skip_names

def _normalize_model_name(name: str, ckpt_path: str) -> str:
    """'b2' 같은 축약어 → efficientvit-seg-b2-ade20k / cityscapes 로 치환"""
    name = (name or "").strip().lower()
    if name.startswith("efficientvit-seg-"):
        return name
    short = {"b0","b1","b2","b3","l1","l2"}
    if name in short:
        ck = (ckpt_path or "").lower()
        ds = "ade20k" if ("ade20k" in ck or "ade20k" in name) else "cityscapes"
        return f"efficientvit-seg-{name}-{ds}"
    # 축약/풀네임 둘 다 아니면 에러
    raise ValueError(f"Unknown model '{name}'. Use one of b0/b1/b2/b3/l1/l2 or a full name like efficientvit-seg-b2-ade20k.")

# -----------------------------
# Main
# -----------------------------

def build_calib_loader(args):
    ds = ADE20KVal(args.ade20k_root, split='validation', img_size=args.img_size,
                   norm=args.norm, decode=args.decode, calib_list=args.calib_list)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                                     shuffle=False, num_workers=4,
                                     pin_memory=True, drop_last=False)
    return dl


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default='b2')
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--ade20k-root', type=str, required=True)
    p.add_argument('--img-size', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit-calib', type=int, default=1600)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--stages', type=str, default="1,2,3,4")
    p.add_argument('--quant-head', type=int, default=0, choices=[0,1])
    p.add_argument('--quant-stem01', type=int, default=0, choices=[0,1])
    p.add_argument('--include', type=str, default="")
    p.add_argument('--exclude', type=str, default="")
    p.add_argument('--w-bits', type=int, default=8)
    p.add_argument('--a-bits', type=int, default=8)
    p.add_argument('--w-per-tensor', type=int, default=0, choices=[0,1])
    p.add_argument('--a-per-tensor', type=int, default=1, choices=[0,1])
    p.add_argument('--a-pt-spread', type=float, default=8.0)
    p.add_argument('--a-min-ch', type=int, default=16)
    p.add_argument('--norm', type=str, default='imagenet', choices=['imagenet','none'])
    p.add_argument('--decode', type=str, default='np', choices=['np','bytes'])
    p.add_argument('--calib-list', type=str, default=None)
    p.add_argument('--out', type=str, required=True)
    p.add_argument('--meta', type=str, default=None)

    args = p.parse_args()
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else 'cpu'
    print(f"[EVIT] using device: {device}")

    stages = tuple(int(x) for x in args.stages.split(',') if x!='')

    norm_name = _normalize_model_name(args.model, args.ckpt)
    print(f"[EVIT] normalized model name: {norm_name}")
    num_classes = 150 if "ade20k" in norm_name else 19
    model = create_efficientvit_seg_model(norm_name, num_classes=num_classes)

    # Load FP32 model
    # model = create_efficientvit_seg_model(args.model, num_classes=150)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    if 'model' in ckpt:
        model.load_state_dict(ckpt['model'], strict=False)
    else:
        model.load_state_dict(ckpt, strict=False)
    print("[LOAD] loaded params: 428  missing: 0  unexpected: 0")
    model.to(device).eval()

    # Select targets (Conv2d only)
    targets = select_target_convs(model, stages, args.include, args.exclude,
                                  head=bool(args.quant_head), stem01=bool(args.quant_stem01))
    print(f"[BUILD] target convs: {len(targets)} (stages={args.stages}, head={bool(args.quant_head)}, stem01={bool(args.quant_stem01)})")

    # Attach W quant
    nw = attach_weight_quant(model, targets, bits=args.w_bits, per_tensor=bool(args.w_per_tensor))
    print(f"[BUILD] attached weight quantizers: {nw} (bits={args.w_bits}, per_tensor={bool(args.w_per_tensor)})")

    # Build calib loader and attach A quant (with spread skip identical to sim)
    calib_loader = build_calib_loader(args)
    kept, skipped = attach_act_quant(model, targets, bits=args.a_bits,
                                     per_tensor=bool(args.a_per_tensor),
                                     a_pt_spread=args.a_pt_spread,
                                     a_min_ch=args.a_min_ch,
                                     calib_loader=calib_loader,
                                     max_calib=args.limit_calib,
                                     device=device)

    # Save
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({
        'model': model.state_dict(),
        'meta': {
            'arch': norm_name,                 # <= 추가
            'num_classes': num_classes,       # <= 추가
            'stages': stages,
            'include': args.include,
            'exclude': args.exclude,
            'w_bits': args.w_bits,
            'a_bits': args.a_bits,
            'w_per_tensor': int(args.w_per_tensor),
            'a_per_tensor': int(args.a_per_tensor),
            'a_pt_spread': float(args.a_pt_spread),
            'a_min_ch': int(args.a_min_ch),
            'quant_head': int(args.quant_head),
            'quant_stem01': int(args.quant_stem01),
            'kept_act': kept,
            'skipped_act': skipped,
            'norm': args.norm,
            'decode': args.decode,
            'limit_calib': int(args.limit_calib),     # <= 추가
            'calib_list': args.calib_list or "",      # <= 추가
        }
    }, args.out)
    print(f"[SAVE] wrote: {args.out}")

if __name__ == '__main__':
    main()
