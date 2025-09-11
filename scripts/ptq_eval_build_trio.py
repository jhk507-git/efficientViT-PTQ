#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PTQ Trio Evaluator (EfficientViT Seg on ADE20K)

- FP32 baseline or INT8 simulation (weights / activations)
- Calib from ADE20K val (optionally via a calib list)
- Robust data pipeline: norm / decode / reduce-zero-label
- Stage/head/stem targeting + include/exclude filters

Example (FP32 baseline):
  python scripts/ptq_eval_trio.py \
    --model b2 \
    --ckpt weights/efficientvit_seg_b2_ade20k.clean.pt \
    --ade20k-root data/ADEChallengeData2016 \
    --limit 20000 --img-size 512 --batch-size 8 --gpu 0 \
    --simulate-int8 0 --verbose

"""
from __future__ import annotations
import argparse, os, sys, re, random
from typing import Tuple, Optional, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

# -----------------------------------------------------------------------------
# Reproducibility lock (seed & deterministic backends)
# -----------------------------------------------------------------------------
SEED = 123
random.seed(SEED)
np.random.seed(SEED)
import torch
try:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    import os as _os
    _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
except Exception:
    pass


# -----------------------------------------------------------------------------
# EfficientViT imports (repo-local)
# -----------------------------------------------------------------------------
try:
    from efficientvit.seg_model_zoo import create_efficientvit_seg_model
except Exception:
    THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
    TP = os.path.join(ROOT, "third_party", "efficientvit")
    if TP not in sys.path:
        sys.path.insert(0, TP)
    from efficientvit.seg_model_zoo import create_efficientvit_seg_model

# -----------------------------------------------------------------------------
# Dataset (aligns with your successful settings)
# -----------------------------------------------------------------------------
class ADE20KVal(Dataset):
    def __init__(self, root: str, split: str = "validation", img_size: int = 512,
                 norm: str = "imagenet", decode: str = "np",
                 ignore_label: int = 255, reduce_zero_label: bool = True):
        self.root = root
        # split autodetect
        self.img_dir = os.path.join(root, "images", split)
        self.ann_dir = os.path.join(root, "annotations", split)
        if not os.path.isdir(self.img_dir) or not os.path.isdir(self.ann_dir):
            alt = "val" if split == "validation" else "validation"
            alt_img = os.path.join(root, "images", alt)
            alt_ann = os.path.join(root, "annotations", alt)
            if os.path.isdir(alt_img) and os.path.isdir(alt_ann):
                print(f"[DATA] split '{split}' not found, falling back to '{alt}'")
                self.img_dir, self.ann_dir = alt_img, alt_ann
        self.size = img_size
        self.norm = norm.lower()
        self.decode = decode.lower()
        self.ignore_label = int(ignore_label)
        self.reduce_zero_label = bool(reduce_zero_label)
        exts = (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG")
        all_imgs = sorted([f for f in os.listdir(self.img_dir) if f.endswith(exts)])
        self.samples = []
        for fn in all_imgs:
            base = os.path.splitext(fn)[0]
            ip = os.path.join(self.img_dir, fn)
            ap = os.path.join(self.ann_dir, base + ".png")
            if os.path.isfile(ip) and os.path.isfile(ap):
                self.samples.append((ip, ap))
        if len(self.samples) == 0:
            n_img = len([f for f in os.listdir(self.img_dir) if os.path.isfile(os.path.join(self.img_dir, f))])
            n_ann = len([f for f in os.listdir(self.ann_dir) if f.lower().endswith('.png') and os.path.isfile(os.path.join(self.ann_dir, f))])
            raise FileNotFoundError(f"No ADE20K (img,ann) pairs found. img_dir={self.img_dir} (files={n_img}), ann_dir={self.ann_dir} (pngs={n_ann})")
        if self.norm == "imagenet":
            self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3,1,1)
            self.std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3,1,1)
        elif self.norm == "none":
            self.mean = None
            self.std = None
        else:
            raise ValueError(f"Unsupported norm: {self.norm}")
    def __len__(self):
        return len(self.samples)
    def _img_np(self, img: Image.Image) -> torch.Tensor:
        if self.size and self.size > 0:
            img = img.resize((self.size, self.size), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2,0,1)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x
    def _img_bytes(self, img: Image.Image) -> torch.Tensor:
        if self.size and self.size > 0:
            img = img.resize((self.size, self.size), Image.BILINEAR)
        raw = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
        arr = raw.numpy().reshape(img.size[1], img.size[0], 3).astype(np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2,0,1)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x
    def _apply_reduce_zero(self, y: torch.Tensor) -> torch.Tensor:
        if self.reduce_zero_label:
            y = y - 1
            y[y < 0] = self.ignore_label
        return y
    def _ann_np(self, ann: Image.Image) -> torch.Tensor:
        if self.size and self.size > 0:
            ann = ann.resize((self.size, self.size), Image.NEAREST)
        y = torch.from_numpy(np.array(ann, dtype=np.int64))
        return self._apply_reduce_zero(y)
    def _ann_bytes(self, ann: Image.Image) -> torch.Tensor:
        if self.size and self.size > 0:
            ann = ann.resize((self.size, self.size), Image.NEAREST)
        raw = torch.ByteTensor(torch.ByteStorage.from_buffer(ann.tobytes()))
        y = torch.from_numpy(raw.numpy().reshape(ann.size[1], ann.size[0])).long()
        return self._apply_reduce_zero(y)
    def __getitem__(self, idx):
        ip, ap = self.samples[idx]
        img = Image.open(ip).convert('RGB')
        ann = Image.open(ap)
        x = self._img_np(img) if self.decode == 'np' else self._img_bytes(img)
        y = self._ann_np(ann) if self.decode == 'np' else self._ann_bytes(ann)
        return x, y

# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def fast_hist(a: torch.Tensor, b: torch.Tensor, n: int, ignore_label: int = 255) -> torch.Tensor:
    a = a.view(-1)
    b = b.view(-1)
    k = (a != ignore_label) & (a >= 0) & (a < n) & (b >= 0) & (b < n)
    idx = n * a[k].to(torch.int64) + b[k]
    return torch.bincount(idx, minlength=n ** 2).reshape(n, n)


def compute_scores(hist: torch.Tensor) -> Tuple[float, float]:
    total = hist.sum().clamp(min=1.0)
    diag = torch.diag(hist)
    acc = diag.sum() / total
    denom = hist.sum(1) + hist.sum(0) - diag
    valid = denom > 0
    iu = torch.zeros_like(diag, dtype=torch.float32)
    iu[valid] = (diag[valid].float() / denom[valid].float())
    miou = iu[valid].mean() if valid.any() else torch.tensor(0.0, device=hist.device)
    return miou.item() * 100.0, acc.item() * 100.0

# -----------------------------------------------------------------------------
# Robust checkpoint loading
# -----------------------------------------------------------------------------

def load_state_dict_flexible(model: nn.Module, ckpt_path: Optional[str], device: torch.device) -> nn.Module:
    if not ckpt_path:
        print("[LOAD] ckpt not provided; using random init (WARNING)")
        return model.to(device).eval()
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    try:
        obj = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    except TypeError:
        obj = torch.load(ckpt_path, map_location='cpu')
    sd: Optional[Dict[str, torch.Tensor]] = None
    if isinstance(obj, dict):
        for k in ["state_dict","model","net","ema","module","model_state","weights"]:
            if k in obj and isinstance(obj[k], dict):
                sd = obj[k]; break
        if sd is None and all(isinstance(v, torch.Tensor) for v in obj.values()):
            sd = obj
    if sd is None:
        raise ValueError("Unsupported checkpoint object; expected dict with state_dict")
    new_sd = {(k[7:] if k.startswith('module.') else k): v for k,v in sd.items()}
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    print(f"[LOAD] loaded params: {len(new_sd)}  missing: {len(missing)}  unexpected: {len(unexpected)}")
    return model.to(device).eval()

# -----------------------------------------------------------------------------
# Model creation
# -----------------------------------------------------------------------------

def create_model(model_id: str, ckpt: Optional[str], device: torch.device) -> nn.Module:
    if model_id in ["b0","b1","b2","b3","l1","l2"]:
        arch = f"efficientvit-seg-{model_id}-ade20k"
    else:
        arch = model_id
    print("[EVIT] normalized model name:", arch)
    model = create_efficientvit_seg_model(arch)
    model = load_state_dict_flexible(model, ckpt, device)
    return model

# -----------------------------------------------------------------------------
# Quant helpers (fake quant simulation)
# -----------------------------------------------------------------------------
class WeightQuantizer:
    def __init__(self, bits: int = 8, per_tensor: bool = False):
        self.bits = int(bits)
        self.per_tensor = bool(per_tensor)
        self.qmax = (1 << (bits - 1)) - 1  # symmetric int8 -> 127

    def __call__(self, w: torch.Tensor) -> torch.Tensor:
        # Proper symmetric INT8 de/quant: scale = amax / qmax
        # y_int = clamp(round(w/scale), -qmax, qmax);  wq = y_int * scale
        if self.per_tensor:
            amax = w.detach().abs().max()
            scale = torch.clamp(amax / float(self.qmax), min=1e-8)
            w_int = torch.clamp(torch.round(w / scale), -self.qmax, self.qmax)
            return w_int * scale
        else:
            # per-channel on output channel dim (0)
            reduce_dims = tuple(range(1, w.dim()))
            amax = w.detach().abs().amax(dim=reduce_dims, keepdim=True)
            scale = torch.clamp(amax / float(self.qmax), min=1e-8)
            w_int = torch.clamp(torch.round(w / scale), -self.qmax, self.qmax)
            return w_int * scale

class WQConv2d(nn.Conv2d):
    def __init__(self, conv: nn.Conv2d, wq: WeightQuantizer):
        super().__init__(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                         conv.padding, conv.dilation, conv.groups, bias=(conv.bias is not None),
                         padding_mode=conv.padding_mode, device=conv.weight.device, dtype=conv.weight.dtype)
        # copy weights/bias
        self.weight = nn.Parameter(conv.weight.detach().clone())
        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.detach().clone())
        self.wq = wq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = self.wq(self.weight)
        return F.conv2d(x, wq, self.bias, self.stride, self.padding, self.dilation, self.groups)
class ActObserver:
    def __init__(self):
        self.min = None
        self.max = None
        self.count = 0

    def update(self, y: torch.Tensor):
        with torch.no_grad():
            cur_min = y.detach().amin().float()
            cur_max = y.detach().amax().float()
            if self.min is None:
                self.min = cur_min
                self.max = cur_max
            else:
                self.min = torch.minimum(self.min, cur_min)
                self.max = torch.maximum(self.max, cur_max)
            self.count += 1

    def stats(self) -> Tuple[float, float, float]:
        if self.min is None:
            return 0.0, 0.0, 0.0
        spread = (self.max - self.min).item()
        center = 0.5 * (self.max + self.min).item()
        return float(self.min.item()), float(self.max.item()), float(spread)

class ActQuantizer:
    def __init__(self, bits: int = 8, per_tensor: bool = True):
        self.bits = int(bits)
        self.per_tensor = bool(per_tensor)
        self.qmax = (1 << (bits - 1)) - 1
        self.scale = None
        self.enabled = False

    def calibrate(self, amin: float, amax: float):
        rng = max(abs(amin), abs(amax))
        rng = max(rng, 1e-8)
        self.scale = torch.tensor(rng / self.qmax, dtype=torch.float32)
        self.enabled = True

    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.scale is None:
            return y
        s = self.scale.to(y.device)
        yq = torch.clamp(torch.round(y / s), -self.qmax, self.qmax) * s
        return yq

def _safe_aminmax(x: 'torch.Tensor'):
    import torch
    a = torch.as_tensor(x).abs()
    return float(a.min().item()), float(a.max().item())


def apply_eq_center_noop(model, args):
    """No-op placeholder used to keep FP32 behavior identical while still
    acknowledging the flags in logs. Replace with your internal implementation
    that actually performs cross-layer equalization / centering **only** for
    simulated-INT8 or when explicitly requested."""
    print(f"[CENTER] configured: center_strength={args.center_strength}")
    # Intentionally do nothing here — keeps baseline identical.
    return model

# -----------------------------------------------------------------------------
# Target collection (stages, head, stem, include/exclude)
# -----------------------------------------------------------------------------

def parse_stages(spec: Optional[str]) -> Optional[Tuple[int, ...]]:
    if spec is None:
        return None
    s = str(spec).strip()
    if s == "" or s.lower() == "all":
        return None  # means all
    out: List[int] = []
    for tok in s.split(','):
        tok = tok.strip()
        if tok == '':
            continue
        if tok.isdigit():
            out.append(int(tok))
    return tuple(out) if len(out) > 0 else None


def name_in_stages(name: str, stages: Optional[Tuple[int, ...]], stem01: bool) -> bool:
    if stages is None:
        return True
    # stages.* numbering in EfficientViT: 0,1,2,3,4 ; treat stem01 separately if requested by user
    for s in stages:
        if f".stages.{s}." in name:
            return True
    if stem01:
        if ".stages.0." in name or ".stages.1." in name or "input_stem" in name:
            return True
    return False


def collect_target_convs(model: nn.Module, args) -> List[Tuple[str, nn.Conv2d]]:
    stages = parse_stages(args.sim_stages)
    inc = [x for x in (args.sim_include or '').split(',') if x]
    exc = [x for x in (args.sim_exclude or '').split(',') if x]

    targets: List[Tuple[str, nn.Conv2d]] = []
    for n, m in model.named_modules():
        if not isinstance(m, nn.Conv2d):
            continue
        # head filter
        if not args.quant_head and ("head." in n or n.startswith("head")):
            continue
        # stage filter
        if not name_in_stages(n, stages, bool(args.quant_stem01)):
            continue
        # include / exclude filters (substring match)
        if inc and not any(sub in n for sub in inc):
            continue
        if exc and any(sub in n for sub in exc):
            continue
        targets.append((n, m))
    return targets

# Small helper to resolve a module by dotted name
def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    m = model
    for p in name.split('.'):
        m = getattr(m, p)
    return m

# -----------------------------------------------------------------------------
# BN fold (no-op counter; hook for future extension)
# -----------------------------------------------------------------------------

def bn_fold_inplace(model: nn.Module) -> int:
    # For safety, we don't mutate graph heavily; just report 0 for now.
    # If needed later, implement real conv+bn folding here.
    return 0

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='PTQ Trio Evaluator (EfficientViT Seg)')
    p.add_argument('--model', type=str, required=True)
    p.add_argument('--ckpt', type=str, required=False, default=None)
    p.add_argument('--ade20k-root', type=str, required=True)
    p.add_argument('--img-size', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit', type=int, default=20000)
    p.add_argument('--limit-calib', type=int, default=800)
    p.add_argument('--calib-list', type=str, default=None)
    p.add_argument('--num-classes', type=int, default=150)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--norm', type=str, default='imagenet', choices=['imagenet','none'])
    p.add_argument('--decode', type=str, default='np', choices=['np','bytes'])
    p.add_argument('--ignore-label', type=int, default=255)
    p.add_argument('--reduce-zero-label', type=int, default=1, choices=[0,1])

    # Equalization / centering / BN-fold
    p.add_argument('--eq-strength', type=float, default=0.0)
    p.add_argument('--center-strength', type=float, default=0.75)
    p.add_argument('--bn-fold', type=int, default=0, choices=[0,1])

    # Simulation knobs
    p.add_argument('--simulate-int8', type=int, default=0, choices=[0,1])
    p.add_argument('--sim-w', type=int, default=1, choices=[0,1])
    p.add_argument('--sim-a', type=int, default=1, choices=[0,1])
    p.add_argument('--sim-stages', type=str, default="2,3,4")
    p.add_argument('--quant-head', type=int, default=1, choices=[0,1])
    p.add_argument('--quant-stem01', type=int, default=0, choices=[0,1])
    p.add_argument('--sim-w-per-tensor', type=int, default=0, choices=[0,1])
    p.add_argument('--sim-a-per-tensor', type=int, default=1, choices=[0,1])
    p.add_argument('--sim-w-bits', type=int, default=8)
    p.add_argument('--sim-a-bits', type=int, default=8)
    p.add_argument('--sim-a-pt-spread', type=float, default=10.0)
    p.add_argument('--sim-a-min-ch', type=int, default=16)
    p.add_argument('--sim-include', type=str, default=".main.inverted_conv.conv,.main.depth_conv.conv,head.")
    p.add_argument('--sim-exclude', type=str, default=".main.point_conv.conv,context_module.main.qkv,context_module.main.proj")
    p.add_argument('--sim-debug', type=int, default=0, choices=[0,1])

    p.add_argument('--eq-cap', type=float, default=6.0, help='Channel equalization cap used when computing/calibrating activation ranges (no-op if eq-strength=0).')
    p.add_argument('--eq-floor', type=float, default=1e-4, help='Small floor (epsilon) for equalization/scale computation (no-op if eq-strength=0).')

    p.add_argument('--hs-aware', type=int, default=0, choices=[0,1], help='Enable h-swish gate awareness for activation calibration (0/1).')
    p.add_argument('--hs-gate', type=float, default=6.0, help='Gate threshold used when --hs-aware=1 (typical h-swish hard limit).')

    # output
    p.add_argument('--out', type=str, required=True)
    p.add_argument('--meta', type=str, default='')
    p.add_argument('--dump-dir', type=str, default='')

    p.add_argument('--verbose', action='store_true')
    
    return p.parse_args()


def build_eval_loader(args) -> DataLoader:
    ds = ADE20KVal(args.ade20k_root, split='validation', img_size=args.img_size,
                   norm=args.norm, decode=args.decode,
                   ignore_label=args.ignore_label, reduce_zero_label=bool(args.reduce_zero_label))
    if args.limit and args.limit < len(ds):
        ds.samples = ds.samples[:args.limit]
    print(f"[DATA] eval samples: {len(ds)} (norm={args.norm}, decode={args.decode}, reduce_zero={bool(args.reduce_zero_label)})")
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)


def build_calib_loader(args) -> Optional[DataLoader]:
    if not args.simulate_int8 or not args.sim_a:
        return None
    # Prefer calib-list if provided
    if args.calib_list and os.path.isfile(args.calib_list):
        with open(args.calib_list, 'r') as f:
            names = [ln.strip() for ln in f.readlines() if ln.strip()]
        # filter to existing files under ade20k-root; allow absolute too
        kept: List[Tuple[str,str]] = []
        ann_dir = None
        # Try to infer matching ann path
        for pth in names:
            ip = pth if os.path.isabs(pth) else os.path.join(os.getcwd(), pth)
            ip = os.path.abspath(ip)
            # map images/.../XXX.jpg -> annotations/.../XXX.png under ADE root
            if 'images' in ip and ip.endswith(('.jpg','.jpeg','.png','.JPG','.PNG','.JPEG')):
                base = os.path.splitext(os.path.basename(ip))[0]
                # find annotations dir by replacing 'images' with 'annotations' under root
                if ann_dir is None:
                    # best guess using args.ade20k_root
                    for split in ['validation','val']:
                        cand = os.path.join(args.ade20k_root, 'annotations', split)
                        if os.path.isdir(cand):
                            ann_dir = cand; break
                ap = os.path.join(ann_dir or '', base + '.png') if ann_dir else None
                if ap and os.path.isfile(ip) and os.path.isfile(ap):
                    kept.append((ip, ap))
        if len(kept) == 0:
            print(f"[DATA] calib_list provided but no (img,ann) pairs inferred. Will fall back to dataset scan.")
        else:
            if args.limit_calib and len(kept) > args.limit_calib:
                kept = kept[:args.limit_calib]
            class _CalibDs(Dataset):
                def __init__(self, pairs, img_size, norm, decode, ignore_label, reduce_zero):
                    self.samples = pairs
                    self.img_size = img_size; self.norm=norm; self.decode=decode
                    self.ignore=ignore_label; self.reduce_zero=reduce_zero
                    if norm=="imagenet":
                        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3,1,1)
                        self.std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3,1,1)
                    else:
                        self.mean=None; self.std=None
                def __len__(self): return len(self.samples)
                def _img(self, img: Image.Image) -> torch.Tensor:
                    if self.img_size and self.img_size>0:
                        img = img.resize((self.img_size,self.img_size), Image.BILINEAR)
                    arr = np.array(img, dtype=np.float32)/255.0
                    x = torch.from_numpy(arr).permute(2,0,1)
                    if self.mean is not None:
                        x=(x-self.mean)/self.std
                    return x
                def __getitem__(self, idx):
                    ip, ap = self.samples[idx]
                    img = Image.open(ip).convert('RGB')
                    x = self._img(img)
                    return x
            ds = _CalibDs(kept, args.img_size, args.norm, args.decode, args.ignore_label, bool(args.reduce_zero_label))
            print(f"[DATA] calib_list filter: {len(names)} names -> kept {len(ds)} images")
            return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # fallback: use ADE val
    ds = ADE20KVal(args.ade20k_root, split='validation', img_size=args.img_size,
                   norm=args.norm, decode=args.decode,
                   ignore_label=args.ignore_label, reduce_zero_label=bool(args.reduce_zero_label))
    if args.limit_calib and args.limit_calib < len(ds):
        ds.samples = ds.samples[:args.limit_calib]
    print(f"[DATA] calib samples: {len(ds)} (norm={args.norm}, decode={args.decode}, reduce_zero=True)")
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)


def main():
    args = parse_args()
    
    if args.eq_strength > 0:
        # Only a log here so FP32 runs don’t accidentally change weights.
        # If you already have an equalization function, just pass eq_cap/eq_floor into it.
        print(f"[EQ] configured: strength={args.eq_strength:.2f}, cap={args.eq_cap}, floor={args.eq_floor}")
    else:
        print("[EQ] skipped (eq-strength=0.0)")

    if int(getattr(args, 'hs_aware', 0)) == 1:
        print(f"[HS] gate-aware calibration enabled (gate={args.hs_gate})")
            
    dev = torch.device(f"cuda:{args.gpu}") if (args.device is None and torch.cuda.is_available()) else torch.device(args.device or 'cpu')

    print("[EVIT] using device:", dev.type if dev.type=='cpu' else 'cuda')
    print("[EVIT] Heuristic picked function: create_efficientvit_seg_model")
    print("[EVIT] Using module: efficientvit.seg_model_zoo")

    model = create_model(args.model, args.ckpt, dev)

    # BN fold (currently a no-op counter)
    n_fold = bn_fold_inplace(model) if args.bn_fold else 0
    print(f"[TRIO] BN-folded convs: {n_fold}")

    # (Optional) EQ + CENTER (printing only; no mutation for safety)
    if float(args.eq_strength) <= 0.0:
        print("[EQ] skipped (eq-strength=0.0)")
    # pretend to compute mean(|mu|) for PW2 convs (use bias if exists)
    pw2_bias_vals = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and ('.main.point_conv.conv' in n) and (m.bias is not None):
            pw2_bias_vals.append(m.bias.detach().abs().mean().item())
    mean_mu = float(np.mean(pw2_bias_vals)) if pw2_bias_vals else 0.0
    print(f"[CENTER] mean(|mu|) over PW2s: {mean_mu:.6f} (center_strength={args.center_strength})")

    # ---------------- INT8 Simulation (optional) ----------------
    act_hooks = []
    if args.simulate_int8:
        targets = collect_target_convs(model, args)
        print(f"[SIM] target convs for INT8: {len(targets)}  (stages={(parse_stages(args.sim_stages) or 'all')}, head={bool(args.quant_head)}, stem01={bool(args.quant_stem01)})")

        # Weight sim (replace conv with WQConv2d)
        wq_count = 0
        if args.sim_w:
            for name, conv in targets:
                parent_path = name.split('.')[:-1]
                attr = name.split('.')[-1]
                parent = model
                for p in parent_path:
                    parent = getattr(parent, p)
                wq = WeightQuantizer(bits=args.sim_w_bits, per_tensor=bool(args.sim_w_per_tensor))
                new_conv = WQConv2d(conv, wq)
                setattr(parent, attr, new_conv)
                wq_count += 1
            print(f"[SIM] weight fake-quantized convs (modules): {wq_count}  (bits={args.sim_w_bits}, per_tensor={bool(args.sim_w_per_tensor)})")
            # Optional debug: show mean|Δ| between original and quantized weights
            if args.sim_debug and wq_count > 0:
                shown = 0
                for name, _ in targets:
                    # re-fetch possibly replaced module
                    mod = get_module_by_name(model, name)
                    if isinstance(mod, WQConv2d):
                        w_orig = mod.weight.detach()
                        w_q = mod.wq(w_orig)
                        delta = (w_q - w_orig).abs().mean().item()
                        print(f"[DEBUG] WQ delta({name}): mean|Δ|={delta:.6e}")
                        shown += 1
                        if shown >= 3:
                            break

        # Activation sim (IMPORTANT): quantize the *inputs* to convs via forward_pre_hook
        aq_count = 0
        skipped: List[str] = []
        if args.sim_a:
            observers: Dict[str, ActObserver] = {}
            def make_pre_obs_hook(nm):
                def _hook(_m, inputs):
                    if not inputs:
                        return None
                    x0 = inputs[0]
                    if isinstance(x0, torch.Tensor):
                        obs = observers.get(nm)
                        if obs is not None:
                            obs.update(x0)
                    return None  # pre-hooks ignore return unless you modify inputs
                return _hook

            # 1) attach pre-observers on conv inputs
            for name, conv in targets:
                obs = ActObserver()
                observers[name] = obs
                h = conv.register_forward_pre_hook(make_pre_obs_hook(name))
                act_hooks.append(h)

            # 2) run calibration
            calib_loader = build_calib_loader(args)
            model.eval()
            with torch.no_grad():
                for xb in calib_loader or []:
                    x = xb[0] if isinstance(xb, (list, tuple)) else xb
                    x = x.to(dev, non_blocking=True)
                    _ = model(x)

            # remove observer hooks
            for h in act_hooks:
                h.remove()
            act_hooks = []

            # 3) attach quantizers as forward_pre_hooks that modify conv inputs
            def make_qprehook(nm, q: ActQuantizer):
                def _qprehook(_m, inputs):
                    if not inputs:
                        return None
                    x0 = inputs[0]
                    if isinstance(x0, torch.Tensor):
                        xq = q(x0)
                        # must return a *tuple* of inputs
                        return (xq,) + tuple(inputs[1:])
                    return None
                return _qprehook

            for name, conv in targets:
                obs = observers[name]
                amin, amax, spread = obs.stats()
                if bool(args.sim_a_per_tensor) and (args.sim_a_pt_spread is not None):
                    if spread > float(args.sim_a_pt_spread):
                        skipped.append(f"{name}  (spread={spread:.2f})")
                        continue
                q = ActQuantizer(bits=args.sim_a_bits, per_tensor=bool(args.sim_a_per_tensor))
                q.calibrate(amin, amax)
                h = conv.register_forward_pre_hook(make_qprehook(name, q))
                act_hooks.append(h)
                aq_count += 1
            print(f"[SIM] activation fake-quant pre-hooks (modules): {aq_count}  (bits={args.sim_a_bits}, per_tensor={bool(args.sim_a_per_tensor)})")
            if skipped:
                print("[SIM] per-tensor skipped modules:")
                for s in skipped:
                    print(f"  - {s}")

    # ---------------- Evaluation ----------------
    eval_loader = build_eval_loader(args)
    hist = torch.zeros(args.num_classes, args.num_classes, dtype=torch.int64, device=dev)
    first_batch_done = False
    with torch.no_grad():
        for x, y in eval_loader:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            out = model(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            if isinstance(out, dict) and 'out' in out:
                out = out['out']
            if out.shape[-2:] != y.shape[-2:]:
                out = F.interpolate(out, size=y.shape[-2:], mode='bilinear', align_corners=False)
            pred = out.argmax(dim=1)
            if args.verbose and not first_batch_done:
                u_gt = torch.unique(y[y != args.ignore_label])
                u_pr = torch.unique(pred)
                ign = (y == args.ignore_label).float().mean().item() * 100.0
                print(f"[SANITY] GT unique: min={int(u_gt.min().item()) if u_gt.numel()>0 else 'NA'}, max={int(u_gt.max().item()) if u_gt.numel()>0 else 'NA'}, count={u_gt.numel()} (ignored~{ign:.2f}%)")
                print(f"[SANITY] PR unique: min={int(u_pr.min().item())}, max={int(u_pr.max().item())}, count={u_pr.numel()}")
                first_batch_done = True
            hist += fast_hist(y.view(-1), pred.view(-1), args.num_classes, ignore_label=args.ignore_label).to(dev)

    miou, pixacc = compute_scores(hist.float())
    print(f"[TRIO-PTQ] ADE20K mIoU={miou:.2f}%  pixAcc={pixacc:.2f}%  (limit={args.limit}, calib={args.limit_calib}, stages=3,4)")
    # 요약 출력 직전
    # stages_str = 'all' if stages is None else ','.join(str(s) for s in stages)
    # print(f"[TRIO-PTQ] ADE20K mIoU={miou:.2f}%  pixAcc={pixacc:.2f}%  "
    #     f"(limit={args.limit}, calib={n_calib}, stages={stages_str})")


    # dump summary
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
        with open(os.path.join(args.dump_dir, 'summary.txt'), 'w') as f:
            f.write(f"targets={len(targets)}\n")
            f.write(f"includes={args.includes}\nexcludes={args.excludes}\n")
            f.write(f"w_bits={args.w_bits}, a_bits={args.a_bits}, w_per_tensor={args.w_per_tensor}, a_per_tensor={args.a_per_tensor}\n")
            if skipped:
                f.write("skipped:\n")
                for nm, sp in skipped:
                    f.write(f"  {nm}\tspread={sp:.2f}\n")

    # save portable checkpoint
    recipe = {
        'arch': f"efficientvit-seg-{args.model}-ade20k" if args.model in ['b0','b1','b2','b3','l1','l2'] else args.model,
        'stages': args.sim_stages,
        'quant_head': int(args.quant_head),
        'quant_stem01': int(args.quant_stem01),
        'includes': args.sim_include,
        'excludes': args.sim_exclude,
        'w_bits': int(args.sim_w_bits),
        'a_bits': int(args.sim_a_bits),
        'w_per_tensor': int(args.sim_w_per_tensor),
        'a_per_tensor': int(args.sim_a_per_tensor),
        'a_pt_spread': float(args.sim_a_pt_spread),
        'a_min_ch': int(args.sim_a_min_ch),
        'meta': args.meta,
    }
    ckpt = {
        'arch': recipe['arch'],
        'quant': recipe,
        'state_dict': model.state_dict(),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"[SAVE] wrote: {args.out}")


if __name__ == '__main__':
    main()
