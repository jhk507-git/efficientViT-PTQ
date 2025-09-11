#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple latency/throughput benchmark for EfficientViT Segmentation models (FP32 or saved INT8-PTQ).

Two modes:
  1) FP32  : --mode fp32  --model-id b2 --ckpt <fp32 ckpt>
  2) INT8  : --mode quant --quant-pt  <ptq_build_int8.py로 저장한 ckpt>

It runs pure forward() timing on random or real images with the same preprocessing
(norm/decode/resize) as the eval scripts. No metric computation here — just speed.

Examples
--------
FP32 baseline
  python scripts/bench_infer.py \
    --mode fp32 --model-id b2 \
    --ckpt weights/efficientvit_seg_b2_ade20k.clean.pt \
    --device cuda --img-size 512 --batch 8 --warmup 50 --iters 200 --channels-last 1

Saved quantized (from ptq_build_int8.py)
  python scripts/bench_infer.py \
    --mode quant --quant-pt checkpoints/quantized/ship_b2_int8_st34_dw_inv.pt \
    --device cuda --img-size 512 --batch 8 --warmup 50 --iters 200 --channels-last 1
"""
from __future__ import annotations
import argparse, os, sys, time, re
from typing import Optional, Tuple, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np

# -----------------------------------------------------------------------------
# EfficientViT import (repo-local)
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
# Minimal image loader (optional)
# -----------------------------------------------------------------------------
class SimpleImageFolder:
    def __init__(self, img_dir: str, img_size: int = 512, norm: str = "imagenet"):
        self.paths = [os.path.join(img_dir, f) for f in os.listdir(img_dir)
                      if f.lower().endswith((".jpg",".jpeg",".png"))]
        self.paths.sort()
        self.size = img_size
        self.norm = norm
        if norm == "imagenet":
            self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
            self.std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
        else:
            self.mean = None; self.std=None
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i) -> torch.Tensor:
        p = self.paths[i % len(self.paths)]
        img = Image.open(p).convert('RGB')
        if self.size and self.size>0:
            img = img.resize((self.size, self.size), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32)/255.0
        x = torch.from_numpy(arr).permute(2,0,1)
        if self.mean is not None:
            x = (x - self.mean)/self.std
        return x

# -----------------------------------------------------------------------------
# Quant wrappers (must mirror ptq_eval_int8_saved.py)
# -----------------------------------------------------------------------------
class SymmetricQuant:
    def __init__(self, bits: int = 8):
        self.bits = bits
        self.qmin = - (2 ** (bits - 1))
        self.qmax = (2 ** (bits - 1)) - 1
    def calc_scale(self, x: torch.Tensor, per_channel: bool, ch_axis: int = 0) -> torch.Tensor:
        if per_channel:
            maxv = x.abs().amax(dim=tuple(d for d in range(x.ndim) if d != ch_axis), keepdim=True).clamp(min=1e-8)
        else:
            maxv = x.abs().amax().clamp(min=1e-8)
        return maxv / self.qmax
    def quantize(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(x / scale), self.qmin, self.qmax)
        return q * scale

class WeightQuantizer(nn.Module):
    def __init__(self, conv: nn.Conv2d, bits: int = 8, per_tensor: bool = False):
        super().__init__()
        self.per_tensor = per_tensor
        self.bits = bits
        self.q = SymmetricQuant(bits)
        self.out_ch_axis = 0
        self.conv = conv
    def forward(self, x):
        w = self.conv.weight
        scale = self.q.calc_scale(w, per_channel=not self.per_tensor, ch_axis=self.out_ch_axis)
        qw = self.q.quantize(w, scale)
        return F.conv2d(x, qw, self.conv.bias, stride=self.conv.stride, padding=self.conv.padding,
                        dilation=self.conv.dilation, groups=self.conv.groups)

class ActQuantizer(nn.Module):
    def __init__(self, bits: int = 8, per_tensor: bool = True):
        super().__init__()
        self.bits = bits
        self.per_tensor = per_tensor
        self.q = SymmetricQuant(bits)
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('ch_scale', torch.tensor([]))
        self._inited = False
        self.enabled = True
    def forward(self, x):
        if not self.enabled:
            return x
        if self.per_tensor:
            s = self.scale
        else:
            s = self.ch_scale.view(1, -1, 1, 1) if self._inited and self.ch_scale.numel() == x.shape[1] else self.q.calc_scale(x, per_channel=False)
        return self.q.quantize(x, s)

# helpers to replace modules ---------------------------------------------------

def get_parent_module(model: nn.Module, name: str):
    parts = name.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]

def replace_module(model: nn.Module, name: str, new_module: nn.Module):
    parent, last = get_parent_module(model, name)
    setattr(parent, last, new_module)

# name filters (same as eval-saved) -------------------------------------------
import re as _re

def match_stage(name: str) -> Optional[int]:
    m = _re.search(r"backbone\.stages\.(\d)\.", name)
    return int(m.group(1)) if m else None

def want_by_stage(name: str, stages: Optional[Tuple[int,...]]):
    if stages is None: return True
    s = match_stage(name)
    return (s in stages) if s is not None else False

def want_head(name: str, quant_head: int) -> bool:
    return (quant_head == 1) if name.startswith('head.') else True

def want_stem01(name: str, quant_stem01: int) -> bool:
    if 'backbone.input_stem.op_list.0' in name or 'backbone.input_stem.op_list.1' in name:
        return quant_stem01 == 1
    return True

def name_included(name: str, includes: List[str]) -> bool:
    return True if not includes else any(k in name for k in includes)

def name_excluded(name: str, excludes: List[str]) -> bool:
    return False if not excludes else any(k and (k in name) for k in excludes)

class TargetSpec:
    def __init__(self, name: str, module: nn.Conv2d):
        self.name = name
        self.module = module

def collect_target_convs(model: nn.Module, stages: Optional[Tuple[int,...]], includes: List[str], excludes: List[str], quant_head: int, quant_stem01: int) -> List[TargetSpec]:
    targets: List[TargetSpec] = []
    for name, m in model.named_modules():
        if not isinstance(m, nn.Conv2d):
            continue
        if not want_by_stage(name, stages):
            continue
        if not want_head(name, quant_head):
            continue
        if not want_stem01(name, quant_stem01):
            continue
        if name_excluded(name, excludes):
            continue
        if not name_included(name, includes):
            continue
        targets.append(TargetSpec(name, m))
    return targets

# -----------------------------------------------------------------------------
# Build models
# -----------------------------------------------------------------------------

def build_fp32(model_id: str, ckpt: str, device: torch.device) -> nn.Module:
    if model_id in ["b0","b1","b2","b3","l1","l2"]:
        arch = f"efficientvit-seg-{model_id}-ade20k"
    else:
        arch = model_id
    print("[EVIT] arch:", arch)
    model = create_efficientvit_seg_model(arch)
    # robust load
    obj = torch.load(ckpt, map_location='cpu')
    sd = None
    if isinstance(obj, dict):
        for k in ["state_dict","model","net","ema","module","model_state","weights"]:
            if k in obj and isinstance(obj[k], dict):
                sd = obj[k]; break
        if sd is None and all(isinstance(v, torch.Tensor) for v in obj.values()):
            sd = obj
    if sd is None:
        raise ValueError("Unsupported checkpoint format")
    new_sd = {(k[7:] if k.startswith('module.') else k): v for k,v in sd.items()}
    _ = model.load_state_dict(new_sd, strict=False)
    model.to(device).eval()
    return model


def build_quant_from_recipe(quant_pt: str, device: torch.device) -> nn.Module:
    ckpt = torch.load(quant_pt, map_location='cpu')
    if not (isinstance(ckpt, dict) and 'state_dict' in ckpt and 'arch' in ckpt):
        print("[WARN] checkpoint is not portable recipe; trying to use pickled model…")
        model = ckpt
        model.to(device).eval()
        return model
    arch = ckpt['arch']
    recipe = ckpt.get('quant', {})
    model = create_efficientvit_seg_model(arch)
    stages = tuple(int(s) for s in recipe.get('stages','').split(',') if s.strip()) if recipe.get('stages') else None
    includes = recipe.get('includes', [])
    excludes = recipe.get('excludes', [])
    targets = collect_target_convs(model, stages, includes, excludes, int(recipe.get('quant_head',1)), int(recipe.get('quant_stem01',0)))
    # weights
    for t in targets:
        wq = WeightQuantizer(t.module, bits=int(recipe.get('w_bits',8)), per_tensor=bool(int(recipe.get('w_per_tensor',0))))
        replace_module(model, t.name, wq)
    # acts (scales loaded from state_dict)
    for t in targets:
        parent, last = get_parent_module(model, t.name)
        old = getattr(parent, last)
        seq = nn.Sequential(old, ActQuantizer(bits=int(recipe.get('a_bits',8)), per_tensor=bool(int(recipe.get('a_per_tensor',1)))))
        setattr(parent, last, seq)
    missing, unexpected = model.load_state_dict(ckpt['state_dict'], strict=False)
    if missing or unexpected:
        print(f"[LOAD] missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device).eval()
    return model

# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description='EfficientViT bench inference (FP32 or saved INT8)')
    ap.add_argument('--mode', type=str, choices=['fp32','quant'], required=True)
    ap.add_argument('--model-id', type=str, default='b2', help='for --mode fp32')
    ap.add_argument('--ckpt', type=str, default='', help='fp32 checkpoint path')
    ap.add_argument('--quant-pt', type=str, default='', help='portable INT8 ckpt path (.pt from ptq_build_int8.py)')
    ap.add_argument('--device', type=str, default='cuda', choices=['cuda','cpu'])
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--channels-last', type=int, default=1, choices=[0,1])
    ap.add_argument('--amp', type=int, default=0, choices=[0,1], help='use autocast fp16/bf16 if available (cuda only)')
    ap.add_argument('--images-dir', type=str, default='', help='optional folder of images for inputs; otherwise random')
    return ap.parse_args()


def main():
    args = parse_args()
    dev = torch.device('cuda' if (args.device=='cuda' and torch.cuda.is_available()) else 'cpu')
    torch.backends.cudnn.benchmark = True

    # build model
    if args.mode == 'fp32':
        if not args.ckpt:
            raise SystemExit('--ckpt is required for --mode fp32')
        model = build_fp32(args.model_id, args.ckpt, dev)
    else:
        if not args.quant_pt:
            raise SystemExit('--quant-pt is required for --mode quant')
        model = build_quant_from_recipe(args.quant_pt, dev)

    if args.channels_last and dev.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)

    # build one batch
    if args.images_dir and os.path.isdir(args.images_dir):
        ds = SimpleImageFolder(args.images_dir, img_size=args.img_size, norm='imagenet')
        if len(ds) == 0:
            raise SystemExit('No images found in --images-dir')
        xb = torch.stack([ds[i] for i in range(min(args.batch, len(ds)))], dim=0)
    else:
        xb = torch.rand(args.batch, 3, args.img_size, args.img_size)
        # imagenet norm (matches eval)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)
        xb = (xb - mean) / std

    if args.channels_last and dev.type == 'cuda':
        xb = xb.to(memory_format=torch.channels_last)

    xb = xb.to(dev, non_blocking=True)

    # warmup
    model.eval()
    with torch.inference_mode():
        for _ in range(args.warmup):
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            _ = model(xb)

    # timed
    times = []
    with torch.inference_mode():
        autocast = torch.cuda.amp.autocast if (dev.type=='cuda' and args.amp) else torch.cpu.amp.autocast
        for _ in range(args.iters):
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            with autocast(enabled=bool(args.amp)):
                _ = model(xb)
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.time()
            times.append((t1 - t0) * 1000.0)

    ms = float(np.mean(times))
    p50 = float(np.percentile(times, 50))
    p95 = float(np.percentile(times, 95))
    fps = (1000.0 / ms) * args.batch

    n_params = sum(p.numel() for p in model.parameters())

    print("\n==== Benchmark ====")
    print(f"mode     : {args.mode}")
    print(f"device   : {dev}")
    print(f"batch    : {args.batch}")
    print(f"img_size : {args.img_size}")
    print(f"channels_last: {bool(args.channels_last)}  amp: {bool(args.amp)}")
    print(f"params   : {n_params/1e6:.2f} M")
    print(f"latency  : mean={ms:.2f} ms  p50={p50:.2f} ms  p95={p95:.2f} ms")
    print(f"throughput: {fps:.2f} images/s")

if __name__ == '__main__':
    main()
