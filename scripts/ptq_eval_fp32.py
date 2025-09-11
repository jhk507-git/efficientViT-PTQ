#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FP32 EfficientViT Segmentation Evaluation on ADE20K

- Loads the original FP32 checkpoint (no INT8 wrappers)
- Matches data pipeline options used in your experiments (norm/decode/reduce_zero_label)
- Reports mIoU / pixel Accuracy

Usage (example):
  python scripts/ptq_eval_fp32.py \
    --model b2 \
    --ckpt weights/efficientvit_seg_b2_ade20k.clean.pt \
    --ade20k-root data/ADEChallengeData2016 \
    --img-size 512 --batch-size 8 --limit 20000 \
    --device cuda \
    --norm imagenet --decode np \
    --ignore-label 255 --reduce-zero-label 1 \
    --verbose
"""
from __future__ import annotations
import argparse, os, sys
from typing import Tuple, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

# ---- EfficientViT imports (repo-local) ----
try:
    from efficientvit.seg_model_zoo import create_efficientvit_seg_model
except Exception:
    THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
    TP = os.path.join(ROOT, "third_party", "efficientvit")
    if TP not in sys.path:
        sys.path.insert(0, TP)
    from efficientvit.seg_model_zoo import create_efficientvit_seg_model

# ----------------------
# Dataset (aligns with your trio/eval options)
# ----------------------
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

# ----------------------
# Metrics
# ----------------------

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

# ----------------------
# Checkpoint loading (robust)
# ----------------------

def load_state_dict_flexible(model: nn.Module, ckpt_path: str, device: torch.device) -> nn.Module:
    if not ckpt_path:
        print("[LOAD] ckpt not provided; using random init (WARNING)")
        return model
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
    model.to(device).eval()
    return model

# ----------------------
# Model creation
# ----------------------

def create_model(model_id: str, ckpt: str, device: torch.device) -> nn.Module:
    if model_id in ["b0","b1","b2","b3","l1","l2"]:
        arch = f"efficientvit-seg-{model_id}-ade20k"
    else:
        arch = model_id
    print("[EVIT] normalized model name:", arch)
    model = create_efficientvit_seg_model(arch)
    model = load_state_dict_flexible(model, ckpt, device)
    return model

# ----------------------
# Argparse / main
# ----------------------

def parse_args():
    p = argparse.ArgumentParser(description='FP32 Eval (EfficientViT Seg)')
    p.add_argument('--model', type=str, default='b2')
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--ade20k-root', type=str, required=True)
    p.add_argument('--img-size', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit', type=int, default=20000)
    p.add_argument('--num-classes', type=int, default=150)
    p.add_argument('--ignore-label', type=int, default=255)
    p.add_argument('--reduce-zero-label', type=int, default=1, choices=[0,1])
    p.add_argument('--device', type=str, default='cuda', choices=['cuda','cpu'])
    p.add_argument('--norm', type=str, default='imagenet', choices=['imagenet','none'])
    p.add_argument('--decode', type=str, default='np', choices=['np','bytes'])
    p.add_argument('--verbose', action='store_true')
    return p.parse_args()


def build_eval_loader(args) -> DataLoader:
    ds = ADE20KVal(args.ade20k_root, split='validation', img_size=args.img_size,
                   norm=args.norm, decode=args.decode,
                   ignore_label=args.ignore_label, reduce_zero_label=bool(args.reduce_zero_label))
    if args.limit and args.limit < len(ds):
        ds.samples = ds.samples[:args.limit]
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)


def main():
    args = parse_args()
    device = torch.device('cuda' if (args.device=='cuda' and torch.cuda.is_available()) else 'cpu')

    print(f"[LOAD] model: {args.model}")
    model = create_model(args.model, args.ckpt, device)
    loader = build_eval_loader(args)

    hist = torch.zeros(args.num_classes, args.num_classes, dtype=torch.int64, device=device)
    first_batch_done = False
    # breakpoint()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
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
            hist += fast_hist(y.view(-1), pred.view(-1), args.num_classes, ignore_label=args.ignore_label).to(device)

    miou, pixacc = compute_scores(hist.float())
    print(f"[FP32] ADE20K mIoU={miou:.2f}%  pixAcc={pixacc:.2f}%  (limit={args.limit})")

if __name__ == '__main__':
    main()
