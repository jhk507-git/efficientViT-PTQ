# 1) 폴더 만들기
mkdir -p models quant export scripts tools ckpts data

# 2) requirements.txt
cat > requirements.txt << 'R'
torch>=2.1
torchvision>=0.16
numpy
opencv-python
Pillow
tqdm
pyyaml
onnx>=1.15
onnxsim
R

# 3) scripts/setup_env.sh
cat > scripts/setup_env.sh << 'R'
#!/usr/bin/env bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
R
chmod +x scripts/setup_env.sh

# 4) tools/download_ckpt.py
mkdir -p tools
cat > tools/download_ckpt.py << 'R'
import argparse
from pathlib import Path
import urllib.request

URLS = {
    "b2": "https://huggingface.co/han-cai/efficientvit-seg/resolve/main/efficientvit_seg_b2_ade20k.pt",
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["b2"], required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    url = URLS[args.model]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {out}")
    urllib.request.urlretrieve(url, out)
    print("Done.")
R

# 5) scripts/make_calib_list.py
cat > scripts/make_calib_list.py << 'R'
import argparse, os, glob

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ade20k-root', required=True)
    ap.add_argument('--out', default='data/calib_ade20k_512.txt')
    ap.add_argument('--max-imgs', type=int, default=500)
    args = ap.parse_args()

    img_dir = os.path.join(args.ade20k_root, 'images', 'training')
    exts = ['*.jpg', '*.jpeg', '*.png']
    imgs = []
    for e in exts:
        imgs += glob.glob(os.path.join(img_dir, '**', e), recursive=True)
    imgs = imgs[:args.max_imgs]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        for p in imgs:
            f.write(p+'\n')
    print('Wrote', args.out, len(imgs))
R

# 6) models/efficientvit_loader.py (실제 로더는 이후 수정)
cat > models/efficientvit_loader.py << 'R'
import torch
import torch.nn as nn
from pathlib import Path

class Identity(nn.Module):
    def forward(self, x): return x

class SegWrapper(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core
    def forward(self, x):
        return self.core(x)

def load_efficientvit_seg(model_name: str, ckpt_path: str, device='cuda') -> nn.Module:
    # TODO: 실제 EfficientViT-Seg create 함수로 교체 필요
    core = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 150, 1)
    )
    model = SegWrapper(core).eval().to(device)
    if Path(ckpt_path).exists():
        try:
            sd = torch.load(ckpt_path, map_location='cpu')
            if isinstance(sd, dict):
                model.load_state_dict(sd, strict=False)
        except Exception:
            pass
    return model
R

# 7) quant/* 기본 구성
cat > quant/observers.py << 'R'
import torch, torch.nn as nn

class MinMaxObserver(nn.Module):
    def __init__(self, percentile=None, eps=1e-8):
        super().__init__()
        self.register_buffer('min_val', torch.tensor(float('inf')))
        self.register_buffer('max_val', torch.tensor(float('-inf')))
        self.percentile = percentile
        self.eps = eps
        self.samples = [] if percentile is not None else None

    @torch.no_grad()
    def observe(self, x):
        if self.percentile is None:
            self.min_val = torch.minimum(self.min_val, x.min())
            self.max_val = torch.maximum(self.max_val, x.max())
        else:
            self.samples.append(x.detach().float().flatten())

    @torch.no_grad()
    def calc_range(self):
        if self.percentile is None:
            return self.min_val.item(), self.max_val.item()
        s = torch.cat(self.samples, dim=0)
        lo = torch.quantile(s, 0.0005)
        hi = torch.quantile(s, 0.9995)
        return lo.item(), hi.item()
R

cat > quant/trio_tricks.py << 'R'
import torch, torch.nn as nn

@torch.no_grad()
def channel_wise_migration_to_weights(conv_w: torch.Tensor, act_range_per_channel):
    scales = torch.tensor(act_range_per_channel, device=conv_w.device).view(-1,1,1,1)
    return conv_w / (scales + 1e-8)

@torch.no_grad()
def filter_wise_shift(x: torch.Tensor):
    mean = x.mean(dim=(0,2,3), keepdim=True)
    return x - mean, mean.squeeze()

class Log2Quant(nn.Module):
    def __init__(self, bits=4):
        super().__init__()
        self.levels = 2 ** bits
    def forward(self, x):
        eps = 1e-12
        sign = torch.sign(x)
        mag = torch.clamp(x.abs(), min=eps)
        k = torch.round(torch.log2(mag))
        return sign * torch.pow(2.0, k)
R

cat > quant/quant_modules.py << 'R'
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
    def forward(self, w):
        if self.per_channel:
            dim = 0
            w_flat = w.transpose(dim, -1).contiguous().view(w.shape[dim], -1)
            maxv = w_flat.abs().max(dim=1)[0]
            scale = torch.clamp(maxv / max((1<<(self.bit-1))-1, 1), min=1e-8)
            q = torch.round((w.transpose(dim, -1)/scale.view([-1]+[1]*(w.dim()-1))))
            q = torch.clamp(q, - (1<<(self.bit-1)), (1<<(self.bit-1))-1)
            return (q * scale.view([-1]+[1]*(w.dim()-1))).transpose(dim, -1)
        maxv = w.abs().max()
        scale = max(maxv / max((1<<(self.bit-1))-1, 1), 1e-8)
        q = torch.clamp(torch.round(w/scale), - (1<<(self.bit-1)), (1<<(self.bit-1))-1)
        return q * scale
R

cat > quant/bn_fold.py << 'R'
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
R

cat > quant/dataset_ade20k.py << 'R'
from torch.utils.data import Dataset
import cv2

class ADE20KCalib(Dataset):
    def __init__(self, img_list_file, img_size=512):
        with open(img_list_file) as f:
            self.imgs = [line.strip() for line in f if line.strip()]
        self.img_size = img_size
    def __len__(self): return len(self.imgs)
    def __getitem__(self, idx):
        path = self.imgs[idx]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype('float32')/255.0
        img = (img - 0.5)/0.5
        return img.transpose(2,0,1)
R

cat > quant/metrics.py << 'R'
import torch
def fast_confusion_matrix(pred, target, num_classes):
    k = (target >= 0) & (target < num_classes)
    return torch.bincount(
        num_classes * target[k].to(torch.int64) + pred[k],
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)

@torch.no_grad()
def miou(preds, targets, num_classes):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for p, t in zip(preds, targets):
        cm += fast_confusion_matrix(p.flatten(), t.flatten(), num_classes)
    iu = torch.diag(cm) / (cm.sum(1) + cm.sum(0) - torch.diag(cm) + 1e-10)
    return iu.mean().item()
R

cat > quant/calib.py << 'R'
import torch
from .quant_modules import FakeQuantAct

@torch.no_grad()
def run_calibration(model, dataloader, act_modules):
    model.eval()
    for act in act_modules: act.calibrated = False
    for batch in dataloader:
        x = torch.as_tensor(batch).cuda(non_blocking=True)
        _ = model(x)
    for act in act_modules:
        if not act.calibrated: act._calc_qparams()
R

cat > quant/utils.py << 'R'
import torch.nn as nn
from .quant_modules import FakeQuantAct, FakeQuantWeight

def attach_observers(model: nn.Module):
    act_modules = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            fq_w = FakeQuantWeight(bit=8, per_channel=True)
            def pre_hook(mod, inp, fq=fq_w):
                mod.weight = nn.Parameter(fq(mod.weight))
            m.register_forward_pre_hook(pre_hook)

            fq_a = FakeQuantAct(bit=8, percentile=99.9)
            def post_hook(mod, inp, out, fq=fq_a):
                return fq(out)
            m.register_forward_hook(post_hook)
            act_modules.append(fq_a)
    return act_modules
R

cat > quant/ptq_runner.py << 'R'
import argparse, torch
from torch.utils.data import DataLoader
from models.efficientvit_loader import load_efficientvit_seg
from .dataset_ade20k import ADE20KCalib
from .utils import attach_observers
from .calib import run_calibration
from .bn_fold import fold_all_bn

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--ade20k-root', required=True)
    ap.add_argument('--calib-list', required=True)
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--eval-after-calib', action='store_true')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_efficientvit_seg(args.model, args.ckpt, device=device)

    fold_all_bn(model)
    act_modules = attach_observers(model)

    ds = ADE20KCalib(args.calib_list, img_size=args.img_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    run_calibration(model, dl, act_modules)

    if args.eval_after_calib:
        print("[Note] Attach your ADE20K val evaluator to measure mIoU here.")

    out = f"ckpts/{args.model}_ptq_fakequant.pth"
    torch.save(model.state_dict(), out)
    print("Saved:", out)
R

# 8) export/export_onnx.py
cat > export/export_onnx.py << 'R'
import argparse, torch
from models.efficientvit_loader import load_efficientvit_seg

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='out.onnx')
    ap.add_argument('--img-size', type=int, default=512)
    args = ap.parse_args()

    model = load_efficientvit_seg(args.model, args.ckpt, device='cpu').eval()
    dummy = torch.randn(1,3,args.img_size,args.img_size)
    torch.onnx.export(model, dummy, args.out, opset_version=17,
                      input_names=['input'], output_names=['logits'])
    print('Exported', args.out)
R

echo "Scaffold written."

