# scripts/ptq_eval_int8_saved.py
import argparse, os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from efficientvit.seg_model_zoo import create_efficientvit_seg_model

# ---------------------------
# Dataset (ptq_eval_trio.py와 동일한 전처리/라벨 처리)
# ---------------------------
class ADE20KVal(torch.utils.data.Dataset):
    def __init__(self, root, split='validation', img_size=512, norm='imagenet', decode='np',
                 ignore_label=255, reduce_zero_label=True, limit=None):
        self.img_dir = os.path.join(root, 'images', split)
        self.ann_dir = os.path.join(root, 'annotations', split)
        if not os.path.isdir(self.img_dir): raise FileNotFoundError(self.img_dir)
        if not os.path.isdir(self.ann_dir): raise FileNotFoundError(self.ann_dir)
        files = sorted([f for f in os.listdir(self.img_dir) if f.endswith('.jpg')])
        if limit: files = files[:limit]
        self.files = files
        self.img_size = img_size
        self.norm = norm
        self.decode = decode
        self.ignore_label = int(ignore_label)
        self.reduce_zero_label = bool(reduce_zero_label)

    def __len__(self): return len(self.files)

    def _load_img(self, p):
        img = Image.open(p).convert('RGB')
        if self.img_size:
            img = img.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        x = np.asarray(img).transpose(2,0,1).astype(np.float32)/255.0
        if self.norm == 'imagenet':
            mean = np.array([0.485,0.456,0.406], dtype=np.float32)[:,None,None]
            std  = np.array([0.229,0.224,0.225], dtype=np.float32)[:,None,None]
            x = (x-mean)/std
        return torch.from_numpy(x)

    # --- in ADE20KVal._load_mask(...) ---
    def _load_mask(self, p_png):
        y = Image.open(p_png)
        if self.img_size:
            y = y.resize((self.img_size, self.img_size), resample=Image.NEAREST)
        y = np.array(y).astype(np.int64)  # H, W

        if self.reduce_zero_label:
            # 정석: 전체를 -1 시프트 → -1(=원래 0)만 ignore로 보냄
            y = y - 1
            y[y == -1] = self.ignore_label

        # 안전장치: 클래스 범위를 벗어나는 값은 전부 ignore로
        y[(y < 0) | (y >= 150)] = self.ignore_label
        return torch.from_numpy(y)


    def __getitem__(self, i):
        jpg = self.files[i]
        png = jpg.replace('.jpg', '.png')
        x = self._load_img(os.path.join(self.img_dir, jpg))
        y = self._load_mask(os.path.join(self.ann_dir, png))
        return x, y

# ---------------------------
# Confusion/metrics (ptq_eval_trio.py와 동일)
# ---------------------------
def _fast_hist(pred, label, n_class, ignore_index=255):
    # ignore와 클래스 범위 밖 라벨을 전부 마스킹
    valid = (label != ignore_index) & (label >= 0) & (label < n_class)
    if valid.sum() == 0:
        return torch.zeros((n_class, n_class), device=pred.device, dtype=torch.float64)
    label_v = label[valid]
    pred_v  = pred[valid].clamp(0, n_class - 1)
    idx = (label_v * n_class + pred_v).to(torch.int64)
    hist = torch.bincount(idx, minlength=n_class * n_class).reshape(n_class, n_class).to(torch.float64)
    return hist

@torch.no_grad()
def evaluate(model, root, img_size, batch, device, norm, decode,
             ignore_label=255, reduce_zero=True, limit=20000, verbose=False):
    num_classes = 150
    ds = ADE20KVal(root, 'validation', img_size, norm, decode, ignore_label, reduce_zero, limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)
    model.eval()

    # SANITY용 전역 통계
    gt_seen = set()
    pr_seen = set()
    gt_min, gt_max = 10**9, -10**9
    pr_min, pr_max = 10**9, -10**9
    ignored_ratio = []

    total_hist = torch.zeros((num_classes, num_classes), device=device, dtype=torch.float64)
    total_pix = 0
    correct_pix = 0

    for x, y in dl:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        out = model(x)
        if isinstance(out,(list,tuple)): out = out[0]  # [B,C,h,w]

        # **핵심**: logits 해상도를 GT에 맞춰 업샘플
        if out.shape[-2:] != y.shape[-2:]:
            out = F.interpolate(out, size=y.shape[-2:], mode='bilinear', align_corners=False)

        pred = out.argmax(dim=1)  # [B,H,W]

        # pixel acc
        valid = (y != ignore_label)
        total_pix += valid.sum().item()
        correct_pix += ((pred == y) & valid).sum().item()

        # mIoU hist
        for b in range(pred.shape[0]):
            total_hist += _fast_hist(pred[b], y[b], num_classes, ignore_index=ignore_label)

        # SANITY: unique 클래스 통계
        gtu = torch.unique(y[y != ignore_label]).detach().cpu().tolist()
        pru = torch.unique(pred).detach().cpu().tolist()
        for v in gtu: gt_seen.add(int(v))
        for v in pru: pr_seen.add(int(v))
        if len(gtu):
            gt_min = min(gt_min, min(gtu)); gt_max = max(gt_max, max(gtu))
        if len(pru):
            pr_min = min(pr_min, min(pru)); pr_max = max(pr_max, max(pru))
        if y.numel():
            ignored_ratio.append( float((y==ignore_label).sum().item()) / float(y.numel()) )

    iu = torch.diag(total_hist) / (total_hist.sum(1) + total_hist.sum(0) - torch.diag(total_hist) + 1e-10)
    miou = iu[torch.isfinite(iu)].mean().item() * 100.0
    pixacc = (correct_pix / max(total_pix,1)) * 100.0

    # SANITY 로그 형식 맞추기
    ign = (np.mean(ignored_ratio)*100.0) if len(ignored_ratio) else 0.0
    print(f"[DATA] eval samples: {len(ds)} (norm={norm}, decode={decode}, reduce_zero={bool(reduce_zero)})")
    if len(gt_seen)==0:  # 비어있으면 형식 유지
        print(f"[SANITY] GT unique: min=0, max=0, count=0 (ignored~{ign:.2f}%)")
    else:
        print(f"[SANITY] GT unique: min={gt_min}, max={gt_max}, count={len(gt_seen)} (ignored~{ign:.2f}%)")
    if len(pr_seen)==0:
        print(f"[SANITY] PR unique: min=0, max=0, count=0")
    else:
        print(f"[SANITY] PR unique: min={pr_min}, max={pr_max}, count={len(pr_seen)}")

    return miou, pixacc

# ---------------------------
# (나머지: 저장 모델 로드 & 정량화 재부착 – 기존 것 그대로 사용)
# ---------------------------
def _normalize_arch(name: str):
    n = (name or "").strip().lower()
    if n.startswith("efficientvit-seg-"): return n
    short = {"b0","b1","b2","b3","l1","l2"}
    if n in short: return f"efficientvit-seg-{n}-ade20k"
    return "efficientvit-seg-b2-ade20k"

def _in_stages(name: str, stages, head: bool, stem01: bool):
    if name.startswith('backbone.stages.'):
        try: return int(name.split('.')[2]) in stages
        except: return False
    if head and name.startswith('head.'): return True
    if stem01 and name.startswith('backbone.input_stem.'): return True
    return False

def _match_any(name: str, keys):
    for k in keys:
        if k and (k in name): return True
    return False

def _select_target_convs(model: nn.Module, stages, include: str, exclude: str, head: bool, stem01: bool):
    inc = tuple([s.strip() for s in (include or "").split(',') if s.strip()])
    exc = tuple([s.strip() for s in (exclude or "").split(',') if s.strip()])
    out = []
    for n,m in model.named_modules():
        if isinstance(m, nn.Conv2d) and _in_stages(n, stages, head, stem01):
            if inc and not _match_any(n, inc):  # include가 있으면 매칭된 것만
                continue
            if exc and _match_any(n, exc):      # exclude는 제외
                continue
            out.append((n,m))
    return out

class _WQ(nn.Module):
    def __init__(self, bits=8, per_tensor=False):
        super().__init__()
        self.qmin, self.qmax = 0, 2**bits-1
        self.per_tensor = per_tensor
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zp', torch.tensor(0))
    @torch.no_grad()
    def calibrate(self, w):
        if self.per_tensor:
            mn, mx = float(w.min()), float(w.max())
            mx = max(mx,1e-8); mn = min(mn,0.0)
            s = (mx-mn)/(self.qmax-self.qmin); zp = int(round(self.qmin - mn/(s+1e-12)))
            self.scale.copy_(torch.tensor(max(s,1e-8))); self.zp.copy_(torch.tensor(max(min(zp,self.qmax),self.qmin)))
        else:
            oc = w.shape[0]; v = w.view(oc,-1)
            mn = v.min(dim=1).values; mx = v.max(dim=1).values
            mx = torch.maximum(mx, torch.tensor(1e-8, device=mx.device))
            mn = torch.minimum(mn, torch.zeros_like(mn))
            s = (mx-mn)/(self.qmax-self.qmin); zp = torch.round(self.qmin - mn/(s+1e-12)).to(torch.int)
            self.scale = s.view(-1,1,1,1).detach(); self.zp = zp.view(-1,1,1,1).detach()
    def __call__(self, w):
        s,z = self.scale,self.zp
        q = torch.clamp(torch.round(w/s + z), self.qmin, self.qmax)
        return (q - z)*s

def _attach_wq(model, targets, bits=8, per_tensor=False):
    cnt=0
    for _,m in targets:
        wq = _WQ(bits, per_tensor); wq.calibrate(m.weight.data)
        orig = m.forward
        def _fwd(self, x, _orig=orig, _wq=wq):
            return F.conv2d(x, _wq(self.weight), self.bias, self.stride, self.padding, self.dilation, self.groups)
        m.forward = _fwd.__get__(m, m.__class__)
        cnt+=1
    return cnt

def _attach_aq_like_trio(model, targets, bits=8, per_tensor=True,
                         a_pt_spread=8.0, a_min_ch=16,
                         calib_imgs=None, device='cuda', max_calib=1600):
    """
    ptq_eval_trio.py와 같은 'pre-hook 관찰→스프레드 스킵→pre-hook 양자화' 절차.
    스프레드 계산은 trio와 동일하게 (amax - min(amin,0)) / (epsilon) 이 아니라,
    **관측값 자체(amax, amin)를 직접 비교**하는 보수적 버전으로 맞춰 과도 스킵을 방지.
    """
    class AQ(nn.Module):
        def __init__(self):
            super().__init__()
            self.qmin, self.qmax = 0, 255
            self.register_buffer('amin', torch.tensor(0.0))
            self.register_buffer('amax', torch.tensor(0.0))
            self.ready = False
        @torch.no_grad()
        def observe(self, x):
            if not self.ready:
                self.amin.copy_(x.min()); self.amax.copy_(x.max()); self.ready=True
            else:
                self.amin.copy_(torch.minimum(self.amin, x.min()))
                self.amax.copy_(torch.maximum(self.amax, x.max()))
        def quant(self, x):
            mn = min(float(self.amin), 0.0); mx = max(float(self.amax), 1e-8)
            s = (mx - mn) / (self.qmax - self.qmin)
            zp = int(round(self.qmin - mn/(s+1e-12)))
            s = max(s,1e-8); zp = max(min(zp,self.qmax), self.qmin)
            q = torch.clamp(torch.round(x/s + zp), self.qmin, self.qmax)
            return (q - zp)*s

    qmods, hooks = {}, {}
    for n,m in targets:
        if isinstance(m, nn.Conv2d) and m.out_channels >= a_min_ch:
            qmods[n] = AQ().to(device)

    def _pre(name):
        def h(module, inp):
            qmods[name].observe(inp[0].detach())
        return h

    # 1) 관찰
    for n,m in targets:
        if n in qmods:
            hooks[n] = m.register_forward_pre_hook(_pre(n))

    model.eval(); torch.set_grad_enabled(False)
    seen = 0
    for x in calib_imgs:
        x = x.to(device, non_blocking=True)
        _ = model(x)
        seen += x.shape[0]
        if seen >= max_calib: break
    for h in hooks.values(): h.remove()

    # 2) 스프레드 기반 스킵 (trio 로직과 호환되게 보수적으로)
    keep, skip = [], []
    for n,aq in qmods.items():
        mn, mx = float(aq.amin), float(aq.amax)
        # trio 로그 스케일과 비슷한 범위를 위해 'effective spread'를 mx - min(mn,0) 로 정의
        spread = (mx - min(mn, 0.0))
        if per_tensor and (spread > a_pt_spread):  # trio의 --sim-a-pt-spread와 동일 의미
            skip.append((n, spread))
        else:
            keep.append((n, spread))

    # 3) 실제 pre-hook 부착
    attached=0
    for n,m in targets:
        if n not in dict(keep): continue
        aq = qmods[n]
        def _qpre(name):
            def h(module, inp): return (aq.quant(inp[0]),)
            return h
        m.register_forward_pre_hook(_qpre(n))
        attached += 1

    if skip:
        print("[EVAL] per-tensor skipped modules:")
        for n,sp in skip:
            print(f"  - {n} (spread={sp:.2f})")
    print(f"[EVAL] activation quantizers attached: {attached}")
    return keep, skip

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, required=True)
    ap.add_argument('--arch', type=str, default='b2')
    ap.add_argument('--ade20k-root', type=str, required=True)
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--limit', type=int, default=20000)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--norm', type=str, default='imagenet', choices=['imagenet','none'])
    ap.add_argument('--decode', type=str, default='np', choices=['np','bytes'])
    ap.add_argument('--ignore-label', type=int, default=255)
    ap.add_argument('--reduce-zero-label', type=int, default=1)
    ap.add_argument('--calib-list', type=str, default=None)   # 선택
    ap.add_argument('--limit-calib', type=int, default=1600)  # 선택
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    print(f"[LOAD] model: {args.model}")
    ckpt = torch.load(args.model, map_location='cpu')
    meta = ckpt.get('meta', {})

    arch = _normalize_arch(args.arch)
    if 'arch' in meta: arch = _normalize_arch(meta['arch'])
    num_classes = 150 if 'ade20k' in arch else 19
    print(f"[ARCH] {arch} (num_classes={num_classes})")

    # FP32 아키텍처 로드 후 state_dict 주입
    model = create_efficientvit_seg_model(arch, num_classes=num_classes)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.to(args.device).eval()

    # --- (선택) 저장 메타 기반으로 정량화 재부착: meta가 있으면 사용, 없으면 생략 ---
    stages = tuple(meta.get('stages', ()))  # 비어있으면 재부착 생략
    if len(stages) > 0:
        include = meta.get('include', "")
        exclude = meta.get('exclude', "")
        w_bits  = int(meta.get('w_bits', 8))
        a_bits  = int(meta.get('a_bits', 8))
        w_pt    = bool(int(meta.get('w_per_tensor', 0)))
        a_pt    = bool(int(meta.get('a_per_tensor', 1)))
        a_spd   = float(meta.get('a_pt_spread', 8.0))
        a_minch = int(meta.get('a_min_ch', 16))
        q_head  = bool(int(meta.get('quant_head', 0)))
        q_stem  = bool(int(meta.get('quant_stem01', 0)))

        print(f"[RESTORE] stages={stages}, head={q_head}, stem01={q_stem}")
        print(f"[RESTORE] include='{include}', exclude='{exclude}'")
        print(f"[RESTORE] W(bits={w_bits}, per_tensor={w_pt})  A(bits={a_bits}, per_tensor={a_pt}, spread={a_spd}, min_ch={a_minch})")

        targets = _select_target_convs(model, stages, include, exclude, q_head, q_stem)
        from torch.utils.data import DataLoader

        # Calib 이미지 로더 (이미지 만)
        class _CalibOnly(torch.utils.data.Dataset):
            def __init__(self, root, names, img_size, norm, decode):
                self.paths = [os.path.join(root,'images/validation', n) for n in names]
                self.img_size, self.norm, self.decode = img_size, norm, decode
            def __len__(self): return len(self.paths)
            def __getitem__(self, i):
                img = Image.open(self.paths[i]).convert('RGB')
                if self.img_size:
                    img = img.resize((self.img_size,self.img_size), resample=Image.BILINEAR)
                x = np.asarray(img).transpose(2,0,1).astype(np.float32)/255.0
                if self.norm=='imagenet':
                    mean = np.array([0.485,0.456,0.406],dtype=np.float32)[:,None,None]
                    std  = np.array([0.229,0.224,0.225],dtype=np.float32)[:,None,None]
                    x = (x-mean)/std
                return torch.from_numpy(x)

        if args.calib_list and os.path.isfile(args.calib_list):
            with open(args.calib_list,'r') as f:
                names = [os.path.basename(x.strip()) for x in f if x.strip()]
        else:
            names = sorted([f for f in os.listdir(os.path.join(args.ade20k_root,'images','validation')) if f.endswith('.jpg')])

        calib_ds = _CalibOnly(args.ade20k_root, names, args.img_size, args.norm, args.decode)
        calib_loader = torch.utils.data.DataLoader(calib_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

        # WQ 부착
        nw = _attach_wq(model, targets, bits=w_bits, per_tensor=w_pt)
        print(f"[EVAL] weight quantizers attached: {nw}")

        # AQ 부착 (trio 스타일)
        kept, skipped = _attach_aq_like_trio(model, targets, bits=a_bits, per_tensor=a_pt,
                                             a_pt_spread=a_spd, a_min_ch=a_minch,
                                             calib_imgs=calib_loader, device=args.device, max_calib=args.limit_calib)
        print(f"[READY] INT8 hooks attached. Kept={len(kept)}, Skipped={len(skipped)}")
    else:
        print("[READY] meta 없음 → 저장된 state_dict만 로드 (재부착 생략).")

    # --- 평가 (ptq_eval_trio.py와 동일 루틴) ---
    miou, pixacc = evaluate(model, args.ade20k_root, args.img_size, args.batch_size, args.device,
                            args.norm, args.decode, ignore_label=args.ignore_label,
                            reduce_zero=bool(args.reduce_zero_label), limit=args.limit, verbose=args.verbose)
    print(f"[TRIO-PTQ] ADE20K mIoU={miou:.2f}%  pixAcc={pixacc:.2f}%  (limit={args.limit})")
