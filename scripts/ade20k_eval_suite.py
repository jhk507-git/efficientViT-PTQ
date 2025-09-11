import os, argparse, torch, cv2, numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ----- Loader (그대로 사용) -----
from models.efficientvit_loader import load_efficientvit_seg

# ----- PTQ 유틸 (있으면 사용, 없으면 생략 처리) -----
try:
    from quant.utils import attach_observers
    from quant.calib import run_calibration
except Exception as e:
    attach_observers = None
    run_calibration = None

try:
    from quant.bn_fold import fold_all_bn
except Exception:
    fold_all_bn = None

# ----- ADE20K 검증 데이터셋(자급) -----
class ADE20KVal(Dataset):
    def __init__(self, ade_root: str, img_size=512, split='validation', limit=0):
        img_dir = os.path.join(ade_root, 'images', split)
        ann_dir = os.path.join(ade_root, 'annotations', split)
        # jpg / png 모두 대응
        imgs = []
        for ext in ("jpg","png","jpeg"):
            p = os.path.join(img_dir, f"*.{ext}")
            imgs.extend(sorted(glob_glob(p)))
        self.pairs = []
        for ip in imgs:
            base = os.path.splitext(os.path.basename(ip))[0]
            lp = os.path.join(ann_dir, base + '.png')
            if os.path.exists(lp):
                self.pairs.append((ip, lp))
        if limit and len(self.pairs) > limit:
            self.pairs = self.pairs[:limit]
        self.img_size = img_size

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        ip, lp = self.pairs[idx]
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        if img is None: raise RuntimeError(f"cv2.imread failed: {ip}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype('float32')/255.0
        img = (img - 0.5)/0.5
        img = torch.from_numpy(img.transpose(2,0,1))  # (3,H,W)

        lab = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
        if lab is None: raise RuntimeError(f"cv2.imread failed: {lp}")
        lab = cv2.resize(lab, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        lab = torch.from_numpy(lab.astype(np.int64))   # (H,W)
        return img, lab

def glob_glob(pattern):
    import glob
    return glob.glob(pattern)

# ----- metrics (자급) -----
@torch.no_grad()
def _fast_hist(pred: torch.Tensor, label: torch.Tensor, n_class: int) -> torch.Tensor:
    mask = (label >= 0) & (label < n_class)
    hist = torch.bincount(
        (label[mask]*n_class + pred[mask]).to(torch.int64),
        minlength=n_class*n_class,
    )
    return hist.reshape(n_class, n_class)

@torch.no_grad()
def miou_pixacc_from_confmat(confmat: torch.Tensor):
    diag = torch.diag(confmat).float()
    union = confmat.sum(1) + confmat.sum(0) - diag
    valid = union > 0
    iou = torch.zeros_like(diag)
    iou[valid] = diag[valid] / union[valid].clamp_min(1)
    miou = iou[valid].mean().item() if valid.any() else 0.0
    pixacc = diag.sum().item() / confmat.sum().item()
    return miou, pixacc

# ----- 평가 공통 -----
@torch.no_grad()
def evaluate_ade20k(model, ade_root, img_size=512, batch_size=2, num_workers=4, limit=0, num_classes=150, ignore_index=255):
    ds = ADE20KVal(ade_root, img_size=img_size, limit=limit)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    device = next(model.parameters()).device
    conf = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)
    model.eval()
    for imgs, labs in dl:
        imgs = imgs.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)
        labs = labs.clone()
        labs[labs==0] = 255
        m = (labs != 255)
        labs[m] = labs[m] - 1
        logits = model(imgs)   # (B,C,h,w)
# --- debug: robust logits extraction ---
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        if isinstance(logits, dict):
            logits = logits.get('out', next(iter(logits.values())))
        print('DBG logits:', tuple(logits.shape), 'nan:', torch.isnan(logits).any().item(), 'min:', float(logits.min()), 'max:', float(logits.max())); import sys; sys.stdout.flush()
        if logits.shape[-2:] != labs.shape[-2:]:
            logits = F.interpolate(logits, size=labs.shape[-2:], mode='bilinear', align_corners=False)
        preds = logits.argmax(1)
# --- debug: prediction distribution ---
        try:
            print('DBG preds uniq:', torch.unique(preds).cpu().tolist()[:30]); import sys; sys.stdout.flush()
        except Exception as _e:
            pass
        mask = labs != ignore_index
        for p, l, m in zip(preds, labs, mask):
            conf += _fast_hist(p[m], l[m], num_classes)
    miou, pixacc = miou_pixacc_from_confmat(conf)
    return miou, pixacc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['fp32','ptq'], required=True)
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--ade20k-root', required=True)
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=200, help='val 이미지 제한 (0=전체)')
    ap.add_argument('--gpu', type=str, default='')
    # PTQ 전용
    ap.add_argument('--calib-list', type=str, default='')
    ap.add_argument('--limit-calib', type=int, default=200)
    ap.add_argument('--save-ptq', type=str, default='', help='저장 경로 지정 시 PTQ 가중치 저장')
    ap.add_argument('--quant-allow', type=str, default='', help='comma-separated prefixes (옵션)')
    args = ap.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_efficientvit_seg(args.model, args.ckpt, device=device)

    if args.mode == 'fp32':
        miou, pixacc = evaluate_ade20k(model, args.ade20k_root, img_size=args.img_size,
                                       batch_size=args.batch_size, num_workers=args.num_workers,
                                       limit=args.limit)
        print(f"[FP32] ADE20K mIoU={miou*100:.2f}%  pixAcc={pixacc*100:.2f}%  (limit={args.limit or 'all'})")
        return

    # ----- PTQ 경로 -----
    if fold_all_bn is not None and False:
        try:
            fold_all_bn(model)
        except Exception as e:
            print("[WARN] BN fold failed:", e)

    if attach_observers is None or run_calibration is None:
        raise RuntimeError("quant.utils.attach_observers / quant.calib.run_calibration 를 찾을 수 없습니다.")

    allow = [s.strip() for s in args.quant_allow.split(',') if s.strip()]
    act_modules = attach_observers(model, allow_prefixes=allow if allow else None)
    print('DBG act_modules:', len(act_modules)); import sys; sys.stdout.flush()

    # calibration
    # 간단 로더: calib-list의 이미지들을 그대로 사용
    from torch.utils.data import Dataset
    class FileListDS(Dataset):
        def __init__(self, list_file, img_size=512):
            with open(list_file) as f:
                self.imgs = [ln.strip() for ln in f if ln.strip()]
            self.img_size = img_size
        def __len__(self): return len(self.imgs)
        def __getitem__(self, idx):
            import cv2, numpy as np
            p = self.imgs[idx]
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None: raise RuntimeError(f"cv2.imread failed: {p}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            img = img.astype('float32')/255.0
            img = (img - 0.5)/0.5
            return torch.from_numpy(img.transpose(2,0,1))

    dl = DataLoader(FileListDS(args.calib_list, img_size=args.img_size),
                    batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    run_calibration(model, dl, act_modules, limit=args.limit_calib)

    # optional save
    if args.save_ptq:
        try:
            torch.save(model.state_dict(), args.save_ptq)
            print("Saved PTQ weights:", args.save_ptq)
        except Exception as e:
            print("[WARN] save_ptq failed:", e)

    # evaluate
    miou, pixacc = evaluate_ade20k(model, args.ade20k_root, img_size=args.img_size,
                                   batch_size=args.batch_size, num_workers=args.num_workers,
                                   limit=args.limit)
    print(f"[PTQ ] ADE20K mIoU={miou*100:.2f}%  pixAcc={pixacc*100:.2f}%  (limit={args.limit or 'all'})")

if __name__ == "__main__":
    main()
