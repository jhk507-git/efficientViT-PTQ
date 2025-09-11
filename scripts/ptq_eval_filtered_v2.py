import os, argparse, torch, re
from models.efficientvit_loader import load_efficientvit_seg
from scripts.ade20k_eval_suite import evaluate_ade20k
try:
    from quant.utils import attach_observers
    from quant.calib import run_calibration
except Exception as e:
    raise RuntimeError(f"quant utils import failed: {e}")

def _stage_ok(name: str, stages: set[int]) -> bool:
    m = re.search(r"\bstages\.(\d+)\b", name)
    return (m is not None) and (int(m.group(1)) in stages)

def build_allow_prefixes(
    model,
    include=('backbone',),
    stages: set[int] | None = None,
    allow_keys=('point_conv',),        # 기본: pointwise만
    deny_keys=('depth_conv','input_stem','seg_head','.head'),
):
    prefixes = set()
    for name, _ in model.named_modules():
        if not name:
            continue
        if not any(name.startswith(p) for p in include):
            continue
        if any(k in name for k in deny_keys):
            continue
        if stages is not None and not _stage_ok(name, stages):
            continue
        if any(k in name for k in allow_keys):
            # 블록 prefix로 정규화: .conv/.norm/.act 등 꼬리 제거
            n = re.sub(r'\.(conv|bn|norm|act|relu|activation)(\.|$).*', '', name)
            prefixes.add(n)
    return sorted(prefixes)

def make_calib_loader(list_file, img_size=512, batch_size=2, num_workers=4):
    from torch.utils.data import Dataset, DataLoader
    import cv2, numpy as np
    class FileListDS(Dataset):
        def __init__(self, list_file, img_size=512):
            with open(list_file) as f:
                self.imgs = [ln.strip() for ln in f if ln.strip()]
            self.img_size = img_size
        def __len__(self): return len(self.imgs)
        def __getitem__(self, idx):
            p = self.imgs[idx]
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None: raise RuntimeError(f"cv2.imread failed: {p}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            img = img.astype('float32')/255.0
            img = (img - 0.5)/0.5
            return torch.from_numpy(img.transpose(2,0,1))
    from torch.utils.data import DataLoader
    return DataLoader(FileListDS(list_file, img_size=img_size),
                      batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--ade20k-root', required=True)
    ap.add_argument('--calib-list', required=True)
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--limit-calib', type=int, default=200)
    ap.add_argument('--limit', type=int, default=50)
    ap.add_argument('--gpu', type=str, default='')
    ap.add_argument('--include', type=str, default='backbone', help='comma prefixes: backbone,decoder')
    ap.add_argument('--stages', type=str, default='2,3,4', help='comma stage ids to include (e.g., 2,3,4)')
    ap.add_argument('--allow-keys', type=str, default='point_conv', help='comma keywords to allow (e.g., point_conv,inverted_conv)')
    ap.add_argument('--deny-keys', type=str, default='depth_conv,input_stem,seg_head,.head', help='comma keywords to deny')
    ap.add_argument('--save-ptq', type=str, default='')
    args = ap.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_efficientvit_seg(args.model, args.ckpt, device=device)

    include = tuple(s.strip() for s in args.include.split(',') if s.strip())
    stages = set(int(s) for s in args.stages.split(',') if s.strip()) if args.stages else None
    allow_keys = tuple(s.strip() for s in args.allow_keys.split(',') if s.strip())
    deny_keys = tuple(s.strip() for s in args.deny_keys.split(',') if s.strip())

    allow_prefixes = build_allow_prefixes(model, include=include, stages=stages,
                                          allow_keys=allow_keys, deny_keys=deny_keys)

    print("DBG allow_prefixes:", len(allow_prefixes))
    if allow_prefixes:
        print("DBG allow_prefixes sample:", allow_prefixes[:6])

    # attach: 필터된 prefix만
    act_modules = attach_observers(model, allow_prefixes=allow_prefixes)
    print("DBG act_modules(attached):", len(act_modules))

    # calibration
    dl = make_calib_loader(args.calib_list, img_size=args.img_size,
                           batch_size=args.batch_size, num_workers=args.num_workers)
    run_calibration(model, dl, act_modules, limit=args.limit_calib)

    if args.save_ptq:
        try:
            torch.save(model.state_dict(), args.save_ptq)
            print("Saved PTQ weights:", args.save_ptq)
        except Exception as e:
            print("[WARN] save_ptq failed:", e)

    miou, pixacc = evaluate_ade20k(model, args.ade20k_root, img_size=args.img_size,
                                   batch_size=args.batch_size, num_workers=args.num_workers,
                                   limit=args.limit)
    print(f"[PTQ(filtered-v2)] ADE20K mIoU={miou*100:.2f}%  pixAcc={pixacc*100:.2f}%  (limit={args.limit or 'all'})")

if __name__ == "__main__":
    main()
