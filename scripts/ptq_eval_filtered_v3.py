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

def build_residual_block_prefixes(model, include=('backbone',), stages: set[int] | None = None):
    """
    ResidualBlock 모듈 자체(예: backbone.stages.2.op_list.3)에만 양자화 훅을 붙임.
    → 블록 내부 conv/BN/act는 건드리지 않고, 블록 '출력'(skip add 이후)에만 1회 양자화.
    """
    prefixes = set()
    for name, mod in model.named_modules():
        if not name:
            continue
        if not any(name.startswith(p) for p in include):
            continue
        # ResidualBlock 들은 보통 '...stages.X.op_list.Y' 형식
        if not re.search(r"\bstages\.\d+\.op_list\.\d+$", name):
            continue
        if stages is not None and not _stage_ok(name, stages):
            continue
        prefixes.add(name)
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
            # 평가 파이프라인과 최대한 일치: (x-0.5)/0.5 → 필요시 바꿀 수 있게 여기만 수정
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
    ap.add_argument('--stages', type=str, default='2,3,4', help='comma-separated stage ids (e.g., 2,3,4)')
    ap.add_argument('--include', type=str, default='backbone', help='prefixes (e.g., backbone,decoder)')
    ap.add_argument('--save-ptq', type=str, default='')
    args = ap.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_efficientvit_seg(args.model, args.ckpt, device=device)

    include = tuple(s.strip() for s in args.include.split(',') if s.strip())
    stages = set(int(s) for s in args.stages.split(',') if s.strip()) if args.stages else None

    allow_prefixes = build_residual_block_prefixes(model, include=include, stages=stages)
    print("DBG allow_prefixes(residual):", len(allow_prefixes))
    if allow_prefixes:
        print("DBG sample:", allow_prefixes[:6])

    # 블록 출력에만 observer 부착 (붙이는 순간 곧바로 '블록 출력'을 양자화)
    act_modules = attach_observers(model, allow_prefixes=allow_prefixes)
    print("DBG act_modules(attached):", len(act_modules))

    # 캘리브
    dl = make_calib_loader(args.calib_list, img_size=args.img_size,
                           batch_size=args.batch_size, num_workers=args.num_workers)
    run_calibration(model, dl, act_modules, limit=args.limit_calib)

    # 저장(옵션)
    if args.save_ptq:
        try:
            torch.save(model.state_dict(), args.save_ptq)
            print("Saved PTQ weights:", args.save_ptq)
        except Exception as e:
            print("[WARN] save_ptq failed:", e)

    # 평가
    miou, pixacc = evaluate_ade20k(model, args.ade20k_root, img_size=args.img_size,
                                   batch_size=args.batch_size, num_workers=args.num_workers,
                                   limit=args.limit)
    print(f"[PTQ(block-out)] ADE20K mIoU={miou*100:.2f}%  pixAcc={pixacc*100:.2f}%  (limit={args.limit or 'all'})")

if __name__ == "__main__":
    main()
