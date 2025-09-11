import os, argparse, torch
from models.efficientvit_loader import load_efficientvit_seg
from scripts.ade20k_eval_suite import evaluate_ade20k  # 이미 만들었던 평가 함수 재사용

try:
    from quant.utils import attach_observers
    from quant.calib import run_calibration
except Exception as e:
    raise RuntimeError("quant.utils.attach_observers / quant.calib.run_calibration 불러오기 실패: %s" % e)

def build_name_map(model):
    return {id(m): n for n, m in model.named_modules()}

def keep_name(n: str) -> bool:
    if not n.startswith("backbone"):            # 백본만
        return False
    if ("input_stem" in n) or (".head" in n) or ("seg_head" in n):  # stem/head 제외
        return False
    if ("depth_conv" in n) or (".dw" in n) or ("depthwise" in n):   # DWConv 제외
        return False
    # inverted / point / pw / expand 등 pointwise/expand 경로만 사용
    inc_keys = ("inverted", "point", "pw", "expand")
    return any(k in n for k in inc_keys)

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
    ap.add_argument('--save-ptq', type=str, default='')
    args = ap.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_efficientvit_seg(args.model, args.ckpt, device=device)

    # 1) 일단 전체 붙인 뒤
    act_modules = attach_observers(model, allow_prefixes=None)

    # 2) 이름으로 필터링
    name_of = build_name_map(model)
    filt = [m for m in act_modules if keep_name(name_of.get(id(m), ""))]

    print("DBG total_attached:", len(act_modules))
    print("DBG filtered_used:", len(filt))
    if len(filt) == 0:
        print("WARN: 필터 결과가 0개입니다. 이름 패턴을 조정해야 합니다.")
    
    # 3) 캘리브레이션용 dataloader (ade20k_eval_suite와 동일 전처리)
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

    dl = DataLoader(FileListDS(args.calib_list, img_size=args.img_size),
                    batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    # 4) 캘리브레이션 (필터된 모듈만)
    run_calibration(model, dl, filt, limit=args.limit_calib)

    # 5) (선택) 저장
    if args.save-ptq if hasattr(args, 'save-ptq') else False:  # 방어
        pass
    if args.save_ptq:
        try:
            torch.save(model.state_dict(), args.save_ptq)
            print("Saved PTQ weights:", args.save_ptq)
        except Exception as e:
            print("[WARN] save_ptq failed:", e)

    # 6) 평가 (라벨 reduce-zero는 ade20k_eval_suite.py에 이미 반영됨)
    miou, pixacc = evaluate_ade20k(model, args.ade20k_root, img_size=args.img_size,
                                   batch_size=args.batch_size, num_workers=args.num_workers,
                                   limit=args.limit)
    print(f"[PTQ(filtered)] ADE20K mIoU={miou*100:.2f}%  pixAcc={pixacc*100:.2f}%  (limit={args.limit or 'all'})")

if __name__ == "__main__":
    main()
