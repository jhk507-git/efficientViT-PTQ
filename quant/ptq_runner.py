import argparse, torch, os
from torch.utils.data import DataLoader
from models.efficientvit_loader import load_efficientvit_seg
from .dataset_ade20k import ADE20KCalib
from .bn_fold import fold_all_bn
from .utils import attach_observers
from .calib import run_calibration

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
    ap.add_argument('--debug', action='store_true', help='print debug info')
    ap.add_argument('--limit-calib', type=int, default=0, help='use only first N images for calibration')
    ap.add_argument('--quant-allow', type=str, default='', help='comma-separated name prefixes to quantize, e.g. "backbone,head"')
    ap.add_argument('--gpu', type=str, default='', help='set specific GPU id(s), e.g. "1" or "1,2"; empty=use current visible')
    ap.add_argument('--device', type=str, default='cuda', help='cuda or cuda:1 etc.')

    args = ap.parse_args()

    # Optional GPU mask before any CUDA check
    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    if args.debug:
        print("[DEBUG] torch version:", torch.__version__)
        print("[DEBUG] cuda available:", torch.cuda.is_available())
        print("[DEBUG] ckpt exists:", os.path.exists(args.ckpt))
        print("[DEBUG] calib list exists:", os.path.exists(args.calib_list))
        print("[DEBUG] using device:", args.device)

    device = args.device if torch.cuda.is_available() else 'cpu'
    model = load_efficientvit_seg(args.model, args.ckpt, device=device)

    # 1) BN fold
    try:
        fold_all_bn(model)
    except Exception as e:
        print("[WARN] BN fold failed:", e)

    # 2) Attach observers/fake-quant with allowlist
    allow = [s.strip() for s in args.quant_allow.split(',') if s.strip()]
    try:
        act_modules = attach_observers(model, allow_prefixes=allow if allow else None)
    except Exception as e:
        print("[ERROR] attach_observers failed:", e)
        act_modules = []

    # 3) Calibration loader
    try:
        ds = ADE20KCalib(args.calib_list, img_size=args.img_size)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    except Exception as e:
        print("[ERROR] building DataLoader failed:", e)
        dl = []

    # 4) Calibrate
    try:
        run_calibration(model, dl, act_modules, limit=args.limit_calib)
    except RuntimeError as e:
        if "quantile() input tensor is too large" in str(e):
            print("[WARN] quantile too large, falling back to simple min/max observer")
            # disable percentile mode in observers
            for a in act_modules:
                a.obs.percentile = None
            run_calibration(model, dl, act_modules, limit=args.limit_calib)
        else:
            print("[ERROR] run_calibration failed:", e)
    except Exception as e:
        print("[ERROR] run_calibration failed:", e)

    # 5) Debug info
    if args.debug:
        not_calibrated = sum([int(not getattr(a, 'calibrated', False)) for a in act_modules])
        print(f"[DEBUG] act_modules: {len(act_modules)}, not_calibrated: {not_calibrated}")

    # 6) (Optional) Evaluate here
    if args.eval_after_calib:
        print("[Note] Attach your ADE20K val evaluator to measure mIoU here.")

    # 7) Save fake-quant model
    try:
        out = f"ckpts/{args.model}_ptq_fakequant.pth"
        torch.save(model.state_dict(), out)
        print("Saved:", out)
    except Exception as e:
        print("[ERROR] saving model failed:", e)