import os, argparse, torch
from models.efficientvit_loader import load_efficientvit_seg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--gpu', default='')
    ap.add_argument('--include', default='backbone', help='comma-separated prefixes (e.g., backbone,decoder)')
    args = ap.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = load_efficientvit_seg(args.model, args.ckpt, device=device)

    include = [s.strip() for s in args.include.split(',') if s.strip()]
    names = []
    for name, mod in m.named_modules():
        # prefix 필터
        if not any(name.startswith(p) for p in include):
            continue
        # stem/헤드는 일단 제외(안정성)
        if 'input_stem' in name or '.stem' in name or 'seg_head' in name or '.head' in name:
            continue
        # leaf Conv2d만 대상
        if not isinstance(mod, torch.nn.Conv2d):
            continue
        # depthwise/group conv 제외
        if getattr(mod, 'groups', 1) != 1:
            continue
        # depthwise 경로 문자열도 방지
        if 'depth_conv' in name or '.dw' in name:
            continue
        # inverted/pointwise 위주
        if ('.inverted_conv' in name) or ('.point_conv' in name):
            names.append(name)
    print(",".join(sorted(set(names))))

if __name__ == "__main__":
    main()
