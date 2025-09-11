import os, argparse, torch
from models.efficientvit_loader import load_efficientvit_seg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--gpu', default='')
    ap.add_argument('--include', default='backbone', help='comma-separated prefixes to include (e.g., backbone,decoder)')
    ap.add_argument('--modes', default='inv,pw', help='inv=inverted_conv, pw=point_conv')
    args = ap.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = load_efficientvit_seg(args.model, args.ckpt, device=device)

    include_prefixes = [s.strip() for s in args.include.split(',') if s.strip()]
    modes = set(s.strip() for s in args.modes.split(',') if s.strip())

    names = []
    for name, mod in m.named_modules():
        if not any(name.startswith(p) for p in include_prefixes):
            continue
        if 'input_stem' in name:  # stem 제외(안정성)
            continue
        if '.main.depth_conv' in name:  # DWConv 제외(민감)
            continue
        # inverted / pointwise만 허용
        if 'inv' in modes and '.main.inverted_conv' in name:
            names.append(name)
        if 'pw' in modes and '.main.point_conv' in name:
            names.append(name)

    names = sorted(set(names))
    print(",".join(names))

if __name__ == "__main__":
    main()
