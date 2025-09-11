import os, argparse
from models.efficientvit_loader import load_efficientvit_seg

def main():
    import re
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--gpu', default='')
    ap.add_argument('--include', default='backbone', help='comma-separated prefixes, e.g. backbone or backbone,decoder')
    args = ap.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    m = load_efficientvit_seg(args.model, args.ckpt, device='cuda' if os.environ.get('CUDA_VISIBLE_DEVICES','')!='' else 'cpu')
    include = [s.strip() for s in args.include.split(',') if s.strip()]

    names = []
    for name, _ in m.named_modules():
        if not name: 
            continue
        if not any(name.startswith(p) for p in include):
            continue
        # 제외: stem, head, depthwise
        if 'input_stem' in name or 'seg_head' in name or '.head' in name or 'depth_conv' in name:
            continue
        # 대상: inverted_conv / point_conv 경로의 블록 prefix
        if '.inverted_conv' in name or '.point_conv' in name:
            # leaf(.conv/.norm/...)까지 가지 말고 블록 prefix까지만 남김
            # e.g., backbone.stages.0.op_list.0.main.inverted_conv.conv -> ...inverted_conv
            n = re.sub(r'\.(conv|norm|act|bn|relu|activation)(\.|$).*', '', name)
            if n.endswith('.conv') or n.endswith('.norm') or n.endswith('.act'):
                n = n.rsplit('.', 1)[0]
            names.append(n)

    # 고유/정렬 + 너무 긴 경로 중복 제거
    uniq = sorted(set(names))
    print(",".join(uniq))

if __name__ == "__main__":
    main()
