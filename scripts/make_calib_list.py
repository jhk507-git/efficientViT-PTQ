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
