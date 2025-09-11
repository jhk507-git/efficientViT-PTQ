# === file: scripts/ptq_int8_infer.py ===
import argparse, torch, torch.nn.functional as F
from PIL import Image
import numpy as np
from pathlib import Path
from quant_modules import QConv2d  # ensure class is importable when loading .pt

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
IMNET_STD  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)


def load_quant_model(path: str, device='cuda'):
    m = torch.load(path, map_location=device)
    m.eval().to(device)
    return m

def preprocess(img_path: str, img_size=512):
    img = Image.open(img_path).convert('RGB').resize((img_size, img_size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2,0,1)
    t = (t - IMNET_MEAN.view(3,1,1)) / IMNET_STD.view(3,1,1)
    return img, t.unsqueeze(0)


def colorize(mask: np.ndarray, num_classes=150):
    # deterministic distinct colors
    rng = np.random.default_rng(1234)
    palette = (rng.uniform(0, 255, size=(num_classes, 3))).astype(np.uint8)
    h, w = mask.shape
    color = palette[mask % num_classes]
    return color.reshape(h, w, 3)


def overlay_image(img_pil: Image.Image, color_mask: np.ndarray, alpha=0.5):
    img = np.array(img_pil).astype(np.float32)
    cm = color_mask.astype(np.float32)
    out = (alpha*img + (1-alpha)*cm).clip(0,255).astype(np.uint8)
    return Image.fromarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--image', required=True)
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--out-mask', default='seg_mask.png')
    ap.add_argument('--out-overlay', default='seg_overlay.png')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    device = args.device if (args.device=='cpu' or torch.cuda.is_available()) else 'cpu'
    model = load_quant_model(args.model, device=device)

    orig, inp = preprocess(args.image, img_size=args.img_size)
    inp = inp.to(device)

    with torch.inference_mode():
        logits = model(inp)  # (1,C,H,W)
        logits = F.interpolate(logits, size=(args.img_size, args.img_size), mode='bilinear', align_corners=False)
        pred = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.int32)

    color = colorize(pred, num_classes=150)
    Image.fromarray(color).save(args.out_mask)
    overlay = overlay_image(orig, color)
    overlay.save(args.out_overlay)
    print(f"[INFER] wrote {args.out_mask} and {args.out_overlay}")

if __name__ == '__main__':
    main()
