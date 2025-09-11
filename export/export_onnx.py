import argparse, torch
from models.efficientvit_loader import load_efficientvit_seg

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='b2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='out.onnx')
    ap.add_argument('--img-size', type=int, default=512)
    args = ap.parse_args()

    model = load_efficientvit_seg(args.model, args.ckpt, device='cpu').eval()
    dummy = torch.randn(1,3,args.img_size,args.img_size)
    torch.onnx.export(model, dummy, args.out, opset_version=17,
                      input_names=['input'], output_names=['logits'])
    print('Exported', args.out)
