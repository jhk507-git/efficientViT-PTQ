import torch
from models.efficientvit_loader import load_efficientvit_seg

if __name__ == '__main__':
    m = load_efficientvit_seg('b2', 'weights/efficientvit_seg_b2_ade20k.pt',
                              device='cuda' if torch.cuda.is_available() else 'cpu')
    for name, mod in m.named_modules():
        if name == '':
            continue
        print(type(mod).__name__, name)
