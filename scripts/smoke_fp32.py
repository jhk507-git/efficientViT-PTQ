import torch, sys
from models.efficientvit_loader import load_efficientvit_seg

ckpt = sys.argv[1] if len(sys.argv)>1 else "weights/efficientvit_seg_b2_ade20k.pt"
m = load_efficientvit_seg("b2", ckpt, device="cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(2,3,512,512, device=next(m.parameters()).device)
with torch.no_grad():
    y = m(x)
print("output shape:", tuple(y.shape))
print("has_nan:", torch.isnan(y).any().item(), "has_inf:", torch.isinf(y).any().item())
