import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from .dataset_ade20k import ADE20KVal
from .metrics import _fast_hist, miou_pixacc_from_confmat

@torch.no_grad()
def evaluate_ade20k(model, ade_root, img_size=512, batch_size=2, num_workers=4, limit=0, num_classes=150, ignore_index=255):
    ds = ADE20KVal(ade_root, img_size=img_size, limit=limit)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True)
    device = next(model.parameters()).device
    conf = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    model.eval()
    for imgs, labs in dl:
        imgs = imgs.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)
        logits = model(imgs)                   # (B,C,H,W)
        if logits.shape[-2:] != labs.shape[-2:]:
            logits = F.interpolate(logits, size=labs.shape[-2:], mode='bilinear', align_corners=False)
        preds = logits.argmax(1)               # (B,H,W)

        # ignore 255 (미표기)
        mask = labs != ignore_index
        for p, l, m in zip(preds, labs, mask):
            conf += _fast_hist(p[m], l[m], num_classes)

    miou, pixacc = miou_pixacc_from_confmat(conf)
    return miou, pixacc, conf
