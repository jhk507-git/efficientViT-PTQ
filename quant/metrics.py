import torch

def _fast_hist(pred: torch.Tensor, label: torch.Tensor, n_class: int) -> torch.Tensor:
    # pred, label: (H, W), dtype long
    mask = (label >= 0) & (label < n_class)
    hist = torch.bincount(
        (label[mask] * n_class + pred[mask]).to(torch.int64),
        minlength=n_class * n_class,
    )
    return hist.reshape(n_class, n_class)

@torch.no_grad()
def miou_pixacc_from_confmat(confmat: torch.Tensor):
    # confmat: [C, C] with rows = GT, cols = Pred
    diag = torch.diag(confmat).float()
    union = confmat.sum(1) + confmat.sum(0) - diag
    valid = union > 0
    iou = torch.zeros_like(diag)
    iou[valid] = diag[valid] / union[valid].clamp_min(1)
    miou = iou[valid].mean().item() if valid.any() else 0.0
    pixacc = diag.sum().item() / confmat.sum().item()
    return miou, pixacc
