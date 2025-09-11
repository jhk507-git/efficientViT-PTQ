import torch
from .quant_modules import FakeQuantAct

@torch.no_grad()
def run_calibration(model, dataloader, act_modules, limit=0):
    model.eval()
    for act in act_modules:
        act.calibrated = False

    seen = 0
    for batch in dataloader:
        x = torch.as_tensor(batch).cuda(non_blocking=True)
        _ = model(x)
        seen += x.size(0)
        if limit and seen >= limit:
            break

    for act in act_modules:
        if not act.calibrated:
            act._calc_qparams()
