# === file: scripts/ptq_int8_inspect.py ===
import argparse, torch
from pathlib import Path
from quant_modules import QConv2d


def summarize(model: torch.nn.Module):
    lines = []
    total_q = 0
    for name, m in model.named_modules():
        if isinstance(m, QConv2d):
            total_q += 1
            ws = m.w_scale.detach().cpu().float().flatten()
            as_ = m.a_scale.detach().cpu().item() if m.a_scale is not None else None
            ish = m.input_shift.detach().cpu().abs().mean().item() if m.input_shift is not None else 0.0
            lines.append({
                'name': name,
                'in': m.in_channels,
                'out': m.out_channels,
                'k': m.kernel_size,
                'stride': m.stride,
                'groups': m.groups,
                'w_bits': m.w_bits,
                'a_bits': m.a_bits,
                'w_per_tensor': m.w_per_tensor,
                'a_per_tensor': m.a_per_tensor,
                'w_scale_min': float(ws.min()),
                'w_scale_med': float(ws.median()),
                'w_scale_max': float(ws.max()),
                'a_scale': float(as_) if as_ is not None else None,
                'input_shift_mean_abs': float(ish),
            })
    return lines, total_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    args = ap.parse_args()

    m = torch.load(args.model, map_location='cpu')
    lines, total = summarize(m)
    print(f"[INSPECT] QConv count: {total}")
    for it in lines:
        print("- {name} | C{in}->{out} k={k} s={stride} g={groups} | W{w_bits}/A{a_bits} | w[min/med/max]={w_scale_min:.3e}/{w_scale_med:.3e}/{w_scale_max:.3e} | a={a_scale} | shift={input_shift_mean_abs:.3e}".format(**it))

if __name__ == '__main__':
    main()
