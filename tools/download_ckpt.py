import argparse
from pathlib import Path
import urllib.request

URLS = {
    "b2": "https://huggingface.co/han-cai/efficientvit-seg/resolve/main/efficientvit_seg_b2_ade20k.pt",
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["b2"], required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    url = URLS[args.model]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {out}")
    urllib.request.urlretrieve(url, out)
    print("Done.")
