# === file: models/efficientvit_loader.py ===
import os, importlib, importlib.util, inspect
import torch
import torch.nn as nn
from pathlib import Path

"""
EfficientViT-Seg loader (robust)
- Tries multiple module paths and signatures for the seg factory.
- Supports EVIT_CREATE_FN=package.module:function to force a specific factory.
- Falls back to loading third_party/efficientvit/efficientvit/seg_model_zoo.py directly.
- Adapts to different arg names (name/model_name/arch, dataset/num_classes/...)
- Set EVIT_DEBUG=1 for verbose path & call info.
"""

CANDIDATE_MODULES = [
    "efficientvit.seg_model_zoo",
    "efficientvit.apps.seg_model_zoo",
    "efficientvit.models.seg_model_zoo",
]
CANDIDATE_FUNCS = [
    "create_seg_model",
    "build_seg_model",
]


def _debug(*args):
    if os.environ.get("EVIT_DEBUG", "0").lower() in ("1", "true", "yes"):
        print("[EVIT]", *args)


def _import_from_file(py_file: Path):
    spec = importlib.util.spec_from_file_location("evit_seg_zoo_local", str(py_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {py_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def _filtered_call(fn, **kwargs):
    """Call `fn` with only the kwargs it accepts, if possible.
    Tries positional variants as well; returns (success, obj or exc)."""
    import inspect
    sig = inspect.signature(fn)
    params = sig.parameters

    fk = {k: v for k, v in kwargs.items() if k in params}
    try:
        return True, fn(**fk)
    except TypeError as e:
        last = e

    arg_orders = [
        ["name", "dataset", "pretrained"],
        ["model_name", "dataset", "pretrained"],
        ["arch", "dataset", "pretrained"],
        ["name", "num_classes", "pretrained"],
        ["model_name", "num_classes", "pretrained"],
        ["name", "num_classes"],
        ["name",],
    ]
    for order in arg_orders:
        args = []
        ok = True
        for a in order:
            if a in kwargs and a in params:
                args.append(kwargs[a])
            else:
                ok = False; break
        if not ok:
            continue
        try:
            return True, fn(*args)
        except TypeError as e:
            last = e
    return False, last


def _resolve_factory_from_module(mod):
    for fname in CANDIDATE_FUNCS:
        if hasattr(mod, fname):
            return getattr(mod, fname)

    cand = []
    for k, v in mod.__dict__.items():
        if callable(v) and ("seg" in k.lower() or "create" in k.lower() or "build" in k.lower()):
            cand.append((k, v))
    cand.sort(key=lambda kv: ("create" not in kv[0].lower() and "build" not in kv[0].lower(), "seg" not in kv[0].lower()))
    if cand:
        _debug("Heuristic picked function:", cand[0][0])
        return cand[0][1]

    if hasattr(mod, "EfficientViTSeg"):
        cls = getattr(mod, "EfficientViTSeg")
        def _factory(name: str, dataset: str, pretrained: bool=False):
            ncls = 150 if dataset.lower().startswith("ade") else 19
            variants = [
                dict(name=name, num_classes=ncls),
                dict(name=name),
                dict(arch=name, num_classes=ncls),
                dict(model_name=name, num_classes=ncls),
            ]
            last = None
            for kw in variants:
                try:
                    _debug("Trying EfficientViTSeg(**", kw, ")")
                    return cls(**kw)
                except TypeError as e:
                    last = e
                    continue
            raise last if last is not None else TypeError("No matching EfficientViTSeg constructor signature")
        return _factory

    for key in ("SEG_MODEL_ZOO", "MODEL_ZOO", "ZOO"):
        if hasattr(mod, key):
            registry = getattr(mod, key)
            def _factory(name: str, dataset: str, pretrained: bool=False, _reg=registry):
                ncls = 150 if dataset.lower().startswith("ade") else 19
                if name not in _reg:
                    raise KeyError(f"Model '{name}' not in registry; available: {list(_reg.keys())[:10]}...")
                ctor = _reg[name]
                if callable(ctor):
                    ok, obj = _filtered_call(ctor, name=name, model_name=name, arch=name,
                                             dataset=dataset, num_classes=ncls, pretrained=pretrained)
                    if ok:
                        return obj
                try:
                    return ctor(name=name, num_classes=ncls)
                except Exception:
                    return ctor(name)
            return _factory

    raise ImportError("No known factory found in module")


def _import_seg_module():
    manual = os.environ.get("EVIT_CREATE_FN", "").strip()
    if manual:
        mod_name, fn_name = manual.split(":")
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name)
        _debug("Using EVIT_CREATE_FN:", f"{mod_name}:{fn_name}")
        return mod, fn

    last_err = None
    for mod_name in CANDIDATE_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            factory = _resolve_factory_from_module(mod)
            _debug("Using module:", mod_name)
            return mod, factory
        except Exception as e:
            last_err = e
            continue

    root = Path(__file__).resolve().parents[2]
    local_file = root / "third_party" / "efficientvit" / "efficientvit" / "seg_model_zoo.py"
    if local_file.exists():
        try:
            mod = _import_from_file(local_file)
            factory = _resolve_factory_from_module(mod)
            _debug("Using local file:", str(local_file))
            return mod, factory
        except Exception as e:
            last_err = e

    hint = ("Set PYTHONPATH to include third_party/efficientvit or set "
            "EVIT_CREATE_FN=efficientvit.seg_model_zoo:create_seg_model. "
            f"Last error: {last_err}")
    raise ImportError("Could not import EfficientViT seg module. " + hint)


def _unwrap_state_dict(sd):
    """Handle checkpoints with wrappers like {'state_dict': ...} or {'model': ...}.
       Also strip an optional 'module.' prefix from keys."""
    if isinstance(sd, dict):
        for key in ("state_dict", "model", "net", "module"):
            if key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break
    if isinstance(sd, dict):
        new_sd = {}
        for k, v in sd.items():
            if isinstance(k, str) and k.startswith("module."):
                new_sd[k[7:]] = v
            else:
                new_sd[k] = v
        sd = new_sd
    return sd


def _safe_load_state_dict(model, ckpt_path: str, strict=False):
    try:
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    except TypeError:
        sd = torch.load(ckpt_path, map_location='cpu')
    sd = _unwrap_state_dict(sd)
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    if missing or unexpected:
        print("[WARN] load_state_dict mismatched keys — missing:", len(missing), "unexpected:", len(unexpected))
        if len(unexpected) < 20: print("  unexpected:", unexpected)


def _infer_dataset(model_name: str, ckpt_path: str, fallback: str = 'ade20k') -> str:
    nm = (model_name or '').lower()
    ck = (ckpt_path or '').lower()
    for ds in ('ade20k', 'cityscapes'):
        if ds in nm or ds in ck:
            return ds
    return fallback


def _normalize_model_name(model_name: str, dataset: str, ckpt_path: str) -> str:
    n = (model_name or '').strip().lower()
    if n.startswith('efficientvit-seg-'):
        return n
    ds = _infer_dataset(n, ckpt_path, fallback=dataset or 'ade20k')
    tokens = n.split('-')
    cand = tokens[0] if tokens else n
    if cand in {'b0','b1','b2','b3','l1','l2'}:
        return f"efficientvit-seg-{cand}-{ds}"
    if len(tokens) >= 2 and tokens[0] in {'b0','b1','b2','b3','l1','l2'} and tokens[1] in {'ade20k','cityscapes'}:
        return f"efficientvit-seg-{tokens[0]}-{tokens[1]}"
    return n


def load_efficientvit_seg(model_name: str, ckpt_path: str, device='cuda') -> nn.Module:
    seg_mod, factory = _import_seg_module()

    dataset = 'ade20k'
    normalized = _normalize_model_name(model_name, dataset, ckpt_path)
    _debug('normalized model name:', normalized)

    ok, obj = _filtered_call(
        factory,
        name=normalized, model_name=normalized, arch=normalized,
        dataset=dataset, num_classes=150, pretrained=False
    )
    if not ok:
        obj = factory(normalized)
    model = obj

    _safe_load_state_dict(model, ckpt_path, strict=False)
    model.eval()
    if device.startswith('cuda') and not torch.cuda.is_available():
        device = 'cpu'
    _debug('using device:', device)
    model.to(device)
    return model

