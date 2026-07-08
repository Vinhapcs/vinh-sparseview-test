"""
normal.py - Omnidata Normal Map Extractor for DropGaussian
==========================================================
Generates per-camera surface normal maps (as .npy files) for all training
images of a scene, using the Omnidata DPT-Normal v2 model.

Output layout
-------------
  <source_path>/normals/<image_stem>.npy
      float16 array, shape (H, W, 3), values in [-1, 1] (unit normals).

All dependencies are stored inside the project root so the script runs
identically on Kaggle, Colab, or any local machine:

  <project_root>/
    checkpoints/
      omnidata_dpt_normal_v2.ckpt   <- download once (see below)
    omnidata_tools/                  <- auto-cloned from GitHub if missing
    normal.py                        <- this file

Checkpoint download (run once)
-------------------------------
  pip install gdown
  python -c "import gdown; gdown('https://drive.google.com/uc?id=1wNxVO4vVbDEMEpnAi_jwQObf2MFodcBR', output='checkpoints/omnidata_dpt_normal_v2.ckpt')"

Usage
-----
  # Single scene, resolution factor 4 (matches train.py -r 4)
  python normal.py -s dataset/mipnerf360/bonsai -r 4

  # Custom checkpoint path
  python normal.py -s dataset/mipnerf360/bonsai -r 4 --ckpt /path/to/ckpt

  # Batch
  for scene in bicycle bonsai counter garden kitchen room stump; do
      python normal.py -s dataset/mipnerf360/$scene -r 4
  done
"""

import os
import sys
import gc
import argparse
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Project-root-relative paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
OMNIDATA_DIR = PROJECT_ROOT / "omnidata_tools"
DEFAULT_CKPT = PROJECT_ROOT / "checkpoints" / "omnidata_dpt_normal_v2.ckpt"
OMNIDATA_REPO = "https://github.com/EPFL-VILAB/omnidata.git"


# ---------------------------------------------------------------------------
# Bootstrap: clone omnidata_tools into project if missing
# ---------------------------------------------------------------------------
def _ensure_omnidata():
    if (OMNIDATA_DIR / "torch").exists():
        return

    print("[normal.py] omnidata_tools not found - cloning from GitHub ...")
    tmp_repo = PROJECT_ROOT / "_omnidata_tmp_repo"
    subprocess.run(
        ["git", "clone", "--depth=1", OMNIDATA_REPO, str(tmp_repo)],
        check=True,
    )
    src = tmp_repo / "omnidata_tools"
    if not src.exists():
        raise RuntimeError(f"Expected 'omnidata_tools/' inside cloned repo at {tmp_repo}.")
    import shutil
    shutil.copytree(str(src), str(OMNIDATA_DIR))
    shutil.rmtree(str(tmp_repo))
    print(f"[normal.py] omnidata_tools saved to: {OMNIDATA_DIR}")


def _ensure_deps():
    """Install timm and einops if not already available."""
    missing = []
    try:
        import timm  # noqa
    except ImportError:
        missing.append("timm==0.6.13")
    try:
        import einops  # noqa
    except ImportError:
        missing.append("einops")
    if missing:
        print(f"[normal.py] Installing missing deps: {missing}")
        subprocess.run(
            [sys.executable, "-m", "pip", "install"] + missing + ["-q"],
            check=True,
        )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def load_model(ckpt_path: Path, device: torch.device) -> nn.Module:
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"\n[normal.py] Checkpoint not found:\n  {ckpt_path}\n\n"
            "Download it once:\n"
            "  pip install gdown\n"
            "  python -c \"import gdown; gdown("
            "'https://drive.google.com/uc?id=1wNxVO4vVbDEMEpnAi_jwQObf2MFodcBR'"
            f", output='{DEFAULT_CKPT}')\"\n"
        )

    torch_tools = str(OMNIDATA_DIR / "torch")
    if torch_tools not in sys.path:
        sys.path.insert(0, torch_tools)

    from modules.midas.dpt_depth import DPTDepthModel  # type: ignore

    print(f"[normal.py] Loading Omnidata DPT-Normal from:\n  {ckpt_path}")
    model = DPTDepthModel(backbone="vitb_rn50_384", non_negative=False)

    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {
        (k[len("model."):] if k.startswith("model.") else k): v
        for k, v in state_dict.items()
    }

    # Replace depth output head with 3-channel normal head
    if hasattr(model, "scratch") and hasattr(model.scratch, "output_conv"):
        model.scratch.output_conv[4] = nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0)
        model.scratch.output_conv[5] = nn.Identity()

    model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()

    del checkpoint, state_dict
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[normal.py] Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


# ---------------------------------------------------------------------------
# Image discovery
# ---------------------------------------------------------------------------
def _collect_images(source_path: Path, images_subdir: str, resolution: int):
    """Return list of (stem, pil_img, target_H, target_W)."""
    images_dir = source_path / images_subdir
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    split_file = source_path / "train_split.npy"
    if split_file.exists():
        filenames = np.load(str(split_file), allow_pickle=True).tolist()
        paths = [images_dir / fn for fn in filenames]
        print(f"[normal.py] train_split.npy: {len(paths)} images.")
    else:
        exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
        paths = sorted([p for p in images_dir.iterdir() if p.suffix in exts])
        print(f"[normal.py] No train_split.npy - found {len(paths)} images in {images_dir}")

    if not paths:
        raise RuntimeError(f"No images found in {images_dir}")

    items = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        W, H = img.size
        target_W = max(1, W // resolution)
        target_H = max(1, H // resolution)
        items.append((p.stem, img, target_H, target_W))
    return items


# ---------------------------------------------------------------------------
# Preprocessing transform (fixed 384x384 for Omnidata ViT backbone)
# ---------------------------------------------------------------------------
_TRANSFORM = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])


# ---------------------------------------------------------------------------
# Main extraction loop
# ---------------------------------------------------------------------------
def extract_normals(
    source_path: Path,
    images_subdir: str,
    resolution: int,
    ckpt_path: Path,
    device: torch.device,
    use_fp16: bool,
):
    model = load_model(ckpt_path, device)

    normal_dir = source_path / "normals"
    normal_dir.mkdir(parents=True, exist_ok=True)
    print(f"[normal.py] Output directory: {normal_dir}")

    items = _collect_images(source_path, images_subdir, resolution)
    skipped = sum(1 for stem, *_ in items if (normal_dir / f"{stem}.npy").exists())
    if skipped:
        print(f"[normal.py] Skipping {skipped} already-processed images (resumable).")

    for stem, pil_img, target_H, target_W in tqdm(items, desc="Extracting normals"):
        out_path = normal_dir / f"{stem}.npy"
        if out_path.exists():
            continue

        img_tensor = _TRANSFORM(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            if use_fp16 and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred = model(img_tensor)
            else:
                pred = model(img_tensor)

            if pred.dim() == 3:
                pred = pred.unsqueeze(0)

            # Resize to target resolution, L2-normalise channel dim
            pred = F.interpolate(
                pred.cpu().float(),
                size=(target_H, target_W),
                mode="bilinear",
                align_corners=False,
            )
            pred_norm = F.normalize(pred, p=2, dim=1)          # (1, 3, H, W)
            arr = (pred_norm.squeeze(0)
                            .permute(1, 2, 0)
                            .numpy()
                            .astype(np.float16))               # (H, W, 3)

        np.save(str(out_path), arr)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    total = len(items)
    new_ = total - skipped
    print(f"\n[normal.py] Done.  {new_} new + {skipped} skipped = {total} total.")
    print(f"[normal.py] Normal maps saved to: {normal_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract Omnidata DPT-Normal v2 surface normal maps for a DropGaussian scene.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-s", "--source_path", required=True,
        help="Path to scene directory (e.g. dataset/mipnerf360/bonsai).",
    )
    parser.add_argument(
        "-r", "--resolution", type=int, default=4,
        help=(
            "Resolution downscale factor matching train.py -r (default: 4). "
            "Output size = (H_orig // r, W_orig // r)."
        ),
    )
    parser.add_argument(
        "--images", default="images",
        help="Subdirectory inside source_path containing training images (default: 'images').",
    )
    parser.add_argument(
        "--ckpt", default=None,
        help=f"Path to Omnidata checkpoint. Default: {DEFAULT_CKPT}",
    )
    parser.add_argument(
        "--device", default=None,
        help="Compute device: 'cuda' or 'cpu'. Auto-detected if not set.",
    )
    fp16 = parser.add_mutually_exclusive_group()
    fp16.add_argument("--fp16",    dest="fp16", action="store_true",  default=True,
                      help="Use float16 inference on CUDA (default: enabled).")
    fp16.add_argument("--no_fp16", dest="fp16", action="store_false",
                      help="Disable float16 inference.")
    return parser.parse_args()


def main():
    args = parse_args()

    source_path = Path(args.source_path).resolve()
    if not source_path.exists():
        raise SystemExit(f"[normal.py] source_path does not exist: {source_path}")

    ckpt_path = Path(args.ckpt).resolve() if args.ckpt else DEFAULT_CKPT

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[normal.py] Scene    : {source_path}")
    print(f"[normal.py] Device   : {device}")
    print(f"[normal.py] Res.     : 1/{args.resolution}")
    print(f"[normal.py] FP16     : {args.fp16 and device.type == 'cuda'}")

    (PROJECT_ROOT / "checkpoints").mkdir(exist_ok=True)
    _ensure_omnidata()
    _ensure_deps()

    extract_normals(
        source_path=source_path,
        images_subdir=args.images,
        resolution=args.resolution,
        ckpt_path=ckpt_path,
        device=device,
        use_fp16=args.fp16,
    )


if __name__ == "__main__":
    main()
