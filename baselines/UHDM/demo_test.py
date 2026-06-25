import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image
from tqdm import tqdm

from model.nets import my_model


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Run ESDNet image demoireing.")
    parser.add_argument("--input", type=Path, required=True, help="Input image or directory.")
    parser.add_argument("--output", type=Path, default=Path("demo_dir/uhdm"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("pretrain_model/uhdm_checkpoint.pth"),
    )
    parser.add_argument("--variant", choices=("base", "large"), default="base")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    return parser.parse_args()


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def list_images(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input does not exist: {path}")
    images = sorted(
        item for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in: {path}")
    return images


def build_model(variant):
    sam_number = 1 if variant == "base" else 2
    return my_model(
        en_feature_num=48,
        en_inter_num=32,
        de_feature_num=64,
        de_inter_num=32,
        sam_number=sam_number,
    )


def load_checkpoint(model, checkpoint, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Run scripts/download_model.sh first."
        )
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    if state and next(iter(state)).startswith("module."):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)


def pad_to_multiple_of_32(image):
    _, _, height, width = image.shape
    width_total = math.ceil(width / 32) * 32 - width
    height_total = math.ceil(height / 32) * 32 - height
    left = width_total // 2
    right = width_total - left
    top = height_total // 2
    bottom = height_total - top

    channels = (
        F.pad(image[:, 0:1], (left, right, top, bottom), value=0.3827),
        F.pad(image[:, 1:2], (left, right, top, bottom), value=0.4141),
        F.pad(image[:, 2:3], (left, right, top, bottom), value=0.3912),
    )
    return torch.cat(channels, dim=1), (left, right, top, bottom)


def remove_padding(image, padding):
    left, right, top, bottom = padding
    height_end = -bottom if bottom else None
    width_end = -right if right else None
    return image[:, :, top:height_end, left:width_end]


def run_image(model, image_path, output_path, device):
    image = to_tensor(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    padded, padding = pad_to_multiple_of_32(image)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        restored = model(padded)[0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    restored = remove_padding(restored, padding).clamp(0, 1)
    save_image(restored.cpu(), output_path)
    return elapsed


def main():
    args = parse_args()
    device = resolve_device(args.device)
    model = build_model(args.variant).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    images = list_images(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"device={device} images={len(images)} variant={args.variant}")

    for image_path in tqdm(images, desc="Demoireing"):
        output_path = args.output / f"{image_path.stem}_demoire.png"
        elapsed = run_image(model, image_path, output_path, device)
        tqdm.write(f"{image_path.name}: {elapsed:.3f}s -> {output_path}")


if __name__ == "__main__":
    main()
