import argparse
import csv
import json
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from mmengine.config import Config
from mmengine.structures import PixelData
from mmseg.structures import SegDataSample


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".JPG")
MASK_SUFFIXES = (".png", ".tif", ".tiff", ".jpg", ".bmp")


def install_mmseg_inference_compat():
    """Avoid importing mmcv CUDA ops that are unused by SegEarth-OV3 inference."""
    models = types.ModuleType("mmseg.models")
    segmentors = types.ModuleType("mmseg.models.segmentors")
    preprocessors = types.ModuleType("mmseg.models.data_preprocessor")
    registry = types.ModuleType("mmseg.registry")

    class BaseSegmentor(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class SegDataPreProcessor:
        pass

    class Registry:
        def register_module(self, *args, **kwargs):
            if args and isinstance(args[0], type):
                return args[0]

            def decorator(cls):
                return cls

            return decorator

    segmentors.BaseSegmentor = BaseSegmentor
    preprocessors.SegDataPreProcessor = SegDataPreProcessor
    registry.MODELS = Registry()
    sys.modules["mmseg.models"] = models
    sys.modules["mmseg.models.segmentors"] = segmentors
    sys.modules["mmseg.models.data_preprocessor"] = preprocessors
    sys.modules["mmseg.registry"] = registry


def parse_args():
    parser = argparse.ArgumentParser(
        description="Windows evaluator for SegEarth-OV3 without mmcv-full.")
    parser.add_argument("config", help="Path to an original cfg_*.py file.")
    parser.add_argument("--data-root", help="Override config data_root.")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Randomly sample a fixed-size evaluation subset.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used by --sample-size.")
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Preserve LoveDA Rural/Urban proportions when sampling.")
    parser.add_argument(
        "--sample-list",
        help=(
            "JSON sample-list path. Load it when the file exists; otherwise "
            "save the generated subset to this path."))
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--save-dir", default="work_dirs/windows_eval")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--no-reduce-zero-label", action="store_true")
    return parser.parse_args()


def read_class_names(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip().split(",")[0] for line in handle if line.strip()]


def resolve_path(project_root, path):
    path = Path(path)
    return path if path.is_absolute() else project_root / path


def collect_files(directory, suffixes):
    files = []
    for suffix in suffixes:
        files.extend(directory.rglob(f"*{suffix}"))
    return sorted(set(files))


def pair_images_and_masks(image_dir, mask_dir):
    image_files = collect_files(image_dir, IMAGE_SUFFIXES)
    mask_files = collect_files(mask_dir, MASK_SUFFIXES)
    masks_by_stem = {}
    for mask in mask_files:
        masks_by_stem.setdefault(mask.stem, []).append(mask)

    pairs = []
    missing = []
    for image in image_files:
        candidates = masks_by_stem.get(image.stem, [])
        if not candidates:
            missing.append(image)
            continue
        pairs.append((image, candidates[0]))

    if not pairs:
        raise RuntimeError(
            f"No image/mask pairs found.\nImages: {image_dir}\nMasks: {mask_dir}")
    if missing:
        print(f"Warning: skipped {len(missing)} images without a matching mask.")
    return pairs


def load_sample_list(path, pairs):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    names = payload["images"] if isinstance(payload, dict) else payload
    pairs_by_name = {image.name: (image, mask) for image, mask in pairs}
    missing = [name for name in names if name not in pairs_by_name]
    if missing:
        raise RuntimeError(
            f"{len(missing)} samples from {path} are absent from the dataset. "
            f"First missing sample: {missing[0]}")
    return [pairs_by_name[name] for name in names]


def discover_loveda_strata(data_root, pairs):
    """Recover Rural/Urban membership after LoveDA has been flattened."""
    source_root = data_root / "Val" / "Val"
    pairs_by_name = {image.name: (image, mask) for image, mask in pairs}
    strata = {}
    for domain in ("Rural", "Urban"):
        source_dir = source_root / domain / "images_png"
        if not source_dir.is_dir():
            strata = None
            break
        names = sorted(path.name for path in source_dir.glob("*.png"))
        strata[domain] = [
            pairs_by_name[name] for name in names if name in pairs_by_name
        ]
    if strata is not None:
        if sum(len(items) for items in strata.values()) == len(pairs):
            return strata

    # Official LoveDA validation IDs are contiguous after flattening:
    # Rural 2522-3513 (992 images), Urban 3514-4190 (677 images).
    numeric_pairs = []
    try:
        numeric_pairs = [
            (int(image.stem), (image, mask)) for image, mask in pairs
        ]
    except ValueError:
        return None
    ids = {image_id for image_id, _ in numeric_pairs}
    if ids != set(range(2522, 4191)):
        return None
    return {
        "Rural": [pair for image_id, pair in numeric_pairs if image_id <= 3513],
        "Urban": [pair for image_id, pair in numeric_pairs if image_id >= 3514],
    }


def allocate_stratified_counts(strata, sample_size):
    total = sum(len(items) for items in strata.values())
    raw = {
        name: sample_size * len(items) / total
        for name, items in strata.items()
    }
    counts = {name: int(value) for name, value in raw.items()}
    remaining = sample_size - sum(counts.values())
    order = sorted(
        strata,
        key=lambda name: (raw[name] - counts[name], len(strata[name])),
        reverse=True)
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def select_pairs(pairs, data_root, sample_size, seed, stratified):
    if sample_size is None:
        return pairs, None
    if sample_size <= 0:
        raise ValueError("--sample-size must be positive.")
    if sample_size > len(pairs):
        raise ValueError(
            f"--sample-size={sample_size} exceeds {len(pairs)} pairs.")

    rng = random.Random(seed)
    strata_counts = None
    if stratified:
        strata = discover_loveda_strata(data_root, pairs)
        if strata is None:
            raise RuntimeError(
                "--stratified could not recover LoveDA Rural/Urban membership "
                "from the original directories or official validation IDs.")
        strata_counts = allocate_stratified_counts(strata, sample_size)
        selected = []
        for name, items in strata.items():
            selected.extend(rng.sample(items, strata_counts[name]))
        rng.shuffle(selected)
    else:
        selected = rng.sample(pairs, sample_size)
    return selected, strata_counts


def save_sample_list(path, pairs, seed, stratified, strata_counts):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "stratified": stratified,
        "size": len(pairs),
        "strata": strata_counts,
        "images": [image.name for image, _ in pairs],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_mask(path, reduce_zero_label, ignore_index):
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        if np.array_equal(mask[..., 0], mask[..., 1]) and np.array_equal(
                mask[..., 0], mask[..., 2]):
            mask = mask[..., 0]
        else:
            raise ValueError(
                f"{path} is a color mask. Convert it to class-index masks first.")
    mask = mask.astype(np.int64)
    if reduce_zero_label:
        zero_mask = mask == 0
        valid = mask != ignore_index
        mask[valid] -= 1
        mask[zero_mask] = ignore_index
    return mask


def update_histogram(histogram, prediction, target, num_classes, ignore_index):
    valid = (
        (target != ignore_index)
        & (target >= 0)
        & (target < num_classes)
        & (prediction >= 0)
        & (prediction < num_classes)
    )
    encoded = num_classes * target[valid] + prediction[valid]
    histogram += np.bincount(
        encoded, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)


def calculate_metrics(histogram):
    intersection = np.diag(histogram)
    gt_area = histogram.sum(axis=1)
    pred_area = histogram.sum(axis=0)
    union = gt_area + pred_area - intersection

    iou = np.divide(
        intersection, union, out=np.full_like(intersection, np.nan, dtype=float),
        where=union > 0)
    accuracy = np.divide(
        intersection, gt_area,
        out=np.full_like(intersection, np.nan, dtype=float), where=gt_area > 0)
    total = histogram.sum()
    overall_accuracy = float(intersection.sum() / total) if total else float("nan")
    return iou, accuracy, overall_accuracy


def save_results(save_dir, config_name, class_names, iou, accuracy, overall, elapsed):
    save_dir.mkdir(parents=True, exist_ok=True)
    valid_iou = iou[~np.isnan(iou)]
    valid_acc = accuracy[~np.isnan(accuracy)]
    summary = {
        "config": config_name,
        "aAcc": overall * 100,
        "mIoU": float(valid_iou.mean() * 100),
        "mAcc": float(valid_acc.mean() * 100),
        "elapsed_seconds": elapsed,
        "classes": [
            {
                "name": class_names[index] if index < len(class_names)
                else f"class_{index}",
                "IoU": None if np.isnan(iou[index]) else float(iou[index] * 100),
                "Acc": None if np.isnan(accuracy[index])
                else float(accuracy[index] * 100),
            }
            for index in range(len(iou))
        ],
    }
    with open(save_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    with open(save_dir / "per_class.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("name", "IoU", "Acc"))
        writer.writeheader()
        writer.writerows(summary["classes"])
    return summary


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    config_path = resolve_path(project_root, args.config).resolve()
    cfg = Config.fromfile(str(config_path))

    dataset_cfg = cfg.test_dataloader.dataset
    data_root = args.data_root or dataset_cfg.get("data_root", cfg.get("data_root"))
    data_root = resolve_path(project_root, data_root).resolve()
    prefixes = dataset_cfg["data_prefix"]
    image_dir = (data_root / prefixes["img_path"]).resolve()
    mask_dir = (data_root / prefixes["seg_map_path"]).resolve()
    reduce_zero_label = (
        False if args.no_reduce_zero_label
        else bool(dataset_cfg.get("reduce_zero_label", False))
    )

    class_file = resolve_path(project_root, cfg.model["classname_path"]).resolve()
    class_names = read_class_names(class_file)
    pairs = pair_images_and_masks(image_dir, mask_dir)

    save_dir = resolve_path(project_root, args.save_dir).resolve()
    sample_list_path = (
        resolve_path(project_root, args.sample_list).resolve()
        if args.sample_list else save_dir / "sample_list.json"
    )
    strata_counts = None
    if args.sample_list and sample_list_path.is_file():
        pairs = load_sample_list(sample_list_path, pairs)
        print(f"Loaded sample list: {sample_list_path}")
    elif args.sample_size is not None:
        pairs, strata_counts = select_pairs(
            pairs,
            data_root,
            args.sample_size,
            args.seed,
            args.stratified)
        save_sample_list(
            sample_list_path,
            pairs,
            args.seed,
            args.stratified,
            strata_counts)
        print(f"Saved sample list: {sample_list_path}")
    elif args.max_images is not None:
        pairs = pairs[:args.max_images]

    print(f"Config: {config_path}")
    print(f"Images: {image_dir}")
    print(f"Masks: {mask_dir}")
    print(f"Pairs: {len(pairs)}")
    print(f"Classes: {len(class_names)}")
    print(f"reduce_zero_label: {reduce_zero_label}")
    if strata_counts:
        print(
            "Strata: "
            + ", ".join(
                f"{name}={count}" for name, count in strata_counts.items()))

    install_mmseg_inference_compat()
    from segearthov3_segmentor import SegEarthOV3Segmentation

    model_kwargs = dict(cfg.model)
    model_kwargs.pop("type", None)
    model_kwargs.pop("model_type", None)
    model = SegEarthOV3Segmentation(**model_kwargs)
    histogram = np.zeros((len(class_names), len(class_names)), dtype=np.int64)

    prediction_dir = save_dir / "predictions"
    if args.save_predictions:
        prediction_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    placeholder = torch.zeros((1, 3, 1, 1), device="cuda")
    for index, (image_path, mask_path) in enumerate(pairs, start=1):
        with Image.open(image_path) as image:
            image_size = image.size
        sample = SegDataSample()
        sample.set_metainfo({
            "img_path": str(image_path),
            "ori_shape": image_size[::-1],
        })
        prediction = model.predict(placeholder, data_samples=[sample])
        prediction = prediction[0].pred_sem_seg.data.squeeze(0).cpu().numpy()
        target = load_mask(mask_path, reduce_zero_label, args.ignore_index)
        if prediction.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {image_path.name}: "
                f"prediction={prediction.shape}, target={target.shape}")
        update_histogram(
            histogram, prediction, target, len(class_names), args.ignore_index)

        if args.save_predictions:
            Image.fromarray(prediction.astype(np.uint8)).save(
                prediction_dir / f"{image_path.stem}.png")
        print(f"[{index}/{len(pairs)}] {image_path.name}")

    elapsed = time.time() - start
    iou, accuracy, overall = calculate_metrics(histogram)
    summary = save_results(
        save_dir, config_path.name, class_names, iou, accuracy, overall, elapsed)

    print("\nPer-class results")
    for item in summary["classes"]:
        print(f"{item['name']:<24} IoU={item['IoU']} Acc={item['Acc']}")
    print("\nSummary")
    print(f"aAcc: {summary['aAcc']:.2f}")
    print(f"mIoU: {summary['mIoU']:.2f}")
    print(f"mAcc: {summary['mAcc']:.2f}")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"Saved to: {save_dir}")


if __name__ == "__main__":
    main()
