#!/usr/bin/env python3
"""
DartVision — Production YOLO11n -> ONNX (opset=12, 640x640) Training Pipeline.

Features:
  1. Canonical homography warp (`warp_deepdarts_to_canonical`) matching
     src/vision/boardGeometry.ts & src/vision/homography.ts EXACTLY:
       - 640x640 canonical image (outer double radius = 170 / 440 of width)
       - Sector 20 centered at 12 o'clock
       - Exact 4 anchors: top (5|20, -9°), right (13|6, 81°),
         bottom (17|3, 171°), left (8|11, 261°)
  2. Converter for DartVision Active Learning ZIP exports (`dartvision-samples-*.zip`):
       - Skips `tipAccuracy == "keypad_approx"` (with warning summary)
       - Labels ALL physically visible darts (`allTipsOnBoard`, fallback to `correctedTip`)
       - Class 4 (`dart_tip`), 0.05 x 0.05 box size for stable gradients
       - Automatic 85/15 train/val split + optional train oversampling (`repeat_factor`)
  3. Realistic room-lighting augmentations for evening lamp, cast shadows,
     high-ISO phone noise, AWB drift, and subtle tripod/OSB vibration blur.
  4. YOLO11n training (`fliplr=0.0`, `flipud=0.0`, `degrees=4`, `translate=0.04`),
     ONNX export (`opset=12`, `simplify=True`, `dynamic=False`), and `onnxruntime`
     output-shape verification (`[1, 9, N]`) matching `decodeYoloOutput`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Canonical geometry constants (mirrored EXACTLY from src/vision/boardGeometry.ts)
# ---------------------------------------------------------------------------
WARP_SIZE = 440.0
WARP_CENTER = WARP_SIZE / 2.0  # 220.0
ML_WARP_SIZE = 640
DOUBLE_OUTER_R_MM = 170.0
DART_TIP_CLASS_ID = 4
BOX_SIZE_NORM = 0.05

CLASS_NAMES = [
    "cal_top",     # 0: 5|20  (-9°)
    "cal_right",   # 1: 13|6  (81°)
    "cal_bottom",  # 2: 17|3  (171°)
    "cal_left",    # 3: 8|11  (261°)
    "dart_tip",    # 4: dart tip keypoint box
]


def polar_to_canonical(angle_deg: float, radius_mm: float, out_size: int = ML_WARP_SIZE) -> tuple[float, float]:
    """Mirror of polarToCanonical() in src/vision/boardGeometry.ts scaled to out_size."""
    rad = math.radians(angle_deg - 90.0)
    scale = out_size / WARP_SIZE
    x = (WARP_CENTER + math.cos(rad) * radius_mm) * scale
    y = (WARP_CENTER + math.sin(rad) * radius_mm) * scale
    return (x, y)


def canonical_anchor_points(out_size: int = ML_WARP_SIZE) -> np.ndarray:
    """
    Exact 4 outer-double wire intersections in canonical space:
      [top (5|20, -9°), right (13|6, 81°), bottom (17|3, 171°), left (8|11, 261°)]
    """
    angles = (-9.0, 81.0, 171.0, 261.0)
    return np.array([polar_to_canonical(a, DOUBLE_OUTER_R_MM, out_size) for a in angles], dtype=np.float32)


def warp_deepdarts_to_canonical(
    image_bgr: np.ndarray,
    cal_points_xy: Sequence[Sequence[float]],
    dart_tips_xy: Sequence[Sequence[float]] = (),
    out_size: int = ML_WARP_SIZE,
    anchor_order: str = "trbl",
) -> tuple[np.ndarray, list[tuple[float, float]], np.ndarray]:
    """
    Rectify a raw DeepDarts photo into DartVision's canonical board plane (out_size x out_size)
    and transform every dart_tip coordinate through the exact same homography matrix H.

    Args:
        image_bgr: Source BGR image (H, W, 3).
        cal_points_xy: 4 calibration anchor points in source pixel coordinates.
        dart_tips_xy: Optional list of (x, y) dart tips in source pixel coordinates.
        out_size: Output square dimension (default 640 matching ML_WARP_SIZE).
        anchor_order:
            - "trbl": [top (5|20), right (13|6), bottom (17|3), left (8|11)] (DartVision order)
            - "tblr": [top (5|20), bottom (17|3), left (8|11), right (13|6)] (DeepDarts default order)

    Returns:
        (warped_bgr, warped_tips_xy, homography_3x3)
    """
    if len(cal_points_xy) != 4:
        raise ValueError(f"Expected exactly 4 calibration points, got {len(cal_points_xy)}")

    pts = np.array(cal_points_xy, dtype=np.float32)
    if anchor_order == "tblr":
        # Reorder [top, bottom, left, right] -> [top, right, bottom, left]
        pts = pts[[0, 3, 1, 2]]
    elif anchor_order != "trbl":
        raise ValueError(f"Unsupported anchor_order={anchor_order!r} (expected 'trbl' or 'tblr')")

    dst = canonical_anchor_points(out_size)
    H = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(
        image_bgr,
        H,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    warped_tips: list[tuple[float, float]] = []
    if len(dart_tips_xy) > 0:
        src_tips = np.array(dart_tips_xy, dtype=np.float32).reshape(-1, 1, 2)
        dst_tips = cv2.perspectiveTransform(src_tips, H).reshape(-1, 2)
        for tx, ty in dst_tips:
            if 0.0 <= tx < out_size and 0.0 <= ty < out_size:
                warped_tips.append((float(tx), float(ty)))

    return warped, warped_tips, H


def format_yolo_label_line(class_id: int, cx_norm: float, cy_norm: float, box_w: float = BOX_SIZE_NORM, box_h: float = BOX_SIZE_NORM) -> str:
    """Clamp normalized box center to [0, 1] and format a single YOLO detection line."""
    cx = max(0.0, min(1.0, float(cx_norm)))
    cy = max(0.0, min(1.0, float(cy_norm)))
    w = max(0.005, min(1.0, float(box_w)))
    h = max(0.005, min(1.0, float(box_h)))
    return f"{int(class_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def write_canonical_sample(
    image_bgr: np.ndarray,
    tips_norm: Sequence[tuple[float, float]],
    out_img_path: Path,
    out_lbl_path: Path,
    cal_points_norm: Sequence[tuple[float, float]] | None = None,
    box_size: float = BOX_SIZE_NORM,
) -> None:
    """Save canonical image and corresponding YOLO .txt label file (tips + optional 4 anchors)."""
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    out_lbl_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

    lines: list[str] = []
    if cal_points_norm is not None and len(cal_points_norm) == 4:
        for cid, (ax, ay) in enumerate(cal_points_norm):
            lines.append(format_yolo_label_line(cid, ax, ay, 0.04, 0.04))
    for tx, ty in tips_norm:
        lines.append(format_yolo_label_line(DART_TIP_CLASS_ID, tx, ty, box_size, box_size))
    out_lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------------------------------------------------------------------------
# Realistic room-lighting, shadow, ISO noise & AWB augmentations
# ---------------------------------------------------------------------------
def augment_room_lighting(image_bgr: np.ndarray, rng: random.Random | None = None) -> np.ndarray:
    """
    Simulate challenging home dartboard conditions while preserving geometry:
      - random directional polygonal cast shadow (side lamp / dart / player)
      - linear side-lamp brightness gradient (left/right/top)
      - evening exposure drop + Gaussian/Poisson high-ISO phone noise
      - warm/cool auto white balance (AWB) drift
      - subtle motion / wall-vibration blur
    """
    r = rng if rng is not None else random.Random()
    img = image_bgr.astype(np.float32)
    h, w = img.shape[:2]

    # 1. Exposure scaling (simulates evening dim lighting)
    if r.random() < 0.85:
        gain = r.uniform(0.38, 1.15)
        img *= gain

    # 2. Warm / cool AWB shift (B, G, R multipliers)
    if r.random() < 0.75:
        warmth = r.uniform(-0.18, 0.22)
        b_mult = max(0.72, 1.0 - warmth)
        g_mult = r.uniform(0.94, 1.06)
        r_mult = max(0.72, 1.0 + warmth)
        img[:, :, 0] *= b_mult
        img[:, :, 1] *= g_mult
        img[:, :, 2] *= r_mult

    # 3. Linear side-lamp brightness gradient (left / right / top)
    if r.random() < 0.80:
        direction = r.choice(("left", "right", "top", "diag"))
        strength = r.uniform(0.18, 0.52)
        if direction == "left":
            grad = np.linspace(1.0 + strength * 0.4, 1.0 - strength, w, dtype=np.float32)[None, :]
        elif direction == "right":
            grad = np.linspace(1.0 - strength, 1.0 + strength * 0.4, w, dtype=np.float32)[None, :]
        elif direction == "top":
            grad = np.linspace(1.0 + strength * 0.35, 1.0 - strength, h, dtype=np.float32)[:, None]
        else:
            gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
            gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            grad = (1.0 + strength * 0.3) - strength * 0.65 * (gx + gy)
        grad = np.clip(grad, 0.35, 1.35)
        img *= grad[:, :, None]

    # 4. Random directional cast polygon shadows (side lamp / dart shadow / hand edge)
    n_shadows = r.randint(1, 3) if r.random() < 0.85 else 0
    for _ in range(n_shadows):
        x0 = r.randint(0, w - 1)
        y0 = r.randint(0, h - 1)
        ang = r.uniform(0.0, 2.0 * math.pi)
        length = r.uniform(w * 0.16, w * 0.65)
        half_w_start = r.uniform(6.0, 32.0)
        half_w_end = r.uniform(half_w_start, half_w_start + 75.0)
        ux, uy = math.cos(ang), math.sin(ang)
        px, py = -uy, ux
        poly = np.array(
            [
                [x0 + px * half_w_start, y0 + py * half_w_start],
                [x0 - px * half_w_start, y0 - py * half_w_start],
                [x0 + ux * length - px * half_w_end, y0 + uy * length - py * half_w_end],
                [x0 + ux * length + px * half_w_end, y0 + uy * length + py * half_w_end],
            ],
            dtype=np.int32,
        )
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillConvexPoly(mask, poly, 1.0)
        # Soft penumbra blur mimicking real lamp shadow
        k = r.choice((11, 19, 27, 35))
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        shadow_drop = r.uniform(0.28, 0.62)
        img *= (1.0 - mask[:, :, None] * shadow_drop)

    # 5. Subtle Poisson shot noise + Gaussian ISO noise
    if r.random() < 0.80:
        img_clipped = np.clip(img, 0.0, 255.0)
        if r.random() < 0.5:
            scale = r.uniform(0.4, 1.2)
            noisy = np.random.poisson(np.maximum(0.0, img_clipped * scale)) / max(1e-5, scale)
            img = noisy.astype(np.float32)
        sigma = r.uniform(2.5, 11.0)
        noise = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
        img += noise

    img = np.clip(img, 0.0, 255.0).astype(np.uint8)

    # 6. Occasional subtle vibration / motion blur
    if r.random() < 0.25:
        k = r.choice((3, 5))
        if r.random() < 0.5:
            img = cv2.GaussianBlur(img, (k, k), 0)
        else:
            kernel = np.zeros((k, k), dtype=np.float32)
            if r.random() < 0.5:
                kernel[k // 2, :] = 1.0 / k
            else:
                kernel[:, k // 2] = 1.0 / k
            img = cv2.filter2D(img, -1, kernel)

    return img


# ---------------------------------------------------------------------------
# DartVision Active Learning ZIP converter
# ---------------------------------------------------------------------------
def _extract_sample_tips_norm(sample: dict, canonical_size: float) -> list[tuple[float, float]]:
    """
    Read ALL visible dart tips on after.jpg from v2 (`allTipsOnBoardNorm` / `allTipsOnBoard`)
    with safe fallback to v1 (`correctedTipNorm` / `correctedTip`).
    """
    if isinstance(sample.get("allTipsOnBoardNorm"), list) and len(sample["allTipsOnBoardNorm"]) > 0:
        return [(float(p["x"]), float(p["y"])) for p in sample["allTipsOnBoardNorm"]]

    if isinstance(sample.get("allTipsOnBoard"), list) and len(sample["allTipsOnBoard"]) > 0:
        return [(float(p["x"]) / canonical_size, float(p["y"]) / canonical_size) for p in sample["allTipsOnBoard"]]

    if isinstance(sample.get("correctedTipNorm"), dict):
        p = sample["correctedTipNorm"]
        return [(float(p["x"]), float(p["y"]))]

    if isinstance(sample.get("correctedTip"), dict):
        p = sample["correctedTip"]
        return [(float(p["x"]) / canonical_size, float(p["y"]) / canonical_size)]

    return []


def convert_dartvision_zip(
    zip_path: Path,
    dataset_root: Path,
    *,
    val_ratio: float = 0.15,
    repeat_factor: int = 1,
    aug_copies: int = 2,
    include_keypad_approx: bool = False,
    seed: int = 42,
) -> dict[str, int]:
    """
    Convert a `dartvision-samples-*.zip` export into YOLO11n format inside `dataset_root`.
    Skips `keypad_approx` samples unless `include_keypad_approx=True`.
    """
    rng = random.Random(seed)
    tmp_dir = dataset_root / "_tmp_extract"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)

    manifest_path = tmp_dir / "annotations.json"
    if not manifest_path.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise FileNotFoundError(f"Brak pliku annotations.json w archiwum {zip_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    canonical_size = float(manifest.get("canonicalSize", WARP_SIZE))

    valid_samples: list[dict] = []
    skipped_keypad = 0
    skipped_empty = 0

    for s in samples:
        acc = s.get("tipAccuracy", "predicted_accepted")
        if acc == "keypad_approx" and not include_keypad_approx:
            skipped_keypad += 1
            continue
        tips = _extract_sample_tips_norm(s, canonical_size)
        if not tips:
            skipped_empty += 1
            continue
        valid_samples.append({**s, "_tips_norm": tips})

    if skipped_keypad > 0:
        print(
            f"[WARN] Pominięto {skipped_keypad} próbek z tipAccuracy='keypad_approx' "
            f"(przybliżony środek sektora z klawiatury psuje precyzję grotu)."
        )

    rng.shuffle(valid_samples)
    n_val = max(1, int(round(len(valid_samples) * val_ratio))) if len(valid_samples) >= 5 else 0
    val_samples = valid_samples[:n_val]
    train_samples = valid_samples[n_val:]

    # Canonical 4 calibration anchors (normalized 0..1)
    cal_norm = [
        (x / ML_WARP_SIZE, y / ML_WARP_SIZE) for (x, y) in canonical_anchor_points(ML_WARP_SIZE)
    ]

    train_written = 0
    val_written = 0

    def _save_entry(sample: dict, split: str, stem_suffix: str, augment: bool) -> bool:
        img_rel = sample.get("afterImage")
        if not img_rel:
            return False
        src_img = tmp_dir / img_rel
        if not src_img.exists():
            return False
        img = cv2.imread(str(src_img))
        if img is None:
            return False
        if img.shape[0] != ML_WARP_SIZE or img.shape[1] != ML_WARP_SIZE:
            img = cv2.resize(img, (ML_WARP_SIZE, ML_WARP_SIZE), interpolation=cv2.INTER_LINEAR)
        if augment:
            img = augment_room_lighting(img, rng)

        sid = sample.get("id", "sample")
        out_img = dataset_root / "images" / split / f"dv_{sid}{stem_suffix}.jpg"
        out_lbl = dataset_root / "labels" / split / f"dv_{sid}{stem_suffix}.txt"
        write_canonical_sample(
            img,
            sample["_tips_norm"],
            out_img,
            out_lbl,
            cal_points_norm=cal_norm,
            box_size=BOX_SIZE_NORM,
        )
        return True

    for s in train_samples:
        for rep in range(max(1, repeat_factor)):
            suffix = "" if rep == 0 else f"_r{rep}"
            if _save_entry(s, "train", suffix, augment=False):
                train_written += 1
            for a in range(max(0, aug_copies)):
                if _save_entry(s, "train", f"{suffix}_aug{a}", augment=True):
                    train_written += 1

    for s in val_samples:
        if _save_entry(s, "val", "", augment=False):
            val_written += 1

    shutil.rmtree(tmp_dir, ignore_errors=True)
    stats = {
        "total_in_zip": len(samples),
        "valid_samples": len(valid_samples),
        "skipped_keypad_approx": skipped_keypad,
        "skipped_empty": skipped_empty,
        "train_images_written": train_written,
        "val_images_written": val_written,
    }
    print(f"[INFO] Konwersja ZIP zakończona: {stats}")
    return stats


def write_data_yaml(dataset_root: Path) -> Path:
    """Create YOLO data.yaml compatible with OnnxDeepDartsBackend class ordering."""
    yaml_path = dataset_root / "data.yaml"
    content = "\n".join(
        [
            f"path: {dataset_root.resolve()}",
            "train: images/train",
            "val: images/val",
            "",
            "names:",
            *[f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)],
            "",
        ]
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def augment_directory_inplace(
    images_dir: Path,
    labels_dir: Path,
    copies_per_image: int = 1,
    seed: int = 42,
) -> int:
    """Generate offline lighting-augmented copies of canonical training images & copy their labels."""
    rng = random.Random(seed)
    created = 0
    exts = {".jpg", ".jpeg", ".png"}
    originals = [p for p in sorted(images_dir.iterdir()) if p.suffix.lower() in exts and "_roomaug" not in p.stem]
    for img_path in originals:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for c in range(copies_per_image):
            aug = augment_room_lighting(img, rng)
            out_img = images_dir / f"{img_path.stem}_roomaug{c}.jpg"
            out_lbl = labels_dir / f"{img_path.stem}_roomaug{c}.txt"
            cv2.imwrite(str(out_img), aug, [cv2.IMWRITE_JPEG_QUALITY, 94])
            shutil.copy2(lbl_path, out_lbl)
            created += 1
    print(f"[INFO] Wygenerowano {created} kopii z augmentacją oświetlenia w {images_dir}")
    return created


# ---------------------------------------------------------------------------
# Training, ONNX export (opset=12), and onnxruntime verification
# ---------------------------------------------------------------------------
def verify_onnx_model(onnx_path: Path) -> dict:
    """Verify ONNX input/output tensor shapes match decodeYoloOutput() in detectorBackend.ts."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    dummy = np.zeros((1, 3, ML_WARP_SIZE, ML_WARP_SIZE), dtype=np.float32)
    outputs = sess.run([out_meta.name], {inp.name: dummy})
    out_arr = outputs[0]
    shape = list(out_arr.shape)

    expected_c = 4 + len(CLASS_NAMES)  # 4 + 5 = 9
    ok = (
        len(shape) == 3
        and shape[0] == 1
        and (shape[1] == expected_c or shape[2] == expected_c)
    )
    info = {
        "input_name": inp.name,
        "input_shape": list(inp.shape),
        "output_name": out_meta.name,
        "output_shape": shape,
        "expected_channels": expected_c,
        "compatible_with_dartvision": ok,
        "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
    }
    print(f"[VERIFY] {json.dumps(info, indent=2)}")
    if not ok:
        raise RuntimeError(
            f"Niezgodny kształt wyjścia ONNX: {shape} — oczekiwano [1, {expected_c}, N] lub [1, N, {expected_c}]"
        )
    return info


def train_and_export(
    data_yaml: Path,
    *,
    base_weights: str = "yolo11n.pt",
    epochs: int = 80,
    batch: int = 16,
    device: str | int = 0,
    project_dir: Path = Path("runs/dartvision"),
    run_name: str = "yolo11n_canonical",
    export_dest: Path = Path("deepdarts.onnx"),
) -> Path:
    """Train YOLO11n with no flips and export verified opset=12 ONNX."""
    from ultralytics import YOLO

    model = YOLO(base_weights)
    model.train(
        data=str(data_yaml),
        imgsz=ML_WARP_SIZE,
        epochs=epochs,
        batch=batch,
        device=device,
        project=str(project_dir),
        name=run_name,
        # Strictly forbid horizontal/vertical flips (dartboard numbering is asymmetric!)
        fliplr=0.0,
        flipud=0.0,
        degrees=4.0,
        translate=0.04,
        scale=0.08,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.45,
        mosaic=0.0,
        close_mosaic=0,
        patience=20,
    )

    best_pt = project_dir / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Nie znaleziono wytrenowanych wag: {best_pt}")

    best_model = YOLO(str(best_pt))
    exported = Path(
        best_model.export(
            format="onnx",
            imgsz=ML_WARP_SIZE,
            opset=12,
            simplify=True,
            dynamic=False,
        )
    )
    export_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, export_dest)
    print(f"[INFO] Skopiowano model ONNX do: {export_dest.resolve()}")
    verify_onnx_model(export_dest)
    return export_dest


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DartVision YOLO11n -> ONNX training pipeline")
    p.add_argument(
        "--mode",
        choices=("convert-zip", "augment-train", "train", "verify", "full"),
        default="full",
    )
    p.add_argument("--dataset-root", type=Path, default=Path("datasets/dartvision"))
    p.add_argument("--zip-path", type=Path, default=None, help="Path to dartvision-samples-*.zip")
    p.add_argument("--base-weights", type=str, default="yolo11n.pt")
    p.add_argument("--epochs", type=int, default=80, help="80 for base DeepDarts, 40 for fine-tuning")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--repeat-factor", type=int, default=1, help="Oversample custom ZIP train frames (e.g. 3)")
    p.add_argument("--aug-copies", type=int, default=2, help="Extra lighting-augmented copies per ZIP train frame")
    p.add_argument("--include-keypad-approx", action="store_true")
    p.add_argument("--onnx-out", type=Path, default=Path("deepdarts.onnx"))
    return p.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    args = parse_args()
    device: str | int = int(args.device) if args.device.isdigit() else args.device

    if args.mode in ("convert-zip", "full"):
        if args.zip_path is not None:
            convert_dartvision_zip(
                args.zip_path,
                args.dataset_root,
                repeat_factor=args.repeat_factor,
                aug_copies=args.aug_copies,
                include_keypad_approx=args.include_keypad_approx,
            )
        elif args.mode == "convert-zip":
            raise SystemExit("--zip-path is required for --mode convert-zip")

    if args.mode == "augment-train":
        augment_directory_inplace(
            args.dataset_root / "images" / "train",
            args.dataset_root / "labels" / "train",
            copies_per_image=args.aug_copies,
        )
        return

    if args.mode == "verify":
        verify_onnx_model(args.onnx_out)
        return

    data_yaml = write_data_yaml(args.dataset_root)
    if args.mode in ("train", "full"):
        train_and_export(
            data_yaml,
            base_weights=args.base_weights,
            epochs=args.epochs,
            batch=args.batch,
            device=device,
            export_dest=args.onnx_out,
        )


if __name__ == "__main__":
    main()
