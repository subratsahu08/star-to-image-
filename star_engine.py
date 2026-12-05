"""Starfield generation and two-stage background-removal-first portrait engine.

Uses PyTorch/OpenCV/SciPy when available locally, and automatically falls back
to pure NumPy + Pillow algorithms in lightweight serverless environments (e.g. Vercel).
"""

from __future__ import annotations

from collections import deque
import importlib.util
import io
import os
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore

try:
    from scipy.spatial import cKDTree  # type: ignore
except Exception:
    cKDTree = None  # type: ignore

# Natural stellar spectral palette (O/B blue-white, A white, F/G ivory, K amber)
SPECTRAL_PALETTE = np.array(
    [
        [204, 226, 255],
        [255, 255, 255],
        [255, 244, 218],
        [255, 215, 166],
    ],
    dtype=np.float32,
)
SPECTRAL_WEIGHTS = np.array([0.20, 0.38, 0.27, 0.15], dtype=np.float64)

MAX_DETECT_DIM = 840
MAX_PROCESS_DIM = 512
MIN_PROCESS_DIM = 96
COCO_PERSON_CLASS = 15
DEEPLAB_WEIGHTS_FILE = "deeplabv3_resnet101_coco-586e9e4e.pth"
ONNX_SEG_MODEL_FILE = "lraspp_mobilenet_v3_large.onnx"
ONNX_SEG_INPUT_SIZE = 352
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_CASCADE_CACHE: dict[str, Any] = {}
_SEG_LOCK = threading.Lock()
_SEG_BUNDLE: tuple[Any, Any, Any] | None = None
_SEG_UNAVAILABLE = False
_ONNX_LOCK = threading.Lock()
_ONNX_INFER_LOCK = threading.Lock()
_ONNX_NET: Any | None = None
_ONNX_UNAVAILABLE = False


# ---------------------------------------------------------------------------
# Pure-NumPy / Pillow primitives with optional OpenCV acceleration
# ---------------------------------------------------------------------------


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian blur to a 2D float32 array using OpenCV or separable NumPy."""
    arr_f = np.ascontiguousarray(arr, dtype=np.float32)
    if sigma < 0.3:
        return arr_f
    if cv2 is not None:
        return cv2.GaussianBlur(arr_f, (0, 0), sigmaX=sigma).astype(np.float32)

    r = max(1, int(np.ceil(2.5 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / np.float32(sigma)) ** 2)
    k /= k.sum()

    h, w = arr_f.shape
    pad_y = np.pad(arr_f, ((r, r), (0, 0)), mode="edge")
    out_y = np.zeros_like(arr_f, dtype=np.float32)
    for idx, w_k in enumerate(k):
        out_y += w_k * pad_y[idx : idx + h, :]

    pad_x = np.pad(out_y, ((0, 0), (r, r)), mode="edge")
    out = np.zeros_like(arr_f, dtype=np.float32)
    for idx, w_k in enumerate(k):
        out += w_k * pad_x[:, idx : idx + w]
    return out


def _sobel_mag(arr: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude on a 2D float32 array."""
    arr_f = np.ascontiguousarray(arr, dtype=np.float32)
    if cv2 is not None:
        gx = cv2.Sobel(arr_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(arr_f, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy).astype(np.float32)

    p = np.pad(arr_f, ((1, 1), (1, 1)), mode="edge")
    h, w = arr_f.shape
    gx = (
        -p[:h, :w]
        + p[:h, 2 : w + 2]
        - 2.0 * p[1 : h + 1, :w]
        + 2.0 * p[1 : h + 1, 2 : w + 2]
        - p[2 : h + 2, :w]
        + p[2 : h + 2, 2 : w + 2]
    )
    gy = (
        -p[:h, :w]
        - 2.0 * p[:h, 1 : w + 1]
        - p[:h, 2 : w + 2]
        + p[2 : h + 2, :w]
        + 2.0 * p[2 : h + 2, 1 : w + 1]
        + p[2 : h + 2, 2 : w + 2]
    )
    return np.hypot(gx, gy).astype(np.float32)


def _bilateral_smooth(lum: np.ndarray) -> np.ndarray:
    """Edge-preserving luminance smoothing using OpenCV or vectorized NumPy."""
    lum_f = np.ascontiguousarray(lum, dtype=np.float32)
    if cv2 is not None:
        return cv2.bilateralFilter(lum_f, d=7, sigmaColor=0.07, sigmaSpace=7).astype(np.float32)

    r = 2
    h, w = lum_f.shape
    padded = np.pad(lum_f, ((r, r), (r, r)), mode="edge")
    num = np.zeros_like(lum_f, dtype=np.float32)
    den = np.zeros_like(lum_f, dtype=np.float32)
    inv_2s2 = np.float32(-0.5 / (0.075 ** 2))
    inv_2d2 = np.float32(-0.5 / (2.0 ** 2))

    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            spatial_w = np.float32(np.exp((dx * dx + dy * dy) * inv_2d2))
            nbr = padded[r + dy : r + dy + h, r + dx : r + dx + w]
            diff = nbr - lum_f
            weight = spatial_w * np.exp(diff * diff * inv_2s2)
            num += weight * nbr
            den += weight
    return (num / np.maximum(den, np.float32(1e-6))).astype(np.float32)


def _resize_array(arr: np.ndarray, nw: int, nh: int, downsample: bool = False) -> np.ndarray:
    """Resize a 2D or 3D float32 array cleanly via OpenCV or Pillow."""
    arr_f = np.ascontiguousarray(arr, dtype=np.float32)
    if cv2 is not None:
        interp = cv2.INTER_AREA if downsample else cv2.INTER_LINEAR
        return cv2.resize(arr_f, (nw, nh), interpolation=interp).astype(np.float32)

    u8 = np.clip(arr_f * 255.0, 0, 255).astype(np.uint8)
    mode = "RGB" if arr_f.ndim == 3 else "L"
    resample = Image.Resampling.BILINEAR if not downsample else Image.Resampling.LANCZOS
    resized = Image.fromarray(u8, mode=mode).resize((nw, nh), resample)
    return (np.asarray(resized, dtype=np.float32) / np.float32(255.0)).astype(np.float32)


def _enhance_contrast(lum_norm: np.ndarray) -> np.ndarray:
    """Apply gentle adaptive contrast enhancement via CLAHE or Pillow equalize."""
    lum_u8 = np.clip(lum_norm * 255.0, 0, 255).astype(np.uint8)
    if cv2 is not None:
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        enh = clahe.apply(lum_u8).astype(np.float32) / np.float32(255.0)
    else:
        enh = np.asarray(ImageOps.equalize(Image.fromarray(lum_u8, mode="L")), dtype=np.float32) / np.float32(255.0)
    return np.clip(np.float32(0.74) * lum_norm + np.float32(0.26) * enh, 0.0, 1.0).astype(np.float32)


def _skin_mask_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return boolean mask of skin-toned pixels using perceptual YCbCr thresholds."""
    r = rgb[..., 0] * np.float32(255.0)
    g = rgb[..., 1] * np.float32(255.0)
    b = rgb[..., 2] * np.float32(255.0)
    cb = np.float32(128.0) - np.float32(0.168736) * r - np.float32(0.331264) * g + np.float32(0.5) * b
    cr = np.float32(128.0) + np.float32(0.5) * r - np.float32(0.418688) * g - np.float32(0.081312) * b
    return (cr >= 132.0) & (cr <= 178.0) & (cb >= 75.0) & (cb <= 132.0)


def _connected_component_boxes(binary: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Return (x, y, w, h, area) bounding stats for True components in a 2D boolean mask."""
    if cv2 is not None:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
        return [
            (int(stats[idx, 0]), int(stats[idx, 1]), int(stats[idx, 2]), int(stats[idx, 3]), int(stats[idx, 4]))
            for idx in range(1, num_labels)
        ]

    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(binary)
    boxes: list[tuple[int, int, int, int, int]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        min_x = max_x = sx
        min_y = max_y = sy
        area = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            if cx < min_x:
                min_x = cx
            elif cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            elif cy > max_y:
                max_y = cy
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        boxes.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area))
    return boxes


# ---------------------------------------------------------------------------
# Optional DeepLabV3 / Haar Cascade loaders
# ---------------------------------------------------------------------------


def _get_cascade(filename: str) -> Any | None:
    """Load and cache an OpenCV Haar cascade classifier safely."""
    if cv2 is None:
        return None
    if filename in _CASCADE_CACHE:
        return _CASCADE_CACHE[filename]

    candidate_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "cascades")]
    data_mod = getattr(cv2, "data", None)
    cv2_casc_dir = getattr(data_mod, "haarcascades", None) if data_mod is not None else None
    if cv2_casc_dir:
        candidate_dirs.append(cv2_casc_dir)

    for casc_dir in candidate_dirs:
        path = os.path.join(casc_dir, filename)
        if not os.path.exists(path):
            continue
        try:
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                _CASCADE_CACHE[filename] = cascade
                return cascade
        except Exception:
            continue

    _CASCADE_CACHE[filename] = None
    return None


def _get_segmentation_bundle() -> tuple[Any, Any, Any] | None:
    """Lazily load cached DeepLabV3 COCO segmentation model when PyTorch is installed."""
    global _SEG_BUNDLE, _SEG_UNAVAILABLE
    if _SEG_UNAVAILABLE:
        return None
    if _SEG_BUNDLE is not None:
        return _SEG_BUNDLE

    with _SEG_LOCK:
        if _SEG_UNAVAILABLE:
            return None
        if _SEG_BUNDLE is not None:
            return _SEG_BUNDLE
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
            _SEG_UNAVAILABLE = True
            return None
        try:
            import torch
            from torchvision.models.segmentation import (
                DeepLabV3_ResNet101_Weights,
                deeplabv3_resnet101,
            )

            ckpt = os.path.join(torch.hub.get_dir(), "checkpoints", DEEPLAB_WEIGHTS_FILE)
            if not os.path.exists(ckpt):
                _SEG_UNAVAILABLE = True
                return None

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            weights = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
            model = deeplabv3_resnet101(weights=weights, weights_backbone=None).to(device).eval()
            preprocess = weights.transforms()
            _SEG_BUNDLE = (model, preprocess, device)
            return _SEG_BUNDLE
        except Exception:
            _SEG_UNAVAILABLE = True
            return None


def _get_onnx_seg_net() -> Any | None:
    """Lazily load bundled LRASPP MobileNetV3 COCO ONNX model via OpenCV DNN."""
    global _ONNX_NET, _ONNX_UNAVAILABLE
    if cv2 is None or not hasattr(cv2, "dnn"):
        return None
    if _ONNX_UNAVAILABLE:
        return None
    if _ONNX_NET is not None:
        return _ONNX_NET

    with _ONNX_LOCK:
        if _ONNX_UNAVAILABLE:
            return None
        if _ONNX_NET is not None:
            return _ONNX_NET
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "models", ONNX_SEG_MODEL_FILE
        )
        if not os.path.exists(model_path):
            _ONNX_UNAVAILABLE = True
            return None
        try:
            net = cv2.dnn.readNetFromONNX(model_path)
            _ONNX_NET = net
            return _ONNX_NET
        except Exception:
            _ONNX_UNAVAILABLE = True
            return None


def warm_background_remover() -> bool:
    """Pre-load the local PyTorch DeepLabV3 or bundled ONNX COCO segmentation model."""
    return (_get_segmentation_bundle() is not None) or (_get_onnx_seg_net() is not None)


# ---------------------------------------------------------------------------
# Star sampling & relaxation
# ---------------------------------------------------------------------------


def _sample_spectral_colors(
    rng: np.random.Generator,
    count: int,
    warmth_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Return realistic stellar RGB colors of shape (count, 3) uint8."""
    if warmth_bias is None:
        idx = rng.choice(len(SPECTRAL_PALETTE), size=count, p=SPECTRAL_WEIGHTS)
        return SPECTRAL_PALETTE[idx].astype(np.uint8)

    base_pos = 1.45 + 0.95 * np.clip(warmth_bias, -1.0, 1.0)
    jitter = rng.normal(0.0, 0.55, size=count)
    idx = np.clip(np.rint(base_pos + jitter), 0, len(SPECTRAL_PALETTE) - 1).astype(np.int64)
    return SPECTRAL_PALETTE[idx].astype(np.uint8)


def _bilinear_sample(grid: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinearly sample a 2D (H, W) or 3D (H, W, C) float array at continuous coordinates."""
    h, w = grid.shape[:2]
    x_clipped = np.clip(xs, 0.0, float(w - 1))
    y_clipped = np.clip(ys, 0.0, float(h - 1))

    x0 = np.floor(x_clipped).astype(np.int32)
    y0 = np.floor(y_clipped).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    dx = x_clipped - x0
    dy = y_clipped - y0
    if grid.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]

    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]

    top = v00 * (1.0 - dx) + v10 * dx
    bottom = v01 * (1.0 - dx) + v11 * dx
    return top * (1.0 - dy) + bottom * dy


def _relax_star_positions(
    coords: np.ndarray,
    local_density: np.ndarray,
    aspect: float,
    iterations: int = 4,
) -> np.ndarray:
    """Apply fast density-adaptive spatial repulsion via cKDTree or pure-NumPy grid hash."""
    count = len(coords)
    if count < 4:
        return coords

    pts = np.empty((count, 2), dtype=np.float64)
    pts[:, 0] = coords[:, 0] * aspect
    pts[:, 1] = coords[:, 1]

    base_spacing = 0.78 * np.sqrt(aspect / float(count))
    local_r = base_spacing / np.sqrt(np.clip(local_density, 0.18, 12.0))
    search_cap = float(np.percentile(local_r, 95)) * 1.18
    max_step = 0.44 * base_spacing

    if cKDTree is not None:
        for _ in range(iterations):
            tree = cKDTree(pts)
            pairs = tree.query_pairs(r=search_cap, output_type="ndarray")
            if len(pairs) == 0:
                break

            i = pairs[:, 0]
            j = pairs[:, 1]
            diff = pts[i] - pts[j]
            dist = np.hypot(diff[:, 0], diff[:, 1])
            target = 0.5 * (local_r[i] + local_r[j])

            mask = (dist > 1e-9) & (dist < target)
            if not np.any(mask):
                break

            i = i[mask]
            j = j[mask]
            diff = diff[mask]
            dist = dist[mask]
            overlap = (target[mask] - dist) * 0.38
            push = (diff / dist[:, None]) * np.minimum(overlap, max_step)[:, None]

            delta = np.zeros_like(pts)
            np.add.at(delta, i, push)
            np.add.at(delta, j, -push)

            disp_mag = np.hypot(delta[:, 0], delta[:, 1])
            over = disp_mag > max_step
            if np.any(over):
                delta[over] *= (max_step / disp_mag[over])[:, None]

            pts += delta
            pts[:, 0] = np.clip(pts[:, 0], 0.0, aspect)
            pts[:, 1] = np.clip(pts[:, 1], 0.0, 1.0)
    else:
        cell = max(search_cap, 1e-4)
        cols = max(1, int(np.ceil(aspect / cell)) + 2)
        shifts = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5))
        for it in range(iterations):
            sx, sy = shifts[it % 4]
            gx = np.floor(pts[:, 0] / cell + sx).astype(np.int64) + 1
            gy = np.floor(pts[:, 1] / cell + sy).astype(np.int64) + 1
            cid = gy * cols + gx
            order = np.argsort(cid, kind="mergesort")
            cid_sorted = cid[order]

            delta = np.zeros_like(pts)
            for offset in (1, 2, 3):
                if len(order) <= offset:
                    break
                same = cid_sorted[:-offset] == cid_sorted[offset:]
                if not np.any(same):
                    continue
                i = order[:-offset][same]
                j = order[offset:][same]
                diff = pts[i] - pts[j]
                dist = np.hypot(diff[:, 0], diff[:, 1])
                target = 0.5 * (local_r[i] + local_r[j])
                mask = (dist > 1e-9) & (dist < target)
                if not np.any(mask):
                    continue
                overlap = (target[mask] - dist[mask]) * 0.38
                push = (diff[mask] / dist[mask, None]) * np.minimum(overlap, max_step)[:, None]
                np.add.at(delta, i[mask], push)
                np.add.at(delta, j[mask], -push)

            disp_mag = np.hypot(delta[:, 0], delta[:, 1])
            over = disp_mag > max_step
            if np.any(over):
                delta[over] *= (max_step / disp_mag[over])[:, None]

            pts += delta
            pts[:, 0] = np.clip(pts[:, 0], 0.0, aspect)
            pts[:, 1] = np.clip(pts[:, 1], 0.0, 1.0)

    out = np.empty_like(coords)
    out[:, 0] = pts[:, 0] / aspect
    out[:, 1] = pts[:, 1]
    return out


def _pack_star_payload(
    x: np.ndarray,
    y: np.ndarray,
    size: np.ndarray,
    alpha: np.ndarray,
    star_rgb: np.ndarray,
    img_rgb: np.ndarray,
    is_bg: np.ndarray,
    twinkle_speed: np.ndarray,
    twinkle_phase: np.ndarray,
) -> dict[str, Any]:
    """Pack star attribute arrays into compact rounded JSON-serializable lists."""
    return {
        "x": np.round(x, 4).tolist(),
        "y": np.round(y, 4).tolist(),
        "size": np.round(size, 2).tolist(),
        "alpha": np.round(alpha, 3).tolist(),
        "star_r": star_rgb[:, 0].astype(np.int32).tolist(),
        "star_g": star_rgb[:, 1].astype(np.int32).tolist(),
        "star_b": star_rgb[:, 2].astype(np.int32).tolist(),
        "img_r": img_rgb[:, 0].astype(np.int32).tolist(),
        "img_g": img_rgb[:, 1].astype(np.int32).tolist(),
        "img_b": img_rgb[:, 2].astype(np.int32).tolist(),
        "is_bg": is_bg.astype(np.int32).tolist(),
        "twinkle_speed": np.round(twinkle_speed, 2).tolist(),
        "twinkle_phase": np.round(twinkle_phase, 2).tolist(),
    }


def generate_initial_sky(star_count: int = 10000, seed: int | None = None) -> dict[str, Any]:
    """Generate a rich initial night sky starfield with a subtle Milky Way band."""
    count = int(np.clip(star_count, 500, 18000))
    rng = np.random.default_rng(seed)

    milky_count = int(count * 0.34)
    guide_count = int(count * 0.06)
    field_count = count - milky_count - guide_count

    mx = rng.random(milky_count)
    center_y = 0.84 - 0.68 * mx + 0.05 * np.sin(mx * np.pi * 2.0)
    my = center_y + rng.normal(0.0, 0.125, size=milky_count)
    my = np.where((my < 0.0) | (my > 1.0), rng.random(milky_count), my)
    m_size = 0.55 + (rng.random(milky_count) ** 2.4) * 1.15
    m_alpha = 0.25 + (rng.random(milky_count) ** 1.4) * 0.60

    fx = rng.random(field_count)
    fy = rng.random(field_count)
    f_size = 0.65 + (rng.random(field_count) ** 2.2) * 1.55
    f_alpha = 0.30 + (rng.random(field_count) ** 1.2) * 0.68

    gx = 0.04 + 0.92 * rng.random(guide_count)
    gy = 0.04 + 0.92 * rng.random(guide_count)
    g_size = 1.95 + (rng.random(guide_count) ** 1.6) * 1.65
    g_alpha = 0.80 + 0.20 * rng.random(guide_count)

    x = np.concatenate([mx, fx, gx])
    y = np.concatenate([my, fy, gy])
    size = np.concatenate([m_size, f_size, g_size])
    alpha = np.concatenate([m_alpha, f_alpha, g_alpha])

    perm = rng.permutation(count)
    x = x[perm]
    y = y[perm]
    size = size[perm]
    alpha = alpha[perm]

    star_rgb = _sample_spectral_colors(rng, count)
    is_bg = np.ones(count, dtype=np.int32)
    twinkle_speed = rng.uniform(0.7, 3.2, size=count)
    twinkle_phase = rng.uniform(0.0, 2.0 * np.pi, size=count)

    return {
        "count": count,
        "moon": {
            "x": 0.82,
            "y": 0.19,
            "radius_ratio": 0.075,
        },
        "stars": _pack_star_payload(
            x=x,
            y=y,
            size=size,
            alpha=alpha,
            star_rgb=star_rgb,
            img_rgb=star_rgb,
            is_bg=is_bg,
            twinkle_speed=twinkle_speed,
            twinkle_phase=twinkle_phase,
        ),
    }


# ---------------------------------------------------------------------------
# Stage 1: Image decode & background removal
# ---------------------------------------------------------------------------


def _decode_image_arrays(image_bytes: bytes) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Decode uploaded bytes into normalized RGB float32 and alpha mask scaled up to MAX_DETECT_DIM."""
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as raw:
            img = ImageOps.exif_transpose(raw)
            img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Unsupported or corrupted image file.") from exc

    orig_w, orig_h = img.size
    if orig_w < 1 or orig_h < 1:
        raise ValueError("Invalid image dimensions.")

    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        black_bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        composited = Image.alpha_composite(black_bg, rgba)
        rgb_img = composited.convert("RGB")
        alpha_arr = np.asarray(rgba.getchannel("A"), dtype=np.float32) / np.float32(255.0)
    else:
        rgb_img = img.convert("RGB")
        alpha_arr = None

    max_dim = max(orig_w, orig_h)
    if max_dim > MAX_DETECT_DIM:
        scale = MAX_DETECT_DIM / float(max_dim)
    elif max_dim < MIN_PROCESS_DIM:
        scale = MIN_PROCESS_DIM / float(max_dim)
    else:
        scale = 1.0

    work_w = max(8, int(round(orig_w * scale)))
    work_h = max(8, int(round(orig_h * scale)))

    if (work_w, work_h) != rgb_img.size:
        rgb_img = rgb_img.resize((work_w, work_h), Image.Resampling.LANCZOS)
        if alpha_arr is not None:
            alpha_img = Image.fromarray((alpha_arr * 255.0).astype(np.uint8), mode="L")
            alpha_img = alpha_img.resize((work_w, work_h), Image.Resampling.BILINEAR)
            alpha_arr = np.asarray(alpha_img, dtype=np.float32) / np.float32(255.0)

    rgb = np.asarray(rgb_img, dtype=np.float32) / np.float32(255.0)
    if alpha_arr is None:
        alpha_arr = np.ones((work_h, work_w), dtype=np.float32)

    return rgb, alpha_arr, orig_w, orig_h


def _finalize_coco_mask(
    person_prob: np.ndarray,
    fg_prob: np.ndarray,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, bool] | None:
    """Convert raw COCO person/foreground probabilities into a feathered [0, 1] alpha mask."""
    person_area = float((person_prob > 0.45).mean())
    if person_area >= 0.015 and float(person_prob.max()) > 0.65:
        raw_mask = person_prob
        is_person = True
    else:
        fg_area = float((fg_prob > 0.45).mean())
        if fg_area < 0.015 or fg_area > 0.90 or float(fg_prob.max()) <= 0.72:
            return None
        raw_mask = fg_prob
        is_person = False

    resized = _resize_array(raw_mask.astype(np.float32), target_w, target_h, downsample=False)
    clean_mask = np.clip((resized - np.float32(0.30)) / np.float32(0.50), 0.0, 1.0).astype(np.float32)
    clean_mask = _gaussian_blur(clean_mask, 1.8)
    return clean_mask, is_person


def _predict_deeplab_mask(rgb: np.ndarray) -> tuple[np.ndarray, bool] | None:
    """Segment the primary person or foreground COCO object using cached PyTorch DeepLabV3."""
    bundle = _get_segmentation_bundle()
    if bundle is None:
        return None

    model, preprocess, device = bundle
    h, w = rgb.shape[:2]
    pil_img = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

    import torch

    inp = preprocess(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(inp)["out"][0]
        probs = torch.softmax(logits, dim=0)
        person_prob = probs[COCO_PERSON_CLASS].detach().cpu().numpy()
        fg_prob = (1.0 - probs[0]).detach().cpu().numpy()

    return _finalize_coco_mask(person_prob, fg_prob, w, h)


def _predict_onnx_seg_mask(rgb: np.ndarray) -> tuple[np.ndarray, bool] | None:
    """Segment the primary person or COCO object via bundled LRASPP ONNX inside cv2.dnn."""
    net = _get_onnx_seg_net()
    if net is None:
        return None

    h, w = rgb.shape[:2]
    s = ONNX_SEG_INPUT_SIZE
    scale = float(s) / float(max(h, w))
    rw = max(8, int(round(w * scale)))
    rh = max(8, int(round(h * scale)))
    resized = _resize_array(rgb, rw, rh, downsample=(max(h, w) > s))

    canvas = np.empty((s, s, 3), dtype=np.float32)
    canvas[:] = _IMAGENET_MEAN
    px0 = (s - rw) // 2
    py0 = (s - rh) // 2
    canvas[py0 : py0 + rh, px0 : px0 + rw] = resized

    norm = (canvas - _IMAGENET_MEAN) / _IMAGENET_STD
    blob = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

    try:
        with _ONNX_INFER_LOCK:
            net.setInput(blob)
            logits = net.forward()[0]
    except Exception:
        return None

    logits_crop = logits[:, py0 : py0 + rh, px0 : px0 + rw]
    logits_s = logits_crop - logits_crop.max(axis=0, keepdims=True)
    exp_l = np.exp(logits_s)
    probs = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), np.float32(1e-6))
    person_prob = probs[COCO_PERSON_CLASS].astype(np.float32)
    fg_prob = (np.float32(1.0) - probs[0]).astype(np.float32)
    return _finalize_coco_mask(person_prob, fg_prob, w, h)


def _grabcut_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Fast OpenCV GrabCut fallback when cv2 is installed."""
    if cv2 is None:
        return None
    h, w = rgb.shape[:2]
    bgr_u8 = cv2.cvtColor((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    scale = min(1.0, 150.0 / float(max(h, w)))
    sw = max(24, int(round(w * scale)))
    sh = max(24, int(round(h * scale)))
    small = cv2.resize(bgr_u8, (sw, sh), interpolation=cv2.INTER_AREA)

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    pad_y = max(3, sh // 24)
    pad_x = max(3, sw // 24)
    gc_mask[:pad_y, :] = cv2.GC_BGD
    gc_mask[:, :pad_x] = cv2.GC_BGD
    gc_mask[:, -pad_x:] = cv2.GC_BGD

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_all = np.vstack(
        [
            lab[: max(3, sh // 16), :, :].reshape(-1, 3),
            lab[:, : max(3, sw // 16), :].reshape(-1, 3),
            lab[:, -max(3, sw // 16) :, :].reshape(-1, 3),
        ]
    )
    step = max(1, len(border_all) // 40)
    b_pts = border_all[::step][:40]
    lab_flat = lab.reshape(-1, 3)
    dist2 = ((lab_flat[:, None, :] - b_pts[None, :, :]) ** 2).sum(axis=2)
    min_b = np.sqrt(dist2.min(axis=1)).reshape(sh, sw)

    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    skin = (
        (ycrcb[..., 1] >= 132)
        & (ycrcb[..., 1] <= 178)
        & (ycrcb[..., 2] >= 75)
        & (ycrcb[..., 2] <= 132)
    )
    cbox = np.zeros((sh, sw), dtype=bool)
    cbox[int(0.08 * sh) : int(0.94 * sh), int(0.10 * sw) : int(0.90 * sw)] = True

    gc_mask[min_b < 9.0] = cv2.GC_BGD
    gc_mask[cbox & ((min_b > 20.0) | skin)] = cv2.GC_PR_FGD
    gc_mask[cbox & skin & (min_b > 12.0)] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None

    fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    fg_cov = float(fg_small.mean())
    if fg_cov < 0.04 or fg_cov > 0.88:
        return None

    fg_full = _resize_array(_gaussian_blur(fg_small, 1.8), w, h, downsample=False)
    return fg_full.astype(np.float32)


def _np_foreground_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Pure NumPy/Pillow border-flood foreground segmentation for serverless environments."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 140.0 / float(max(h, w)))
    sw = max(24, int(round(w * scale)))
    sh = max(24, int(round(h * scale)))
    s = _resize_array(rgb, sw, sh, downsample=True)

    lum = 0.299 * s[..., 0] + 0.587 * s[..., 1] + 0.114 * s[..., 2]
    rg = (s[..., 0] - s[..., 1]) * 1.4
    yb = (0.5 * (s[..., 0] + s[..., 1]) - s[..., 2]) * 1.4
    feat = np.stack([lum, rg, yb], axis=-1)

    border = np.vstack(
        [
            feat[: max(2, sh // 16), :, :].reshape(-1, 3),
            feat[:, : max(2, sw // 16), :].reshape(-1, 3),
            feat[:, -max(2, sw // 16) :, :].reshape(-1, 3),
        ]
    )
    step = max(1, len(border) // 40)
    b_pts = border[::step][:40]
    flat = feat.reshape(-1, 3)
    dist = np.sqrt(((flat[:, None, :] - b_pts[None, :, :]) ** 2).sum(axis=2).min(axis=1)).reshape(sh, sw)

    skin = _skin_mask_rgb(s) & (dist > 0.14)
    bg_cand = (dist < 0.24) & (~skin)
    bg_cand[:2, :] = True
    bg_cand[:, :2] = True
    bg_cand[:, -2:] = True

    visited = np.zeros((sh, sw), dtype=bool)
    visited[0, :] = bg_cand[0, :]
    visited[:, 0] = bg_cand[:, 0]
    visited[:, -1] = bg_cand[:, -1]
    # Also seed outer sky/border-matching patches in upper 40%
    upper_bg = (dist < 0.15) & (~skin)
    upper_bg[int(0.42 * sh) :, :] = False
    visited |= upper_bg

    for _ in range(max(sh, sw)):
        nbr = visited.copy()
        nbr[1:, :] |= visited[:-1, :]
        nbr[:-1, :] |= visited[1:, :]
        nbr[:, 1:] |= visited[:, :-1]
        nbr[:, :-1] |= visited[:, 1:]
        nxt = nbr & bg_cand
        if np.array_equal(nxt, visited):
            break
        visited = nxt

    fg_small = (~visited).astype(np.float32)
    fg_cov = float(fg_small.mean())
    if fg_cov < 0.04 or fg_cov > 0.90:
        return None

    fg_blurred = _gaussian_blur(fg_small, 1.5)
    return _resize_array(fg_blurred, w, h, downsample=False)


def _remove_background_first(
    rgb: np.ndarray,
    alpha_mask: np.ndarray,
    focus_mode: str,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Step 1: Strip image background onto pure black before detecting faces or weaving stars."""
    if focus_mode == "full":
        return rgb, alpha_mask, False, False

    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    border_lum = float(
        np.mean(np.concatenate([lum[:4, :].ravel(), lum[:, :4].ravel(), lum[:, -4:].ravel()]))
    )
    if border_lum < 0.08:
        return rgb, alpha_mask, False, False

    seg_res = _predict_deeplab_mask(rgb)
    if seg_res is None:
        seg_res = _predict_onnx_seg_mask(rgb)
    if seg_res is not None:
        fg_mask, is_person = seg_res
        return (rgb * fg_mask[..., None]).astype(np.float32), (alpha_mask * fg_mask).astype(np.float32), True, is_person

    gc_mask = _grabcut_mask(rgb)
    if gc_mask is not None:
        return (rgb * gc_mask[..., None]).astype(np.float32), (alpha_mask * gc_mask).astype(np.float32), True, False

    np_mask = _np_foreground_mask(rgb)
    if np_mask is not None:
        return (rgb * np_mask[..., None]).astype(np.float32), (alpha_mask * np_mask).astype(np.float32), True, False

    return rgb, alpha_mask, False, False


# ---------------------------------------------------------------------------
# Stage 2: Face / Head / Subject extraction on background-removed foreground
# ---------------------------------------------------------------------------


def _nms_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Suppress strongly overlapping face rectangles, keeping the larger box."""
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in ordered:
        bx, by, bw, bh = box
        overlaps = False
        for kx, ky, kw, kh in kept:
            ix0 = max(bx, kx)
            iy0 = max(by, ky)
            ix1 = min(bx + bw, kx + kw)
            iy1 = min(by + bh, ky + kh)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                smaller = float(min(bw * bh, kw * kh))
                if inter / max(smaller, 1.0) > 0.35:
                    overlaps = True
                    break
        if not overlaps:
            kept.append(box)
    return kept


def _rotate_gray_with_matrix(gray: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grayscale image around its center and return (rotated, inverse_2x3_matrix)."""
    h, w = gray.shape[:2]
    center = (w * 0.5, h * 0.5)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    inv_mat = cv2.invertAffineTransform(mat)
    return rotated, inv_mat


def _map_rotated_box(
    box: tuple[int, int, int, int],
    inv_mat: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """Map an axis-aligned box from rotated space back to clamped upright coordinates."""
    bx, by, bw, bh = box
    corners = np.array(
        [[bx, by, 1.0], [bx + bw, by, 1.0], [bx, by + bh, 1.0], [bx + bw, by + bh, 1.0]],
        dtype=np.float64,
    )
    mapped = corners @ inv_mat.T
    x0 = int(max(0, np.floor(mapped[:, 0].min())))
    y0 = int(max(0, np.floor(mapped[:, 1].min())))
    x1 = int(min(img_w, np.ceil(mapped[:, 0].max())))
    y1 = int(min(img_h, np.ceil(mapped[:, 1].max())))
    return (x0, y0, max(8, x1 - x0), max(8, y1 - y0))


def _detect_faces(rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect human faces when OpenCV Haar cascades are available."""
    if cv2 is None:
        return []

    h, w = rgb.shape[:2]
    det_scale = min(1.0, 560.0 / float(max(h, w)))
    dw = max(32, int(round(w * det_scale)))
    dh = max(32, int(round(h * det_scale)))

    gray_full = cv2.cvtColor((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray_full, (dw, dh), interpolation=cv2.INTER_AREA) if det_scale < 1.0 else gray_full

    min_dim = min(dh, dw)
    min_face = max(24, int(round(min_dim * 0.055)))
    if min_face >= min_dim:
        return []

    clahe_gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    gamma_gray = np.clip((gray.astype(np.float32) / 255.0) ** 0.55 * 255.0, 0, 255).astype(np.uint8)

    raw_boxes: list[tuple[int, int, int, int]] = []
    alt2 = _get_cascade("haarcascade_frontalface_alt2.xml")
    if alt2 is not None:
        for candidate_gray in (gray, clahe_gray, gamma_gray):
            found = alt2.detectMultiScale(
                candidate_gray, scaleFactor=1.06, minNeighbors=4, minSize=(min_face, min_face)
            )
            if len(found) > 0:
                raw_boxes.extend((int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in found)
                break

    if not raw_boxes:
        default_fc = _get_cascade("haarcascade_frontalface_default.xml")
        if default_fc is not None:
            found_def = default_fc.detectMultiScale(
                clahe_gray, scaleFactor=1.06, minNeighbors=5, minSize=(min_face, min_face)
            )
            if len(found_def) > 0:
                raw_boxes.extend((int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in found_def)

    if not raw_boxes:
        prof_fc = _get_cascade("haarcascade_profileface.xml")
        if prof_fc is not None:
            for g_src, is_flip in ((clahe_gray, False), (cv2.flip(clahe_gray, 1), True)):
                found_p = prof_fc.detectMultiScale(
                    g_src, scaleFactor=1.06, minNeighbors=4, minSize=(min_face, min_face)
                )
                for (x, y, bw, bh) in found_p:
                    rx = int(dw - x - bw) if is_flip else int(x)
                    raw_boxes.append((rx, int(y), int(bw), int(bh)))

    if alt2 is not None and len(raw_boxes) <= 1:
        # Also sweep angled heads so leaning partners in couple portraits are not missed
        rot_angles = (-26.0, -14.0, 14.0, 26.0) if not raw_boxes else (-24.0, 24.0)
        rot_neighbors = 4 if not raw_boxes else 5
        for angle in rot_angles:
            rot_g, inv_mat = _rotate_gray_with_matrix(clahe_gray, angle)
            found_r = alt2.detectMultiScale(
                rot_g, scaleFactor=1.07, minNeighbors=rot_neighbors, minSize=(min_face, min_face)
            )
            for (x, y, bw, bh) in found_r:
                raw_boxes.append(_map_rotated_box((int(x), int(y), int(bw), int(bh)), inv_mat, dw, dh))

    if not raw_boxes:
        return []

    inv_scale_x = float(w) / float(dw)
    inv_scale_y = float(h) / float(dh)
    scaled_boxes = [
        (
            int(round(bx * inv_scale_x)),
            int(round(by * inv_scale_y)),
            max(8, int(round(bw * inv_scale_x))),
            max(8, int(round(bh * inv_scale_y))),
        )
        for (bx, by, bw, bh) in raw_boxes
    ]
    deduped = _nms_boxes(scaled_boxes)
    max_w = max(b[2] for b in deduped)
    return [b for b in deduped if b[2] >= 0.35 * max_w]


def _extract_face_portrait_region(
    rgb_fg: np.ndarray,
    alpha_fg: np.ndarray,
    faces: list[tuple[int, int, int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Crop tightly around detected faces and mask softly with alpha_fg."""
    h, w = rgb_fg.shape[:2]
    face_mask = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]

    x_min, y_min, x_max, y_max = w, h, 0, 0
    for fx, fy, fw, fh in faces:
        cx = fx + 0.50 * fw
        cy = fy + 0.49 * fh
        rx = 0.60 * fw
        ry = 0.72 * fh

        x_min = min(x_min, int(max(0, np.floor(cx - rx * 1.15))))
        x_max = max(x_max, int(min(w, np.ceil(cx + rx * 1.15))))
        y_min = min(y_min, int(max(0, np.floor(cy - ry * 1.15))))
        y_max = max(y_max, int(min(h, np.ceil(cy + ry * 1.15))))

        dist = np.hypot((xx - cx) / max(rx, 1.0), (yy - cy) / max(ry, 1.0))
        m = np.clip((1.0 - dist) / (1.0 - 0.62), 0.0, 1.0).astype(np.float32)
        m = m * m * (np.float32(3.0) - np.float32(2.0) * m)
        face_mask = np.maximum(face_mask, m)

    x_max = max(x_min + 8, x_max)
    y_max = max(y_min + 8, y_max)

    crop_box = [
        round(x_min / float(w), 4),
        round(y_min / float(h), 4),
        round((x_max - x_min) / float(w), 4),
        round((y_max - y_min) / float(h), 4),
    ]
    return (
        rgb_fg[y_min:y_max, x_min:x_max],
        alpha_fg[y_min:y_max, x_min:x_max],
        face_mask[y_min:y_max, x_min:x_max],
        crop_box,
    )


def _extract_head_fallback_from_fg(
    rgb_fg: np.ndarray,
    alpha_fg: np.ndarray,
    is_person: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], bool] | None:
    """Crop upper half only for tall full-body standing persons when Haar is empty; keep portraits/couples intact."""
    if is_person:
        h, w = rgb_fg.shape[:2]
        ys, xs = np.where(alpha_fg > 0.25)
        if len(xs) >= 16 and len(ys) >= 16:
            fx0, fx1 = int(xs.min()), int(xs.max())
            fy0, fy1 = int(ys.min()), int(ys.max())
            fg_w = fx1 - fx0
            fg_h = fy1 - fy0
            if fg_h > int(round(0.78 * h)) and fg_w < int(round(0.65 * fg_h)) and fg_h > 40:
                head_bottom = fy0 + int(round(fg_h * 0.48))
                _, head_xs = np.where(alpha_fg[fy0:head_bottom, fx0:fx1] > 0.25)
                if len(head_xs) > 16:
                    x_min = max(0, fx0 + int(head_xs.min()) - 8)
                    x_max = min(w, fx0 + int(head_xs.max()) + 8)
                    y_min = max(0, fy0 - 8)
                    y_max = min(h, head_bottom)
                    crop_box = [
                        round(x_min / float(w), 4),
                        round(y_min / float(h), 4),
                        round((x_max - x_min) / float(w), 4),
                        round((y_max - y_min) / float(h), 4),
                    ]
                    mask = np.ones((y_max - y_min, x_max - x_min), dtype=np.float32)
                    fade_h = max(8, int(round((y_max - y_min) * 0.22)))
                    mask[-fade_h:, :] *= np.linspace(1.0, 0.0, fade_h, dtype=np.float32)[:, None]
                    return (
                        rgb_fg[y_min:y_max, x_min:x_max],
                        alpha_fg[y_min:y_max, x_min:x_max],
                        mask,
                        crop_box,
                        True,
                    )

    return _crop_tight_subject(rgb_fg, alpha_fg)


def _crop_tight_subject(
    rgb_fg: np.ndarray,
    alpha_fg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], bool] | None:
    """Crop tightly around the segmented foreground subject without background margins."""
    h, w = rgb_fg.shape[:2]
    ys, xs = np.where(alpha_fg > 0.20)
    if len(xs) < 16 or len(ys) < 16:
        return None
    pad_x = max(8, int(round((xs.max() - xs.min()) * 0.06)))
    pad_y = max(8, int(round((ys.max() - ys.min()) * 0.06)))
    x_min = max(0, int(xs.min()) - pad_x)
    x_max = min(w, int(xs.max()) + pad_x)
    y_min = max(0, int(ys.min()) - pad_y)
    y_max = min(h, int(ys.max()) + pad_y)
    crop_box = [
        round(x_min / float(w), 4),
        round(y_min / float(h), 4),
        round((x_max - x_min) / float(w), 4),
        round((y_max - y_min) / float(h), 4),
    ]
    return (
        rgb_fg[y_min:y_max, x_min:x_max],
        alpha_fg[y_min:y_max, x_min:x_max],
        np.ones((y_max - y_min, x_max - x_min), dtype=np.float32),
        crop_box,
        False,
    )


def _resize_working_arrays(
    rgb: np.ndarray,
    alpha_mask: np.ndarray,
    region_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize cropped image and masks cleanly to MAX_PROCESS_DIM for crisp sampling."""
    h, w = rgb.shape[:2]
    max_dim = max(h, w)
    if max_dim <= MAX_PROCESS_DIM and max_dim >= MIN_PROCESS_DIM:
        return rgb, alpha_mask, region_mask

    downsample = max_dim > MAX_PROCESS_DIM
    scale = (MAX_PROCESS_DIM / float(max_dim)) if downsample else (MIN_PROCESS_DIM / float(max_dim))
    nw = max(8, int(round(w * scale)))
    nh = max(8, int(round(h * scale)))

    return (
        _resize_array(rgb, nw, nh, downsample=downsample),
        _resize_array(alpha_mask, nw, nh, downsample=False),
        _resize_array(region_mask, nw, nh, downsample=False),
    )


# ---------------------------------------------------------------------------
# Density & salience map generation
# ---------------------------------------------------------------------------


def _compute_face_constellation_maps(
    rgb: np.ndarray,
    alpha_mask: np.ndarray,
    face_mask: np.ndarray,
    detail_boost: float,
    star_style: str,
    invert: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build photographic stipple or line-constellation density maps for human faces."""
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    if invert:
        lum = (np.float32(1.0) - lum).astype(np.float32)

    combined_mask = (face_mask * alpha_mask).astype(np.float32)
    lum_b = _bilateral_smooth(lum)
    valid = combined_mask > 0.30
    valid_vals = lum_b[valid] if np.any(valid) else lum_b.ravel()
    p2, p98 = (float(v) for v in np.percentile(valid_vals, [2.0, 98.0]))
    if p98 - p2 > 0.04:
        lum_n = np.clip((lum_b - np.float32(p2)) / np.float32(p98 - p2), 0.0, 1.0).astype(np.float32)
    else:
        lum_n = np.clip(lum_b, 0.0, 1.0).astype(np.float32)

    lum_photo = _enhance_contrast(lum_n)
    g_fine = _gaussian_blur(lum_photo, 0.85)
    g_broad = _gaussian_blur(lum_photo, 2.6)
    bright_catch = np.clip((g_fine - g_broad) / np.float32(0.11), 0.0, 1.0)
    hair_rim = np.clip((g_broad - g_fine) / np.float32(0.18), 0.0, 1.0) * (lum_photo < np.float32(0.28))

    if star_style == "constellation":
        valley = np.clip((g_broad - g_fine) / np.maximum(g_broad * np.float32(0.38), np.float32(0.045)), 0.0, 1.0)
        feature_lines = np.clip((np.tanh(valley * np.float32(1.8)) - np.float32(0.15)) / np.float32(0.85), 0.0, 1.0)
        line_w = np.float32(0.56 + 0.36 * detail_boost)
        skin_w = np.float32(0.24 - 0.16 * detail_boost)
        density = np.clip(
            line_w * (feature_lines ** np.float32(1.08))
            + np.float32(0.30) * bright_catch
            + skin_w * (lum_photo ** np.float32(1.15)),
            0.0,
            1.0,
        ) * combined_mask
        d_max = float(density.max())
        salience = (density / max(d_max, 1e-5)).astype(np.float32)
        return density.astype(np.float32), salience, feature_lines.astype(np.float32)

    gamma_val = np.float32(1.08 - 0.22 * detail_boost)
    density = np.clip(
        (lum_photo ** gamma_val)
        + np.float32(0.16 + 0.24 * detail_boost) * bright_catch
        + np.float32(0.14) * hair_rim,
        0.015,
        1.25,
    ) * combined_mask
    salience = np.clip(lum_photo + np.float32(0.25) * bright_catch, 0.0, 1.0).astype(np.float32)
    return density.astype(np.float32), salience, bright_catch.astype(np.float32)


def _compute_scene_maps(
    rgb: np.ndarray,
    alpha_mask: np.ndarray,
    detail_boost: float,
    soft_border: bool,
    invert: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build density and salience maps for general scenes or full background-removed subjects."""
    h, w = rgb.shape[:2]
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    if invert:
        lum = (np.float32(1.0) - lum).astype(np.float32)

    valid = alpha_mask > 0.05
    valid_vals = lum[valid] if np.any(valid) else lum.ravel()
    p1, p99 = (float(v) for v in np.percentile(valid_vals, [1.0, 99.0]))
    if p99 - p1 > 0.04:
        lum_norm = np.clip((lum - np.float32(p1)) / np.float32(p99 - p1), 0.0, 1.0).astype(np.float32)
    else:
        lum_norm = np.clip(lum, 0.0, 1.0).astype(np.float32)

    lum_enh = _enhance_contrast(lum_norm)
    blur_small = _gaussian_blur(lum_enh, 0.9)
    blur_mid = _gaussian_blur(lum_enh, 3.0)

    grad_raw = _sobel_mag(blur_small)
    grad_scale = float(np.percentile(grad_raw, 99.2))
    grad = (np.clip(grad_raw / max(grad_scale, 1e-5), 0.0, 1.0) ** 0.75).astype(np.float32)

    dog_bright = np.clip(blur_small - blur_mid, 0.0, 1.0)
    dog_dark = np.clip(blur_mid - blur_small, 0.0, 1.0)
    dog_b_scale = float(np.percentile(dog_bright, 99.0))
    dog_d_scale = float(np.percentile(dog_dark, 99.0))
    dog_bright = np.clip(dog_bright / max(dog_b_scale, 1e-5), 0.0, 1.0)
    dog_dark = np.clip(dog_dark / max(dog_d_scale, 1e-5), 0.0, 1.0)

    detail_map = np.clip(0.55 * grad + 0.28 * dog_bright + 0.17 * dog_dark, 0.0, 1.0).astype(np.float32)
    eff_detail = detail_boost * 0.55
    density = ((1.0 - eff_detail) * (lum_enh ** 1.05) + eff_detail * detail_map) * alpha_mask

    skin_soft = _gaussian_blur(_skin_mask_rgb(rgb).astype(np.float32), 4.5)
    density = density * (np.float32(1.0) + np.float32(0.65) * skin_soft)

    if soft_border:
        yy, xx = np.mgrid[0:h, 0:w]
        ny = (yy / max(float(h - 1), 1.0) - 0.5) / 0.5
        nx = (xx / max(float(w - 1), 1.0) - 0.5) / 0.5
        dist = np.hypot(nx, ny)
        vig = np.clip((1.06 - dist) / (1.06 - 0.84), 0.0, 1.0).astype(np.float32)
        vig = vig * vig * (np.float32(3.0) - np.float32(2.0) * vig)
        density = density * vig

    return density.astype(np.float32), lum_enh, grad


def transform_image_to_stars(
    image_bytes: bytes,
    star_count: int = 10000,
    detail_boost: float = 0.35,
    bg_fraction: float = 0.025,
    invert: bool = False,
    focus_mode: str = "auto",
    star_style: str = "auto",
    seed: int | None = None,
) -> dict[str, Any]:
    """First remove background, then isolate face/subject and weave `star_count` stars."""
    total_stars = int(np.clip(star_count, 500, 18000))
    detail_boost = float(np.clip(detail_boost, 0.0, 1.0))
    bg_fraction = float(np.clip(bg_fraction, 0.0, 0.25))
    rng = np.random.default_rng(seed)

    rgb_full, alpha_full, orig_w, orig_h = _decode_image_arrays(image_bytes)

    # Stage 1: Remove background first (unless user requested uncropped full scene)
    rgb_fg, alpha_fg, bg_removed, is_person = _remove_background_first(
        rgb_full, alpha_full, focus_mode
    )

    # Stage 2: Detect faces / focus region strictly on the background-removed image
    faces = _detect_faces(rgb_fg) if focus_mode in ("auto", "face") else []
    face_mode_active = len(faces) > 0 and focus_mode in ("auto", "face")

    if face_mode_active:
        rgb_crop, alpha_crop, mask_crop, crop_box = _extract_face_portrait_region(
            rgb_fg, alpha_fg, faces
        )
        rgb, alpha_mask, face_mask = _resize_working_arrays(rgb_crop, alpha_crop, mask_crop)
        density, salience, edge_ref = _compute_face_constellation_maps(
            rgb=rgb,
            alpha_mask=alpha_mask,
            face_mask=face_mask,
            detail_boost=detail_boost,
            star_style=star_style,
            invert=invert,
        )
    elif focus_mode in ("auto", "face") and bg_removed:
        fallback_res = _extract_head_fallback_from_fg(rgb_fg, alpha_fg, is_person)
        if fallback_res is not None:
            rgb_crop, alpha_crop, mask_crop, crop_box, is_head = fallback_res
            rgb, alpha_mask, region_mask = _resize_working_arrays(rgb_crop, alpha_crop, mask_crop)
            face_mode_active = is_head
            if is_head:
                density, salience, edge_ref = _compute_face_constellation_maps(
                    rgb=rgb,
                    alpha_mask=alpha_mask,
                    face_mask=region_mask,
                    detail_boost=detail_boost,
                    star_style=star_style,
                    invert=invert,
                )
            else:
                density, salience, edge_ref = _compute_scene_maps(
                    rgb=rgb,
                    alpha_mask=(alpha_mask * region_mask).astype(np.float32),
                    detail_boost=detail_boost,
                    soft_border=False,
                    invert=invert,
                )
        else:
            rgb, alpha_mask, _ = _resize_working_arrays(
                rgb_fg, alpha_fg, np.ones_like(alpha_fg, dtype=np.float32)
            )
            crop_box = [0.0, 0.0, 1.0, 1.0]
            density, salience, edge_ref = _compute_scene_maps(
                rgb=rgb,
                alpha_mask=alpha_mask,
                detail_boost=detail_boost,
                soft_border=False,
                invert=invert,
            )
    elif focus_mode == "subject" and bg_removed:
        subj_res = _crop_tight_subject(rgb_fg, alpha_fg)
        if subj_res is not None:
            rgb_crop, alpha_crop, mask_crop, crop_box, _ = subj_res
            rgb, alpha_mask, region_mask = _resize_working_arrays(rgb_crop, alpha_crop, mask_crop)
            density, salience, edge_ref = _compute_scene_maps(
                rgb=rgb,
                alpha_mask=(alpha_mask * region_mask).astype(np.float32),
                detail_boost=detail_boost,
                soft_border=False,
                invert=invert,
            )
        else:
            rgb, alpha_mask, _ = _resize_working_arrays(
                rgb_fg, alpha_fg, np.ones_like(alpha_fg, dtype=np.float32)
            )
            crop_box = [0.0, 0.0, 1.0, 1.0]
            density, salience, edge_ref = _compute_scene_maps(
                rgb=rgb,
                alpha_mask=alpha_mask,
                detail_boost=detail_boost,
                soft_border=False,
                invert=invert,
            )
    else:
        rgb, alpha_mask, _ = _resize_working_arrays(
            rgb_fg, alpha_fg, np.ones_like(alpha_fg, dtype=np.float32)
        )
        crop_box = [0.0, 0.0, 1.0, 1.0]
        density, salience, edge_ref = _compute_scene_maps(
            rgb=rgb,
            alpha_mask=alpha_mask,
            detail_boost=detail_boost,
            soft_border=(focus_mode != "full" and not bg_removed),
            invert=invert,
        )

    h, w = rgb.shape[:2]
    aspect = float(w) / float(h)

    if float(density.sum()) <= 1e-6:
        density = np.where(alpha_mask > 0.05, 1.0, 0.0).astype(np.float32)
        if float(density.sum()) <= 1e-6:
            density = np.ones((h, w), dtype=np.float32)

    bg_count = int(round(total_stars * bg_fraction))
    subject_count = total_stars - bg_count

    flat_density = density.ravel().astype(np.float64)
    prob = flat_density / flat_density.sum()
    pixel_perm = rng.permutation(len(prob))
    cdf = np.cumsum(prob[pixel_perm])
    cdf[-1] = 1.0

    u = (np.arange(subject_count, dtype=np.float64) + rng.random(subject_count)) / float(subject_count)
    sampled_pos = np.clip(np.searchsorted(cdf, u, side="right"), 0, len(prob) - 1)
    indices = pixel_perm[sampled_pos]

    py = (indices // w).astype(np.float64) + rng.uniform(-0.48, 0.48, size=subject_count)
    px = (indices % w).astype(np.float64) + rng.uniform(-0.48, 0.48, size=subject_count)
    px = np.clip(px, 0.0, float(w - 1))
    py = np.clip(py, 0.0, float(h - 1))

    norm_coords = np.column_stack([px / float(w - 1), py / float(h - 1)])
    rho_map = prob.reshape(h, w) * float(h * w)
    local_rho = _bilinear_sample(rho_map, px, py)

    relax_iters = 5 if total_stars >= 8000 else 6
    norm_coords = _relax_star_positions(norm_coords, local_rho, aspect=aspect, iterations=relax_iters)
    px_final = np.clip(norm_coords[:, 0] * float(w - 1), 0.0, float(w - 1))
    py_final = np.clip(norm_coords[:, 1] * float(h - 1), 0.0, float(h - 1))

    sampled_rgb = _bilinear_sample(rgb, px_final, py_final)
    sampled_sal = _bilinear_sample(salience, px_final, py_final)
    sampled_edge = _bilinear_sample(edge_ref, px_final, py_final)
    sampled_alpha = _bilinear_sample(alpha_mask, px_final, py_final)

    size_scale = 0.86 if total_stars >= 9000 else 1.0
    subj_size = (
        0.50
        + 0.72 * (sampled_sal ** 0.85)
        + 0.28 * sampled_edge
        + rng.uniform(-0.05, 0.11, size=subject_count)
    ) * size_scale
    bright_cutoff = float(np.percentile(sampled_sal, 99.0))
    sparkle_mask = sampled_sal >= max(bright_cutoff, 0.88)
    subj_size = np.where(sparkle_mask, subj_size * 1.24, subj_size)
    subj_size = np.clip(subj_size, 0.42, 2.20)

    if face_mode_active:
        subj_alpha = np.clip(
            (0.32 + 0.68 * (sampled_sal ** 0.72)) * sampled_alpha,
            0.28,
            1.0,
        )
    else:
        subj_alpha = np.clip(
            (0.28 + 0.72 * np.maximum(0.85 * sampled_sal, 0.60 * sampled_edge)) * sampled_alpha,
            0.22,
            1.0,
        )

    warmth = sampled_rgb[:, 0] - sampled_rgb[:, 2]
    subj_star_rgb = _sample_spectral_colors(rng, subject_count, warmth_bias=warmth)

    emissive_base = (1.0 - sampled_rgb) if invert else sampled_rgb
    max_channel = np.maximum(emissive_base.max(axis=1, keepdims=True), 1e-4)
    chroma = emissive_base / max_channel
    lifted = (0.18 + 0.82 * chroma) * 255.0
    subj_img_rgb = np.clip(np.rint(lifted), 0, 255).astype(np.uint8)

    if bg_count > 0:
        bg_x = rng.random(bg_count)
        bg_y = rng.random(bg_count)
        bg_size = 0.48 + (rng.random(bg_count) ** 2.4) * 0.95
        bg_alpha = 0.14 + (rng.random(bg_count) ** 1.4) * 0.30
        bg_rgb = _sample_spectral_colors(rng, bg_count)

        x = np.concatenate([norm_coords[:, 0], bg_x])
        y = np.concatenate([norm_coords[:, 1], bg_y])
        size = np.concatenate([subj_size, bg_size])
        alpha = np.concatenate([subj_alpha, bg_alpha])
        star_rgb = np.vstack([subj_star_rgb, bg_rgb])
        img_rgb = np.vstack([subj_img_rgb, bg_rgb])
        is_bg = np.concatenate(
            [np.zeros(subject_count, dtype=np.int32), np.ones(bg_count, dtype=np.int32)]
        )
    else:
        x = norm_coords[:, 0]
        y = norm_coords[:, 1]
        size = subj_size
        alpha = subj_alpha
        star_rgb = subj_star_rgb
        img_rgb = subj_img_rgb
        is_bg = np.zeros(subject_count, dtype=np.int32)

    twinkle_speed = rng.uniform(0.7, 3.0, size=total_stars)
    twinkle_phase = rng.uniform(0.0, 2.0 * np.pi, size=total_stars)

    return {
        "count": total_stars,
        "image_width": orig_w,
        "image_height": orig_h,
        "aspect": round(aspect, 4),
        "faces_detected": len(faces),
        "face_mode": face_mode_active,
        "bg_removed": bg_removed,
        "crop_box": crop_box,
        "stars": _pack_star_payload(
            x=x,
            y=y,
            size=size,
            alpha=alpha,
            star_rgb=star_rgb,
            img_rgb=img_rgb,
            is_bg=is_bg,
            twinkle_speed=twinkle_speed,
            twinkle_phase=twinkle_phase,
        ),
    }
