"""
Synthesize spoof-attack samples (print + screen-replay) from public-domain
face portraits. Output PNGs/JPEGs that look like a phone-camera photo of a
printed sheet (print attack) or of a screen displaying a face (screen replay).

Inputs: /tmp/spoof_build/source_faces/*.jpg
Outputs: /tmp/spoof_build/spoof_attacks/{print,screen}/*.jpg

Each source face -> ~15 derived attack images (different transform combos).
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
SRC_DIR = _HERE / "source_faces"
OUT_DIR = _HERE / "spoof_attacks"


def _resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    scale = max_side / s
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _add_paper_texture(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Overlay a grainy paper-texture pattern."""
    h, w = img.shape[:2]
    noise = rng.gauss(128, 10) * np.ones_like(img, dtype=np.float32)
    grain = np.random.RandomState(rng.randint(0, 1 << 31)).normal(0, 8, img.shape).astype(np.float32)
    paper = np.clip(noise + grain, 0, 255)
    alpha = rng.uniform(0.05, 0.15)
    out = (img.astype(np.float32) * (1 - alpha) + paper * alpha).clip(0, 255).astype(np.uint8)
    return out


def _add_shadow_gradient(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Add a soft directional shadow as if a sheet of paper isn't lit evenly."""
    h, w = img.shape[:2]
    angle = rng.uniform(0, 2 * math.pi)
    cx, cy = w * (0.5 + 0.6 * math.cos(angle)), h * (0.5 + 0.6 * math.sin(angle))
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    g = 1 - (dist / dist.max()) * rng.uniform(0.25, 0.55)
    g = g[:, :, None]
    return (img.astype(np.float32) * g).clip(0, 255).astype(np.uint8)


def _perspective_warp(img: np.ndarray, rng: random.Random, *, strength: float) -> np.ndarray:
    """Slight perspective tilt as if a sheet is held at an angle to the camera."""
    h, w = img.shape[:2]
    s = strength
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32(
        [
            [w * s * rng.uniform(-1, 1), h * s * rng.uniform(-1, 1)],
            [w * (1 - s * rng.uniform(0, 1)), h * s * rng.uniform(-1, 1)],
            [w * (1 - s * rng.uniform(-1, 1)), h * (1 - s * rng.uniform(0, 1))],
            [w * s * rng.uniform(-1, 1), h * (1 - s * rng.uniform(-1, 1))],
        ]
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _jpeg_recompress(img: np.ndarray, quality: int) -> np.ndarray:
    """Round-trip through JPEG to introduce realistic encoding artifacts."""
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _add_moire(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Synthesize moire-like banding from re-photographing a screen."""
    h, w = img.shape[:2]
    freq_y = rng.uniform(0.6, 1.5)
    freq_x = rng.uniform(0.6, 1.5)
    angle = rng.uniform(-math.pi / 8, math.pi / 8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rot = xx * math.cos(angle) - yy * math.sin(angle)
    pattern = np.sin(rot * freq_y) * np.cos((xx + yy) * freq_x * 0.05)
    pattern = (pattern * 6).astype(np.float32)
    out = img.astype(np.float32) + pattern[:, :, None]
    return out.clip(0, 255).astype(np.uint8)


def _add_subpixel_grid(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Faint vertical RGB-stripe pattern, as from photographing an LCD."""
    h, w = img.shape[:2]
    stripe = np.zeros((h, w, 3), dtype=np.float32)
    stripe[:, 0::3, 2] = 6
    stripe[:, 1::3, 1] = 6
    stripe[:, 2::3, 0] = 6
    return (img.astype(np.float32) + stripe * rng.uniform(0.5, 1.0)).clip(0, 255).astype(np.uint8)


def _add_screen_glare(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Add a soft elliptical glare patch as from screen reflection."""
    h, w = img.shape[:2]
    overlay = img.copy()
    cx = int(rng.uniform(0.2, 0.8) * w)
    cy = int(rng.uniform(0.1, 0.5) * h)
    rx = int(rng.uniform(0.15, 0.4) * w)
    ry = int(rng.uniform(0.1, 0.3) * h)
    cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (255, 255, 255), -1)
    overlay = cv2.GaussianBlur(overlay, (51, 51), 30)
    alpha = rng.uniform(0.15, 0.35)
    return cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)


def _slight_blur(img: np.ndarray, rng: random.Random) -> np.ndarray:
    k = rng.choice([3, 5])
    return cv2.GaussianBlur(img, (k, k), 0)


def _desaturate(img: np.ndarray, rng: random.Random, *, amount: float) -> np.ndarray:
    """Reduce saturation slightly, as on a low-quality LCD."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 1 - amount * rng.uniform(0.7, 1.0)
    return cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def _print_attack(img: np.ndarray, rng: random.Random) -> np.ndarray:
    out = img.copy()
    out = _perspective_warp(out, rng, strength=rng.uniform(0.02, 0.08))
    out = _add_paper_texture(out, rng)
    out = _add_shadow_gradient(out, rng)
    if rng.random() < 0.6:
        out = _slight_blur(out, rng)
    out = _desaturate(out, rng, amount=rng.uniform(0.10, 0.25))
    quality = rng.choice([45, 55, 65, 70])
    out = _jpeg_recompress(out, quality)
    return out


def _screen_attack(img: np.ndarray, rng: random.Random) -> np.ndarray:
    out = img.copy()
    out = _perspective_warp(out, rng, strength=rng.uniform(0.01, 0.05))
    out = _add_subpixel_grid(out, rng)
    out = _add_moire(out, rng)
    if rng.random() < 0.7:
        out = _add_screen_glare(out, rng)
    if rng.random() < 0.4:
        out = _slight_blur(out, rng)
    quality = rng.choice([55, 65, 75, 80])
    out = _jpeg_recompress(out, quality)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "print").mkdir(exist_ok=True)
    (OUT_DIR / "screen").mkdir(exist_ok=True)

    sources = sorted(SRC_DIR.glob("*.jpg")) + sorted(SRC_DIR.glob("*.jpeg"))
    print(f"sources: {len(sources)}")
    if not sources:
        raise SystemExit("no source faces")

    # Deterministic: seed off the hash of source filenames so re-running
    # produces identical output (and identical sha256).
    seed_material = b"|".join(p.name.encode() for p in sources)
    seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
    rng = random.Random(seed)

    count = 0
    for src in sources:
        img = cv2.imread(str(src))
        if img is None:
            print(f"skip (cv2 cannot decode): {src}")
            continue
        # Resize to keep ZIP small. ~640px max side is plenty for face detect.
        img = _resize_max(img, 640)
        stem = src.stem
        # 7 print + 7 screen = 14 attacks per face.
        for i in range(7):
            attack = _print_attack(img, rng)
            out_path = OUT_DIR / "print" / f"{stem}_print_{i:02d}.jpg"
            cv2.imwrite(str(out_path), attack, [cv2.IMWRITE_JPEG_QUALITY, 88])
            count += 1
        for i in range(7):
            attack = _screen_attack(img, rng)
            out_path = OUT_DIR / "screen" / f"{stem}_screen_{i:02d}.jpg"
            cv2.imwrite(str(out_path), attack, [cv2.IMWRITE_JPEG_QUALITY, 88])
            count += 1

    print(f"wrote {count} attack samples")
    total_size = sum(p.stat().st_size for p in OUT_DIR.rglob("*.jpg"))
    print(f"total size: {total_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
