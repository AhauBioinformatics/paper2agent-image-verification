"""Pixel operations calibrated to the processed 1270 x 948 histone reference."""

import math

import numpy as np
from PIL import Image, ImageDraw

HEADER_H = 61
FOOTER_Y = 912
TSS_CENTERS = [250, 562, 700, 739, 775, 788, 923, 1017, 1043, 1065, 1241]


def track_bounds(k: int) -> tuple[int, int]:
    return HEADER_H + round(k * 851.0 / 16.0), HEADER_H + round((k + 1) * 851.0 / 16.0)


def compose_tracks(src: Image.Image, order: list[int]) -> Image.Image:
    w, h = src.size
    footer_h = h - FOOTER_Y
    tracks_h = sum(track_bounds(k)[1] - track_bounds(k)[0] for k in order)
    dst = Image.new("RGB", (w, HEADER_H + tracks_h + footer_h), (255, 255, 255))
    dst.paste(src.crop((0, 0, w, HEADER_H)), (0, 0))
    cur_y = HEADER_H
    for k in order:
        y0, y1 = track_bounds(k)
        dst.paste(src.crop((0, y0, w, y1)), (0, cur_y))
        cur_y += y1 - y0
    dst.paste(src.crop((0, FOOTER_Y, w, h)), (0, cur_y))
    return dst


def remove_tss_lines(src: Image.Image) -> Image.Image:
    arr = np.array(src.convert("RGB"), dtype=np.int16)
    out = arr.copy()
    h, w, _ = arr.shape
    ys = slice(55, min(h, 914))
    for cx in TSS_CENTERS:
        lx, rx = max(212, cx - 3), min(w - 1, cx + 4)
        for dx in range(-2, 4):
            x = cx + dx
            if 212 < x < w - 4:
                r, g, b = arr[ys, x, 0], arr[ys, x, 1], arr[ys, x, 2]
                mask = (b > 170) & ((b - r) > 25) & ((b - g) > 25)
                if np.any(mask):
                    out[ys, x][mask] = (arr[ys, lx][mask] + arr[ys, rx][mask]) // 2
    return Image.fromarray(out.astype(np.uint8), mode="RGB")


def wipe_left_labels(src: Image.Image) -> Image.Image:
    dst = src.copy()
    draw = ImageDraw.Draw(dst)
    draw.rectangle([0, 55, 180, dst.size[1] - 35], fill=(255, 255, 255))
    return dst


def recolor_viridis_like(src: Image.Image) -> Image.Image:
    arr = np.array(src.convert("RGB"), dtype=np.float32)
    h, _w, _ = arr.shape
    max_y = min(h - 36, 911)
    ys = np.arange(HEADER_H, max_y + 1)
    t = (ys - HEADER_H) / max(1.0, float(max_y - HEADER_H))
    vr = np.clip(68.0 + 185.0 * (t**2.2), 0, 255)[:, None]
    vg = np.clip(1.0 + 210.0 * t, 0, 255)[:, None]
    vb = np.clip(84.0 + 90.0 * np.sin(t * math.pi), 0, 255)[:, None]
    sub = arr[HEADER_H : max_y + 1, 211:, :]
    mask = (sub.max(axis=2) - sub.min(axis=2)) > 35.0
    sub[:, :, 0] = np.where(mask, vr, sub[:, :, 0])
    sub[:, :, 1] = np.where(mask, vg, sub[:, :, 1])
    sub[:, :, 2] = np.where(mask, vb, sub[:, :, 2])
    arr[HEADER_H : max_y + 1, 211:, :] = sub
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def make_unrelated_null_image(rng: np.random.Generator) -> Image.Image:
    bg = float(rng.integers(220, 256))
    grid = np.full((32, 32), bg, dtype=np.float32)
    yy, xx = np.mgrid[0:32, 0:32]
    mode = int(rng.integers(0, 3))
    if mode == 0:
        for _ in range(int(rng.integers(4, 16))):
            cx, cy = rng.uniform(0, 32), rng.uniform(0, 32)
            rx, ry = rng.uniform(1.5, 10.5), rng.uniform(1.5, 10.5)
            val = float(rng.integers(10, 200))
            mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            grid[mask] = val
    elif mode == 1:
        for _ in range(int(rng.integers(3, 11))):
            x1, y1 = int(rng.integers(0, 32)), int(rng.integers(0, 32))
            bw, bh = int(rng.integers(2, 16)), int(rng.integers(2, 16))
            grid[y1 : min(32, y1 + bh), x1 : min(32, x1 + bw)] = float(
                rng.integers(15, 200)
            )
    else:
        fx, fy = rng.uniform(0.2, 1.7), rng.uniform(0.2, 1.7)
        px, py = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
        grid = 128.0 + 100.0 * np.sin(xx * fx + px) * np.cos(yy * fy + py)
    return Image.fromarray(np.clip(grid, 0, 255).astype(np.uint8), mode="L")
