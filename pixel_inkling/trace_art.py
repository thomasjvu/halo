"""Turn a creature picture into a compact PixelCanvas program (layered polygons).

python -m pixel_inkling.trace_art picture.png --scale 2 > program.py
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _luma(color: np.ndarray) -> float:
    return float(color @ np.array([0.299, 0.587, 0.114]))


def _prepare(image: Image.Image, size: int, colors: int) -> tuple[np.ndarray, list[str], int]:
    """Quantize at high resolution, then shrink by majority vote so linework survives.

    Returns a size x size grid of palette indices (-1 is empty), the palette and the darkest index.
    """
    image = image.convert("RGBA")
    image = image.crop(image.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox())
    work = (size - 4) * 8
    scale = work / max(image.size)
    image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size * 8, size * 8))
    canvas.paste(image, ((size * 8 - image.width) // 2, (size * 8 - image.height) // 2))
    rgba = np.array(canvas)
    mask = rgba[..., 3] > 128
    pixels = rgba[mask][:, :3].astype(np.float32)
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    sample = pixels[:: max(1, len(pixels) // 40000)]
    _, _, centers = cv2.kmeans(sample, colors, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
    labels = np.argmin(((pixels[:, None] - centers[None]) ** 2).sum(-1), axis=1)
    index = np.full(mask.shape, -1, dtype=np.int16)
    index[mask] = labels
    dark = min(range(colors), key=lambda i: _luma(centers[i]))
    cells = index.reshape(size, 8, size, 8).transpose(0, 2, 1, 3).reshape(size, size, 64)
    votes = np.stack([(cells == i).sum(-1) for i in range(colors)], axis=-1)
    grid = np.where((cells >= 0).sum(-1) >= 28, votes.argmax(-1), -1).astype(np.int16)
    grid[(grid >= 0) & (votes[..., dark] >= 22)] = dark
    palette = ["#%02x%02x%02x" % tuple(int(round(v)) for v in c) for c in centers]
    return grid, palette, dark


def _shapes(region: np.ndarray, epsilon: float, min_area: int) -> list[tuple[int, list[tuple[int, int]]]]:
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for contour in contours:
        filled = np.zeros(region.shape, np.uint8)
        cv2.drawContours(filled, [contour], -1, 1, cv2.FILLED)
        area = int(filled.sum())
        if area < min_area:
            continue
        points = cv2.approxPolyDP(contour, epsilon, True)[:, 0]
        shapes.append((area, [(int(x), int(y)) for x, y in points]))
    return shapes


def _command(color: int, pts: list[tuple[int, int]], scale: int) -> str:
    key = chr(97 + color)
    pts = [(x * scale, y * scale) for x, y in pts]
    if len(pts) >= 3:
        return "c.poly([" + ",".join(f"({x},{y})" for x, y in pts) + f'],"{key}")'
    if len(pts) == 2:
        width = f",{scale}" if scale > 1 else ""
        return f'c.line({pts[0][0]},{pts[0][1]},{pts[1][0]},{pts[1][1]},"{key}"{width})'
    x, y = pts[0]
    return f'c.pixel({x},{y},"{key}")' if scale == 1 else f'c.rect({x},{y},{scale},{scale},"{key}")'


def _paint(canvas: Image.Image, color: int, pts: list[tuple[int, int]]) -> None:
    draw = ImageDraw.Draw(canvas)
    if len(pts) >= 3:
        draw.polygon(pts, fill=color)
    elif len(pts) == 2:
        draw.line(pts, fill=color)
    else:
        draw.point(pts, fill=color)


def trace(image: Image.Image, size: int = 64, scale: int = 1, colors: int = 12, max_chars: int = 7000) -> str:
    """Return a program of at most max_chars for a size*scale canvas.

    The silhouette is painted in the darkest color, then color regions from largest to
    smallest. A last pass repaints what ended up covered (eyes, mouths, thin lines).
    """
    grid, palette, dark = _prepare(image, size, colors)
    budget = max_chars - 24 * colors
    for epsilon, min_area in ((0.6, 3), (0.8, 4), (1.0, 5), (1.3, 7), (1.7, 10), (2.2, 16), (3.0, 28)):
        base = [(area, dark, pts) for area, pts in _shapes(grid >= 0, epsilon, min_area)]
        layers = [(area, color, pts) for color in range(colors) for area, pts in _shapes(grid == color, epsilon, min_area)]
        silhouette = max((area for area, _, _ in base), default=0)
        layers = [layer for layer in layers if not (layer[1] == dark and layer[0] > 0.5 * silhouette)]
        layers = base + sorted(layers, key=lambda layer: -layer[0])
        lines = [_command(color, pts, scale) for _, color, pts in layers]
        if sum(len(line) + 1 for line in lines) <= 0.8 * budget:
            break
    canvas = Image.new("L", (size, size), 255)
    for _, color, pts in layers:
        _paint(canvas, color, pts)
    painted = np.array(canvas)
    repairs = []
    for color in range(colors):
        wrong = (grid == color) & (painted != color)
        repairs += [(area, color, pts) for area, pts in _shapes(wrong, 0.5, 1)]
    length = sum(len(line) + 1 for line in lines)
    used = {color for _, color, _ in layers}
    for _, color, pts in sorted(repairs, key=lambda repair: -repair[0]):
        line = _command(color, pts, scale)
        if length + len(line) + 1 > budget:
            break
        lines.append(line)
        used.add(color)
        length += len(line) + 1
    colors_line = ",".join(f'"{chr(97 + i)}":"{palette[i]}"' for i in sorted(used))
    return "\n".join(["c.set_palette({" + colors_line + "})", *lines])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("picture")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--scale", type=int, default=1)
    args = parser.parse_args()
    print(trace(Image.open(args.picture), size=args.size, scale=args.scale))
