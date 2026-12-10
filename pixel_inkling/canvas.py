"""Deterministic, zero-antialiasing PixelCanvas DSL for crisp 32x32 and 64x64 pixel art.

Provides artist-friendly primitives (palette, rect, ellipse, polygon, line, triangle,
dither_rect, mirror_x, outline, pixel) that snap strictly to an integer RGBA pixel grid.
Executes model-generated scripts in a restricted sandbox (no imports, no I/O, no builtins escape).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _parse_hex(color: str) -> tuple[int, int, int, int]:
    c = str(color).strip().lstrip("#")
    if len(c) == 6:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), 255)
    if len(c) == 8:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), int(c[6:8], 16))
    raise ValueError(f"Invalid hex color: {color!r}")


_BAYER4 = np.array(
    [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ],
    dtype=np.float32,
) / 16.0

_LIGHT_DIRS: dict[str, tuple[float, float]] = {
    "tl": (-0.707, -0.707),
    "tr": (0.707, -0.707),
    "t": (0.0, -1.0),
    "l": (-1.0, 0.0),
    "r": (1.0, 0.0),
    "bl": (-0.707, 0.707),
    "br": (0.707, 0.707),
    "b": (0.0, 1.0),
}


def _ramp_color_index(t: float, n: int, x: int, y: int, dither: bool) -> int:
    if n <= 1:
        return 0
    u = max(0.0, min(1.0, float(t))) * (n - 1)
    i0 = min(n - 1, int(math.floor(u)))
    i1 = min(n - 1, i0 + 1)
    frac = u - i0
    if dither and i0 != i1:
        return i1 if frac > float(_BAYER4[y & 3, x & 3]) else i0
    return i1 if frac >= 0.5 else i0


class PixelCanvas:
    """Integer-grid RGBA pixel art canvas with zero anti-aliasing."""

    def __init__(self, width: int = 32, height: int = 32, bg: str | None = None) -> None:
        if width < 8 or width > 128 or height < 8 or height > 128:
            raise ValueError(f"Canvas size must be in [8, 128], got {width}x{height}")
        self.width = int(width)
        self.height = int(height)
        self.palette: dict[str, tuple[int, int, int, int]] = {"transparent": (0, 0, 0, 0)}
        bg_rgba = _parse_hex(bg) if bg else (0, 0, 0, 0)
        self._img = Image.new("RGBA", (self.width, self.height), bg_rgba)
        self._draw = ImageDraw.Draw(self._img, "RGBA")
        self.op_count = 0

    def _resolve(self, color: str) -> tuple[int, int, int, int]:
        if color in self.palette:
            return self.palette[color]
        return _parse_hex(color)

    def set_palette(self, colors: dict[str, str]) -> None:
        for name, hex_str in colors.items():
            self.palette[str(name)] = _parse_hex(hex_str)

    def fill_bg(self, color: str) -> None:
        self.op_count += 1
        rgba = self._resolve(color)
        self._draw.rectangle([0, 0, self.width - 1, self.height - 1], fill=rgba)

    def gradient_v(self, y0: int, y1: int, colors: list[str], dither: bool = True) -> None:
        """Draw a horizontal banded/dithered vertical sky or ground gradient."""
        self.op_count += 1
        if not colors:
            return
        y0_c = max(0, min(self.height - 1, int(y0)))
        y1_c = max(y0_c, min(self.height - 1, int(y1)))
        span = max(1, y1_c - y0_c)
        n = len(colors)
        rgbas = [self._resolve(c) for c in colors]
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        for y in range(y0_c, y1_c + 1):
            t = (y - y0_c) / span * (n - 1) if n > 1 else 0.0
            i0 = min(n - 1, int(math.floor(t)))
            i1 = min(n - 1, i0 + 1)
            frac = t - i0
            for x in range(self.width):
                if dither and i0 != i1 and frac > 0.25 and frac < 0.75 and ((x + y) % 2 == 0):
                    arr[y, x] = rgbas[i1]
                elif frac >= 0.5:
                    arr[y, x] = rgbas[i1]
                else:
                    arr[y, x] = rgbas[i0]
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def pixel(self, x: int, y: int, color: str) -> None:
        self.op_count += 1
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < self.width and 0 <= yi < self.height:
            self._img.putpixel((xi, yi), self._resolve(color))

    def pixels(self, coords: list[Any], color: str | None = None) -> None:
        self.op_count += 1
        default_rgba = self._resolve(color) if color is not None else None
        for item in coords:
            if len(item) >= 3:
                x, y, col = item[0], item[1], item[2]
                rgba = self._resolve(col)
            else:
                x, y = item[0], item[1]
                if default_rgba is None:
                    raise ValueError("pixels() requires either color arg or (x, y, color) tuples")
                rgba = default_rgba
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < self.width and 0 <= yi < self.height:
                self._img.putpixel((xi, yi), rgba)

    def rect(self, x: int, y: int, w: int, h: int, color: str, outline: str | None = None) -> None:
        self.op_count += 1
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = x0 + max(1, int(round(w))) - 1, y0 + max(1, int(round(h))) - 1
        self._draw.rectangle(
            [x0, y0, x1, y1],
            fill=self._resolve(color),
            outline=self._resolve(outline) if outline else None,
        )

    def dither_rect(self, x: int, y: int, w: int, h: int, color1: str, color2: str) -> None:
        """Checkerboard pixel-art dither fill inside a rectangle."""
        self.op_count += 1
        c1, c2 = self._resolve(color1), self._resolve(color2)
        x0, y0 = int(round(x)), int(round(y))
        for yy in range(max(0, y0), min(self.height, y0 + int(round(h)))):
            for xx in range(max(0, x0), min(self.width, x0 + int(round(w)))):
                self._img.putpixel((xx, yy), c1 if (xx + yy) % 2 == 0 else c2)

    def ellipse(self, x: int, y: int, w: int, h: int, color: str, outline: str | None = None) -> None:
        self.op_count += 1
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = x0 + max(1, int(round(w))) - 1, y0 + max(1, int(round(h))) - 1
        self._draw.ellipse(
            [x0, y0, x1, y1],
            fill=self._resolve(color),
            outline=self._resolve(outline) if outline else None,
        )

    def circle(self, cx: int, cy: int, r: int, color: str, outline: str | None = None) -> None:
        rr = max(0, int(round(r)))
        self.ellipse(int(round(cx)) - rr, int(round(cy)) - rr, 2 * rr + 1, 2 * rr + 1, color, outline=outline)

    def line(self, x0: int, y0: int, x1: int, y1: int, color: str, width: int = 1) -> None:
        self.op_count += 1
        self._draw.line(
            [(int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1)))],
            fill=self._resolve(color),
            width=max(1, int(round(width))),
        )

    def poly(self, points: list[tuple[int, int]], color: str, outline: str | None = None) -> None:
        self.op_count += 1
        pts = [(int(round(x)), int(round(y))) for x, y in points]
        if len(pts) >= 3:
            self._draw.polygon(
                pts,
                fill=self._resolve(color),
                outline=self._resolve(outline) if outline else None,
            )

    def mirror_x(self) -> None:
        """Mirror the left half of the canvas onto the right half for crisp symmetrical sprites."""
        self.op_count += 1
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        mid = self.width // 2
        for x in range(mid):
            arr[:, self.width - 1 - x] = arr[:, x]
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def auto_outline(self, color: str = "#181425") -> None:
        """Add a crisp 1-pixel 4-connected outline around all opaque pixels."""
        self.op_count += 1
        outline_rgba = self._resolve(color)
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        opaque = arr[:, :, 3] > 0
        dilated = np.zeros_like(opaque)
        dilated[1:, :] |= opaque[:-1, :]
        dilated[:-1, :] |= opaque[1:, :]
        dilated[:, 1:] |= opaque[:, :-1]
        dilated[:, :-1] |= opaque[:, 1:]
        border = dilated & ~opaque
        arr[border] = outline_rgba
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def sel_out(self, darkness: float = 0.42, hue_shift: bool = True) -> None:
        """Selective colored outline: tints each 1px border pixel to a darker, hue-shifted shade of its neighbor."""
        self.op_count += 1
        dark = max(0.15, min(0.75, float(darkness)))
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        opaque = arr[:, :, 3] >= 200
        h, w = opaque.shape
        out = arr.copy()
        for y in range(h):
            for x in range(w):
                if opaque[y, x]:
                    continue
                nbrs = []
                if y > 0 and opaque[y - 1, x]:
                    nbrs.append(arr[y - 1, x])
                if y + 1 < h and opaque[y + 1, x]:
                    nbrs.append(arr[y + 1, x])
                if x > 0 and opaque[y, x - 1]:
                    nbrs.append(arr[y, x - 1])
                if x + 1 < w and opaque[y, x + 1]:
                    nbrs.append(arr[y, x + 1])
                if not nbrs:
                    continue
                mr = sum(int(p[0]) for p in nbrs) / len(nbrs)
                mg = sum(int(p[1]) for p in nbrs) / len(nbrs)
                mb = sum(int(p[2]) for p in nbrs) / len(nbrs)
                r = int(max(12, min(255, mr * dark * (0.90 if hue_shift else 1.0))))
                g = int(max(10, min(255, mg * dark * (0.92 if hue_shift else 1.0))))
                b = int(max(18, min(255, mb * dark * (1.12 if hue_shift else 1.0) + (10 if hue_shift else 0))))
                out[y, x] = (r, g, b, 255)
        self._img = Image.fromarray(out, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def bayer_gradient_v(self, y0: int, y1: int, colors: list[str]) -> None:
        """Draw a smooth 4x4 Bayer ordered-dithered vertical gradient (ideal for skies, water, and walls)."""
        self.op_count += 1
        if not colors:
            return
        y0_c = max(0, min(self.height - 1, int(round(y0))))
        y1_c = max(y0_c, min(self.height - 1, int(round(y1))))
        span = max(1, y1_c - y0_c)
        rgbas = [self._resolve(col) for col in colors]
        n = len(rgbas)
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        for y in range(y0_c, y1_c + 1):
            t = (y - y0_c) / span
            for x in range(self.width):
                arr[y, x] = rgbas[_ramp_color_index(t, n, x, y, dither=True)]
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def shaded_ellipse(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        ramp: list[str],
        light: str = "tl",
        dither: bool = False,
    ) -> None:
        """Draw a cel-shaded pixel-art ellipse along a dark->light color ramp."""
        self.op_count += 1
        if not ramp:
            return
        rgbas = [self._resolve(col) for col in ramp]
        n = len(rgbas)
        lx, ly = _LIGHT_DIRS.get(str(light).lower(), _LIGHT_DIRS["tl"])
        x0, y0 = int(round(x)), int(round(y))
        ww, hh = max(1, int(round(w))), max(1, int(round(h)))
        cx = x0 + (ww - 1) / 2.0
        cy = y0 + (hh - 1) / 2.0
        rx = max(0.5, ww / 2.0)
        ry = max(0.5, hh / 2.0)
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        for yy in range(max(0, y0), min(self.height, y0 + hh)):
            ny = (yy - cy) / ry
            for xx in range(max(0, x0), min(self.width, x0 + ww)):
                nx = (xx - cx) / rx
                r2 = nx * nx + ny * ny
                if r2 > 1.0:
                    continue
                nz = math.sqrt(max(0.0, 1.0 - r2))
                dot = nx * lx + ny * ly
                t = 0.45 + 0.42 * dot + 0.18 * nz
                arr[yy, xx] = rgbas[_ramp_color_index(t, n, xx, yy, dither=dither)]
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def shaded_circle(
        self,
        cx: int,
        cy: int,
        r: int,
        ramp: list[str],
        light: str = "tl",
        dither: bool = False,
    ) -> None:
        rr = max(0, int(round(r)))
        self.shaded_ellipse(int(round(cx)) - rr, int(round(cy)) - rr, 2 * rr + 1, 2 * rr + 1, ramp, light=light, dither=dither)

    def shaded_rect(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        ramp: list[str],
        light: str = "tl",
        bevel: bool = True,
    ) -> None:
        """Draw a cel-shaded beveled pixel-art rectangle (stone, armor, wood, buildings)."""
        self.op_count += 1
        if not ramp:
            return
        rgbas = [self._resolve(col) for col in ramp]
        n = len(rgbas)
        lx, ly = _LIGHT_DIRS.get(str(light).lower(), _LIGHT_DIRS["tl"])
        x0, y0 = int(round(x)), int(round(y))
        ww, hh = max(1, int(round(w))), max(1, int(round(h)))
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        x1 = x0 + ww - 1
        y1 = y0 + hh - 1
        for yy in range(max(0, y0), min(self.height, y0 + hh)):
            ny = ((yy - y0) / max(1, hh - 1)) * 2.0 - 1.0
            for xx in range(max(0, x0), min(self.width, x0 + ww)):
                nx = ((xx - x0) / max(1, ww - 1)) * 2.0 - 1.0
                if bevel and ww >= 3 and hh >= 3:
                    if (yy == y0 and ly <= 0) or (xx == x0 and lx <= 0):
                        arr[yy, xx] = rgbas[-1]
                        continue
                    if (yy == y1 and ly <= 0) or (xx == x1 and lx <= 0):
                        arr[yy, xx] = rgbas[0]
                        continue
                t = 0.5 + 0.38 * (nx * lx + ny * ly)
                arr[yy, xx] = rgbas[_ramp_color_index(t, n, xx, yy, dither=False)]
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def shaded_poly(
        self,
        points: list[tuple[int, int]],
        ramp: list[str],
        light: str = "tl",
        dither: bool = False,
    ) -> None:
        """Draw a cel-shaded polygon along a dark->light color ramp."""
        self.op_count += 1
        pts = [(int(round(px)), int(round(py))) for px, py in points]
        if len(pts) < 3 or not ramp:
            return
        rgbas = [self._resolve(col) for col in ramp]
        n = len(rgbas)
        lx, ly = _LIGHT_DIRS.get(str(light).lower(), _LIGHT_DIRS["tl"])
        mask_img = Image.new("L", (self.width, self.height), 0)
        ImageDraw.Draw(mask_img).polygon(pts, fill=255)
        mask = np.asarray(mask_img, dtype=np.uint8) > 0
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        rx = max(1.0, (x_max - x_min) / 2.0)
        ry = max(1.0, (y_max - y_min) / 2.0)
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        for yy, xx in zip(ys.tolist(), xs.tolist()):
            nx = (xx - cx) / rx
            ny = (yy - cy) / ry
            t = 0.5 + 0.45 * (nx * lx + ny * ly)
            arr[yy, xx] = rgbas[_ramp_color_index(t, n, xx, yy, dither=dither)]
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def curve(self, points: list[tuple[int, int]], color: str, width: int = 1) -> None:
        """Draw a smooth Bezier pixel curve through 3+ control points (great for horns, tails, capes, branches)."""
        self.op_count += 1
        pts = [(float(px), float(py)) for px, py in points]
        if len(pts) < 2:
            return
        rgba = self._resolve(color)
        w_rad = max(0, int(round(width)) - 1)
        steps = max(16, int(sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)) * 2.5))

        def eval_bezier(ctrl: list[tuple[float, float]], t: float) -> tuple[float, float]:
            cur = ctrl
            while len(cur) > 1:
                cur = [
                    (cur[i][0] * (1.0 - t) + cur[i + 1][0] * t, cur[i][1] * (1.0 - t) + cur[i + 1][1] * t)
                    for i in range(len(cur) - 1)
                ]
            return cur[0]

        arr = np.asarray(self._img, dtype=np.uint8).copy()
        for s in range(steps + 1):
            px, py = eval_bezier(pts, s / steps)
            xi, yi = int(round(px)), int(round(py))
            if w_rad == 0:
                if 0 <= xi < self.width and 0 <= yi < self.height:
                    arr[yi, xi] = rgba
            else:
                r_hi = w_rad // 2
                r_lo = -(w_rad - r_hi)
                for dy in range(r_lo, r_hi + 1):
                    for dx in range(r_lo, r_hi + 1):
                        if dx * dx + dy * dy <= (w_rad * 0.6 + 0.5) ** 2:
                            xx, yy = xi + dx, yi + dy
                            if 0 <= xx < self.width and 0 <= yy < self.height:
                                arr[yy, xx] = rgba
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def cluster(
        self,
        cx: int,
        cy: int,
        rx: int,
        ry: int,
        ramp: list[str],
        seed: int = 0,
        light: str = "tl",
        blobs: int = 7,
    ) -> None:
        """Draw an organic multi-lobe pixel cluster (foliage canopy, clouds, fur tufts, smoke, rocks)."""
        self.op_count += 1
        if not ramp:
            return
        rgbas = [self._resolve(col) for col in ramp]
        n = len(rgbas)
        lx, ly = _LIGHT_DIRS.get(str(light).lower(), _LIGHT_DIRS["tl"])
        cx_f, cy_f = float(cx), float(cy)
        rx_f, ry_f = max(2.0, float(rx)), max(2.0, float(ry))
        nb = max(3, min(14, int(blobs)))

        # Deterministic pseudo-random lobe placement (golden-angle + hash jitter)
        lobes: list[tuple[float, float, float, float]] = [(cx_f, cy_f, rx_f * 0.72, ry_f * 0.72)]
        for i in range(nb):
            ang = (i * 2.399963) + (int(seed) * 1.17)
            h1 = math.sin((i + 1) * 12.9898 + int(seed) * 78.233) * 43758.5453
            frac = h1 - math.floor(h1)
            dist = 0.35 + 0.42 * frac
            bx = cx_f + math.cos(ang) * rx_f * dist
            by = cy_f + math.sin(ang) * ry_f * dist
            brx = rx_f * (0.36 + 0.22 * ((i * 37 + int(seed) * 13) % 10) / 10.0)
            bry = ry_f * (0.36 + 0.22 * ((i * 53 + int(seed) * 7) % 10) / 10.0)
            lobes.append((bx, by, max(1.5, brx), max(1.5, bry)))

        arr = np.asarray(self._img, dtype=np.uint8).copy()
        x0 = max(0, int(math.floor(cx_f - rx_f * 1.35)))
        x1 = min(self.width, int(math.ceil(cx_f + rx_f * 1.35)) + 1)
        y0 = max(0, int(math.floor(cy_f - ry_f * 1.35)))
        y1 = min(self.height, int(math.ceil(cy_f + ry_f * 1.35)) + 1)
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                best = None
                for bx, by, brx, bry in lobes:
                    nx = (xx - bx) / brx
                    ny = (yy - by) / bry
                    r2 = nx * nx + ny * ny
                    if r2 <= 1.0:
                        # Combine global cluster lighting with local lobe curvature for leafy/fluffy volume
                        gnx = (xx - cx_f) / rx_f
                        gny = (yy - cy_f) / ry_f
                        nz = math.sqrt(max(0.0, 1.0 - r2))
                        val = 0.44 + 0.30 * (gnx * lx + gny * ly) + 0.16 * (nx * lx + ny * ly) + 0.14 * nz
                        if best is None or val > best:
                            best = val
                if best is not None:
                    arr[yy, xx] = rgbas[_ramp_color_index(best, n, xx, yy, dither=False)]
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def glow(self, cx: int, cy: int, r: int, color: str, strength: float = 0.65) -> None:
        """Draw a soft Bayer-dithered pixel-art light halo (for lanterns, moons, torches, magic)."""
        self.op_count += 1
        rr = max(1, int(round(r)))
        gr, gg, gb, _ = self._resolve(color)
        st = max(0.1, min(1.0, float(strength)))
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        cx_i, cy_i = int(round(cx)), int(round(cy))
        for yy in range(max(0, cy_i - rr), min(self.height, cy_i + rr + 1)):
            dy = yy - cy_i
            for xx in range(max(0, cx_i - rr), min(self.width, cx_i + rr + 1)):
                dx = xx - cx_i
                d = math.hypot(dx, dy) / rr
                if d > 1.0:
                    continue
                falloff = (1.0 - d) ** 1.6 * st
                if falloff <= float(_BAYER4[yy & 3, xx & 3]):
                    continue
                pr, pg, pb, pa = arr[yy, xx]
                if pa == 0:
                    # Semi-transparent glow alpha (<200) so sel_out() never outlines soft light stipples!
                    arr[yy, xx] = (gr, gg, gb, int(max(90, min(185, round(190 * falloff + 70)))))
                else:
                    blend = min(0.85, falloff + 0.20)
                    arr[yy, xx] = (
                        int(min(255, pr * (1.0 - blend) + gr * blend)),
                        int(min(255, pg * (1.0 - blend) + gg * blend)),
                        int(min(255, pb * (1.0 - blend) + gb * blend)),
                        pa,
                    )
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def stamp(
        self,
        x: int,
        y: int,
        grid: list[str] | str,
        cmap: dict[str, str],
        scale: int = 1,
    ) -> None:
        """Stamp an ASCII pixel-art micro-sprite ('.' or ' ' = transparent) for expressive faces, eyes, weapons, icons."""
        self.op_count += 1
        rows = [ln for ln in grid.splitlines() if ln] if isinstance(grid, str) else list(grid)
        sc = max(1, min(4, int(round(scale))))
        resolved = {k: self._resolve(v) for k, v in cmap.items()}
        x0, y0 = int(round(x)), int(round(y))
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        for r_idx, row in enumerate(rows):
            for c_idx, ch in enumerate(row):
                if ch in (".", " ") or ch not in resolved:
                    continue
                rgba = resolved[ch]
                for sy in range(sc):
                    yy = y0 + r_idx * sc + sy
                    if not (0 <= yy < self.height):
                        continue
                    for sx in range(sc):
                        xx = x0 + c_idx * sc + sx
                        if 0 <= xx < self.width:
                            arr[yy, xx] = rgba
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def rim_light(self, color: str, side: str = "tl") -> None:
        """Add a crisp 1px interior rim highlight along the lit edge of opaque sprite pixels."""
        self.op_count += 1
        rgba = self._resolve(color)
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        opaque = arr[:, :, 3] > 0
        h, w = opaque.shape
        dx, dy = {"tl": (-1, -1), "tr": (1, -1), "t": (0, -1), "l": (-1, 0), "r": (1, 0)}.get(
            str(side).lower(), (-1, -1)
        )
        out = arr.copy()
        for y in range(h):
            for x in range(w):
                if not opaque[y, x]:
                    continue
                nx, ny = x + dx, y + dy
                check_x = (0 <= x + dx < w) and not opaque[y, x + dx] if dx != 0 else False
                check_y = (0 <= y + dy < h) and not opaque[y + dy, x] if dy != 0 else False
                if check_x or check_y or (0 <= nx < w and 0 <= ny < h and not opaque[ny, nx]):
                    out[y, x] = rgba
        self._img = Image.fromarray(out, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def drop_shadow(self, color: str = "#1a1428", dy: int = 1, rx_scale: float = 0.85, height: int = 4) -> None:
        """Draw a subtle elliptical contact shadow on transparent pixels beneath the sprite."""
        self.op_count += 1
        arr = np.asarray(self._img, dtype=np.uint8).copy()
        ys, xs = np.where(arr[:, :, 3] > 0)
        if len(xs) == 0:
            return
        rgba = self._resolve(color)
        cx = (int(xs.min()) + int(xs.max())) / 2.0
        rx = max(2.0, (int(xs.max()) - int(xs.min())) * 0.5 * float(rx_scale))
        cy = min(self.height - 2, int(ys.max()) + int(dy))
        ry = max(1.0, float(height) / 2.0)
        for yy in range(max(0, int(cy - ry - 1)), min(self.height, int(cy + ry + 2))):
            for xx in range(max(0, int(cx - rx - 1)), min(self.width, int(cx + rx + 2))):
                if arr[yy, xx, 3] > 0:
                    continue
                if ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0:
                    arr[yy, xx] = rgba
        self._img = Image.fromarray(arr, mode="RGBA")
        self._draw = ImageDraw.Draw(self._img, "RGBA")

    def compose_rpg_character(self, **kwargs: Any) -> list[str]:
        """Composite a 64x64 Universal LPC open-license 4-direction character layer onto this canvas."""
        from pixel_inkling.lpc_rig import compose_lpc_frame  # noqa: PLC0415

        self.op_count += 1
        direction = kwargs.pop("direction", getattr(self, "_direction", "down"))
        frame = kwargs.pop("frame", getattr(self, "_frame", 0))
        tile, used = compose_lpc_frame(direction=str(direction), frame=int(frame), **kwargs)
        if tile.size != (self.width, self.height):
            tile = tile.resize((self.width, self.height), resample=Image.Resampling.NEAREST)
        self._img.alpha_composite(tile)
        self._draw = ImageDraw.Draw(self._img, "RGBA")
        return used

    def to_image(self) -> Image.Image:
        return self._img.copy()

    def to_array(self) -> np.ndarray:
        return np.asarray(self._img, dtype=np.uint8)


@dataclass(frozen=True)
class CanvasExecResult:
    ok: bool
    image: Image.Image | None
    op_count: int
    error: str = ""


_SAFE_BUILTINS: dict[str, Any] = {
    "range": range,
    "len": len,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "enumerate": enumerate,
    "zip": zip,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "True": True,
    "False": False,
    "None": None,
}


def extract_python_code(text: str) -> str:
    """Extract Python code from ```python ... ``` or ``` ... ``` fenced block if present."""
    for marker in ("```python", "```py", "```"):
        if marker in text:
            after = text.split(marker, 1)[1]
            if "```" in after:
                return after.split("```", 1)[0].strip()
            return after.strip()
    return text.strip()


def execute_canvas_script(
    text: str,
    width: int = 32,
    height: int = 32,
    max_ops: int = 2000,
    extra_vars: dict[str, Any] | None = None,
) -> CanvasExecResult:
    """Execute a model-generated PixelCanvas drawing script in a restricted namespace."""
    code = extract_python_code(text)
    if not code:
        return CanvasExecResult(ok=False, image=None, op_count=0, error="Empty code")

    # Quick static guard against dangerous keywords/dunders.
    for forbidden in ("import ", "__", "open(", "eval(", "exec(", "compile(", "getattr(", "setattr("):
        if forbidden in code:
            return CanvasExecResult(ok=False, image=None, op_count=0, error=f"Forbidden token: {forbidden!r}")

    canvas = PixelCanvas(width=width, height=height)
    if extra_vars:
        if "direction" in extra_vars:
            canvas._direction = extra_vars["direction"]  # type: ignore[attr-defined]
        if "frame" in extra_vars:
            canvas._frame = extra_vars["frame"]  # type: ignore[attr-defined]
    env: dict[str, Any] = {
        "__builtins__": _SAFE_BUILTINS,
        "c": canvas,
        "canvas": canvas,
        "W": width,
        "H": height,
        "math": math,
    }
    if extra_vars:
        env.update(extra_vars)
    try:
        exec(compile(code, "<pixel_canvas>", "exec"), env, env)  # noqa: S102
    except Exception as exc:
        return CanvasExecResult(ok=False, image=None, op_count=canvas.op_count, error=f"{type(exc).__name__}: {exc}")

    if canvas.op_count == 0:
        return CanvasExecResult(ok=False, image=None, op_count=0, error="No drawing operations executed")
    if canvas.op_count > max_ops:
        return CanvasExecResult(ok=False, image=None, op_count=canvas.op_count, error=f"Exceeded max_ops ({max_ops})")

    return CanvasExecResult(ok=True, image=canvas.to_image(), op_count=canvas.op_count)
