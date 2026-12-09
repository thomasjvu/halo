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

    def pixels(self, coords: list[tuple[int, int]], color: str) -> None:
        self.op_count += 1
        rgba = self._resolve(color)
        for x, y in coords:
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
