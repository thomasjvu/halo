"""Lossless PX1 pixel-art codec, palette quantizer, and PNG renderer.

Supports 16x16, 32x32, 64x64, and 128x128 RGBA sprites using a palette-first,
row-indexed Run-Length Encoded format with consecutive row-repeat compression:

    <pixel_art w="64" h="64">
    PALETTE
    .:00000000
    a:1b1b2f
    b:e43f5a
    GRID
    00:.64 x6
    06:.24 a16 .24
    </pixel_art>
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

# Up to 62 opaque palette symbols (a-z, A-Z, 0-9) + '.' for transparent.
PALETTE_SYMBOLS: str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
TRANSPARENT_SYMBOL: str = "."
MAX_OPAQUE_COLORS: int = len(PALETTE_SYMBOLS)

_TAG_RE = re.compile(
    r'<pixel_art\s+w="(\d+)"\s+h="(\d+)"\s*>(.*?)</pixel_art>',
    re.DOTALL,
)
_HEX_RE = re.compile(r"^[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")
_RUN_RE = re.compile(r"^([a-zA-Z0-9.])(\d*)$")
_ROW_PREFIX_RE = re.compile(r"^(\d+):(.*)$")
_REPEAT_RE = re.compile(r"^x(\d+)$")


@dataclass(frozen=True)
class PixelArtParseResult:
    """Result of parsing a PX1 block."""

    width: int
    height: int
    palette: dict[str, tuple[int, int, int, int]]
    grid: np.ndarray | None  # shape (H, W, 4) uint8 RGBA
    strict_valid: bool
    errors: list[str] = field(default_factory=list)
    row_width_matches: int = 0
    expected_rows: int = 0
    parsed_rows: int = 0
    unknown_symbols: int = 0


def _rgba_to_hex(rgba: tuple[int, int, int, int]) -> str:
    r, g, b, a = rgba
    if a == 255:
        return f"{r:02x}{g:02x}{b:02x}"
    return f"{r:02x}{g:02x}{b:02x}{a:02x}"


def _hex_to_rgba(hex_str: str) -> tuple[int, int, int, int]:
    hex_str = hex_str.strip().lstrip("#")
    if len(hex_str) == 6:
        return (
            int(hex_str[0:2], 16),
            int(hex_str[2:4], 16),
            int(hex_str[4:6], 16),
            255,
        )
    if len(hex_str) == 8:
        return (
            int(hex_str[0:2], 16),
            int(hex_str[2:4], 16),
            int(hex_str[4:6], 16),
            int(hex_str[6:8], 16),
        )
    raise ValueError(f"Invalid hex color: {hex_str!r}")


def quantize_sprite(
    image: Image.Image,
    target_size: int | None = None,
    max_colors: int = 32,
    alpha_threshold: int = 128,
) -> Image.Image:
    """Resize (nearest-neighbor) and palette-quantize an RGBA image for clean pixel art."""
    if max_colors < 1 or max_colors > MAX_OPAQUE_COLORS:
        raise ValueError(f"max_colors must be in [1, {MAX_OPAQUE_COLORS}], got {max_colors}")

    rgba = image.convert("RGBA")
    if target_size is not None and rgba.size != (target_size, target_size):
        rgba = rgba.resize((target_size, target_size), resample=Image.Resampling.NEAREST)

    arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha_mask = arr[:, :, 3] >= alpha_threshold
    arr[~alpha_mask] = (0, 0, 0, 0)
    arr[alpha_mask, 3] = 255

    opaque_pixels = arr[alpha_mask, :3]
    if opaque_pixels.size == 0:
        return Image.fromarray(arr, mode="RGBA")

    unique_rgb = np.unique(opaque_pixels.reshape(-1, 3), axis=0)
    if len(unique_rgb) <= max_colors:
        return Image.fromarray(arr, mode="RGBA")

    # Quantize only opaque pixels via PIL median-cut on a packed 1D strip.
    strip = Image.fromarray(opaque_pixels.reshape(1, -1, 3), mode="RGB")
    quantized_strip = strip.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized_rgb = np.asarray(quantized_strip.convert("RGB"), dtype=np.uint8).reshape(-1, 3)

    arr[alpha_mask, :3] = quantized_rgb
    return Image.fromarray(arr, mode="RGBA")


def encode_px1(
    image: Image.Image,
    max_colors: int = 32,
    alpha_threshold: int = 128,
) -> str:
    """Encode a PIL Image into canonical PX1 text format."""
    quantized = quantize_sprite(image, target_size=None, max_colors=max_colors, alpha_threshold=alpha_threshold)
    arr = np.asarray(quantized, dtype=np.uint8)
    height, width, _ = arr.shape

    # Collect opaque colors sorted by luminance (dark -> light) for artist-friendly ramps.
    opaque_mask = arr[:, :, 3] > 0
    has_transparent = bool(np.any(~opaque_mask))

    palette_lines: list[str] = []
    color_to_sym: dict[tuple[int, int, int, int], str] = {}

    if has_transparent:
        color_to_sym[(0, 0, 0, 0)] = TRANSPARENT_SYMBOL
        palette_lines.append(f"{TRANSPARENT_SYMBOL}:00000000")

    if np.any(opaque_mask):
        opaque_rgb = np.unique(arr[opaque_mask, :3].reshape(-1, 3), axis=0)
        # Sort by perceptual luminance then hue-like tie-breaker.
        luminance = 0.299 * opaque_rgb[:, 0] + 0.587 * opaque_rgb[:, 1] + 0.114 * opaque_rgb[:, 2]
        order = np.argsort(luminance, kind="stable")
        for idx, color_idx in enumerate(order):
            sym = PALETTE_SYMBOLS[idx]
            r, g, b = (int(opaque_rgb[color_idx, 0]), int(opaque_rgb[color_idx, 1]), int(opaque_rgb[color_idx, 2]))
            rgba = (r, g, b, 255)
            color_to_sym[rgba] = sym
            palette_lines.append(f"{sym}:{_rgba_to_hex(rgba)}")

    # Encode each row as space-separated RLE runs.
    encoded_rows: list[str] = []
    for y in range(height):
        runs: list[str] = []
        prev_sym: str | None = None
        run_len = 0
        for x in range(width):
            px = (int(arr[y, x, 0]), int(arr[y, x, 1]), int(arr[y, x, 2]), int(arr[y, x, 3]))
            sym = color_to_sym[(0, 0, 0, 0)] if px[3] == 0 else color_to_sym[px]
            if sym == prev_sym:
                run_len += 1
            else:
                if prev_sym is not None:
                    runs.append(prev_sym if run_len == 1 else f"{prev_sym}{run_len}")
                prev_sym = sym
                run_len = 1
        if prev_sym is not None:
            runs.append(prev_sym if run_len == 1 else f"{prev_sym}{run_len}")
        encoded_rows.append(" ".join(runs))

    # Compress consecutive identical rows with `xN`.
    row_digits = max(2, len(str(height - 1)))
    grid_lines: list[str] = []
    y = 0
    while y < height:
        row_str = encoded_rows[y]
        repeat = 1
        while y + repeat < height and encoded_rows[y + repeat] == row_str:
            repeat += 1
        prefix = f"{y:0{row_digits}d}:"
        if repeat > 1:
            grid_lines.append(f"{prefix}{row_str} x{repeat}")
        else:
            grid_lines.append(f"{prefix}{row_str}")
        y += repeat

    parts = [
        f'<pixel_art w="{width}" h="{height}">',
        "PALETTE",
        *palette_lines,
        "GRID",
        *grid_lines,
        "</pixel_art>",
    ]
    return "\n".join(parts)


def decode_px1(
    text: str,
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_colors: int | None = None,
    lenient_render: bool = True,
) -> PixelArtParseResult:
    """Decode a PX1 block from model output into an RGBA numpy array.

    If `lenient_render=True`, returns a best-effort RGBA grid even when a row is
    slightly short/long or height differs, while keeping `strict_valid=False`.
    """
    match = _TAG_RE.search(text)
    if not match:
        return PixelArtParseResult(
            width=expected_width or 0,
            height=expected_height or 0,
            palette={},
            grid=None,
            strict_valid=False,
            errors=["Missing <pixel_art w=... h=...>...</pixel_art> block"],
            expected_rows=expected_height or 0,
        )

    width = int(match.group(1))
    height = int(match.group(2))
    body = match.group(3).strip()
    errors: list[str] = []

    if width <= 0 or height <= 0 or width > 256 or height > 256:
        errors.append(f"Invalid dimensions: {width}x{height}")
        return PixelArtParseResult(
            width=width,
            height=height,
            palette={},
            grid=None,
            strict_valid=False,
            errors=errors,
            expected_rows=expected_height or height,
        )

    if expected_width is not None and width != expected_width:
        errors.append(f"Expected width {expected_width}, got {width}")
    if expected_height is not None and height != expected_height:
        errors.append(f"Expected height {expected_height}, got {height}")

    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    try:
        pal_idx = lines.index("PALETTE")
        grid_idx = lines.index("GRID")
    except ValueError:
        errors.append("Missing PALETTE or GRID section header")
        return PixelArtParseResult(
            width=width,
            height=height,
            palette={},
            grid=None,
            strict_valid=False,
            errors=errors,
            expected_rows=expected_height or height,
        )

    if grid_idx <= pal_idx:
        errors.append("GRID must appear after PALETTE")
        return PixelArtParseResult(
            width=width,
            height=height,
            palette={},
            grid=None,
            strict_valid=False,
            errors=errors,
            expected_rows=expected_height or height,
        )

    # Parse PALETTE
    palette: dict[str, tuple[int, int, int, int]] = {}
    for ln in lines[pal_idx + 1 : grid_idx]:
        if ":" not in ln:
            errors.append(f"Malformed palette entry: {ln!r}")
            continue
        sym, hex_val = ln.split(":", 1)
        sym = sym.strip()
        hex_val = hex_val.strip().lstrip("#")
        if len(sym) != 1 or (sym != TRANSPARENT_SYMBOL and sym not in PALETTE_SYMBOLS):
            errors.append(f"Invalid palette symbol: {sym!r}")
            continue
        if not _HEX_RE.match(hex_val):
            errors.append(f"Invalid hex value for {sym!r}: {hex_val!r}")
            continue
        if sym in palette:
            errors.append(f"Duplicate palette symbol: {sym!r}")
            continue
        palette[sym] = _hex_to_rgba(hex_val)

    if not palette:
        errors.append("Empty palette")
    if max_colors is not None:
        opaque_palette_count = sum(1 for sym in palette if sym != TRANSPARENT_SYMBOL)
        if opaque_palette_count > max_colors:
            errors.append(f"Palette has {opaque_palette_count} opaque colors, max allowed is {max_colors}")

    # Parse GRID
    decoded_rows: list[list[tuple[int, int, int, int]]] = []
    row_width_matches = 0
    unknown_symbols = 0
    default_px = palette.get(TRANSPARENT_SYMBOL, (0, 0, 0, 0))

    for ln in lines[grid_idx + 1 :]:
        row_prefix = _ROW_PREFIX_RE.match(ln)
        if row_prefix:
            declared_row = int(row_prefix.group(1))
            if declared_row != len(decoded_rows):
                errors.append(f"Row index mismatch: declared {declared_row}, expected {len(decoded_rows)}")
            row_content = row_prefix.group(2).strip()
        else:
            errors.append(f"Missing row index prefix on line: {ln!r}")
            row_content = ln

        tokens = row_content.split()
        if not tokens:
            continue

        repeat = 1
        last_rep = _REPEAT_RE.match(tokens[-1])
        if last_rep:
            repeat = int(last_rep.group(1))
            tokens = tokens[:-1]
            if repeat <= 0 or repeat > height * 2:
                errors.append(f"Invalid row repeat count: x{repeat}")
                repeat = max(1, min(repeat, height))

        row_pixels: list[tuple[int, int, int, int]] = []
        for tok in tokens:
            run_match = _RUN_RE.match(tok)
            if not run_match:
                errors.append(f"Malformed RLE token: {tok!r}")
                continue
            sym = run_match.group(1)
            count = int(run_match.group(2)) if run_match.group(2) else 1
            if count <= 0 or count > width * 2:
                errors.append(f"Invalid run length {count} in token {tok!r}")
                count = max(1, min(count, width))
            if sym not in palette:
                unknown_symbols += count
                errors.append(f"Unknown palette symbol: {sym!r}")
                px = default_px
            else:
                px = palette[sym]
            row_pixels.extend([px] * count)

        is_exact_width = len(row_pixels) == width
        if is_exact_width:
            row_width_matches += repeat
        else:
            errors.append(f"Row {len(decoded_rows)} has width {len(row_pixels)}, expected {width}")

        for _ in range(repeat):
            decoded_rows.append(row_pixels)
            if len(decoded_rows) > height * 2:
                break

    parsed_rows = len(decoded_rows)
    if parsed_rows != height:
        errors.append(f"Parsed {parsed_rows} rows, expected {height}")

    strict_valid = (
        len(errors) == 0
        and parsed_rows == height
        and row_width_matches == height
        and unknown_symbols == 0
    )

    if not strict_valid and not lenient_render:
        return PixelArtParseResult(
            width=width,
            height=height,
            palette=palette,
            grid=None,
            strict_valid=False,
            errors=errors,
            row_width_matches=row_width_matches,
            expected_rows=height,
            parsed_rows=parsed_rows,
            unknown_symbols=unknown_symbols,
        )

    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(min(height, parsed_rows)):
        row = decoded_rows[y]
        n = min(width, len(row))
        if n > 0:
            canvas[y, :n] = row[:n]

    return PixelArtParseResult(
        width=width,
        height=height,
        palette=palette,
        grid=canvas,
        strict_valid=strict_valid,
        errors=errors,
        row_width_matches=row_width_matches,
        expected_rows=height,
        parsed_rows=parsed_rows,
        unknown_symbols=unknown_symbols,
    )


def render_rgba(
    grid: np.ndarray,
    scale: int = 1,
    background: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Render an (H, W, 4) RGBA grid to a crisp nearest-neighbor PIL Image."""
    img = Image.fromarray(grid, mode="RGBA")
    if background is not None:
        bg = Image.new("RGBA", img.size, (*background, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), resample=Image.Resampling.NEAREST)
    return img


def save_comparison_sheet(
    images: Sequence[Image.Image],
    out_path: Path,
    scale: int = 4,
    padding: int = 8,
    bg_color: tuple[int, int, int] = (32, 34, 42),
) -> Path:
    """Save a horizontal comparison strip of crisp pixel-art sprites."""
    if not images:
        raise ValueError("images must be non-empty")
    scaled = [
        im.resize((im.width * scale, im.height * scale), resample=Image.Resampling.NEAREST).convert("RGBA")
        for im in images
    ]
    max_h = max(im.height for im in scaled)
    total_w = sum(im.width for im in scaled) + padding * (len(scaled) + 1)
    sheet = Image.new("RGBA", (total_w, max_h + 2 * padding), (*bg_color, 255))
    x = padding
    for im in scaled:
        y = padding + (max_h - im.height) // 2
        sheet.alpha_composite(im, dest=(x, y))
        x += im.width + padding
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path)
    return out_path
