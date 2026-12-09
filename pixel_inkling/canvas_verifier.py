"""Deterministic execution & pixel-art craft verifier for PixelCanvas scripts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pixel_inkling.canvas import CanvasExecResult, execute_canvas_script


@dataclass(frozen=True)
class CanvasCraftMetrics:
    exec_ok: bool
    op_count: int
    palette_colors: int
    foreground_ratio: float
    edge_density: float
    speckle_ratio: float
    craft_score: float
    composite_reward: float
    error: str = ""


def _speckle_ratio(arr: np.ndarray) -> float:
    h, w, _ = arr.shape
    opaque = arr[:, :, 3] > 0
    n_opaque = int(np.sum(opaque))
    if n_opaque == 0:
        return 1.0
    packed = (
        (arr[:, :, 0].astype(np.uint32) << 24)
        | (arr[:, :, 1].astype(np.uint32) << 16)
        | (arr[:, :, 2].astype(np.uint32) << 8)
        | arr[:, :, 3].astype(np.uint32)
    )
    same = np.zeros((h, w), dtype=bool)
    same[1:, :] |= packed[1:, :] == packed[:-1, :]
    same[:-1, :] |= packed[:-1, :] == packed[1:, :]
    same[:, 1:] |= packed[:, 1:] == packed[:, :-1]
    same[:, :-1] |= packed[:, :-1] == packed[:, 1:]
    return float(np.sum(opaque & ~same)) / float(n_opaque)


def _edge_density(arr: np.ndarray) -> float:
    """Fraction of adjacent pixel pairs with color transitions (measures visual richness vs. flat blobs)."""
    packed = (
        (arr[:, :, 0].astype(np.uint32) << 24)
        | (arr[:, :, 1].astype(np.uint32) << 16)
        | (arr[:, :, 2].astype(np.uint32) << 8)
        | arr[:, :, 3].astype(np.uint32)
    )
    dh = np.mean(packed[:, 1:] != packed[:, :-1])
    dv = np.mean(packed[1:, :] != packed[:-1, :])
    return float(0.5 * (dh + dv))


def verify_canvas_script(
    text: str,
    width: int = 32,
    height: int = 32,
    transparent: bool = True,
    clip_score: float | None = None,
) -> tuple[CanvasExecResult, CanvasCraftMetrics]:
    """Execute a PixelCanvas script and score its pixel-art craft + optional CLIP visual alignment."""
    res = execute_canvas_script(text, width=width, height=height)
    if not res.ok or res.image is None:
        return res, CanvasCraftMetrics(
            exec_ok=False,
            op_count=res.op_count,
            palette_colors=0,
            foreground_ratio=0.0,
            edge_density=0.0,
            speckle_ratio=1.0,
            craft_score=0.0,
            composite_reward=0.0,
            error=res.error,
        )

    arr = np.asarray(res.image, dtype=np.uint8)
    opaque = arr[:, :, 3] > 0
    fg_ratio = float(np.mean(opaque))

    if np.any(opaque):
        used_colors = len(np.unique(arr[opaque, :3].reshape(-1, 3), axis=0))
    else:
        used_colors = 0

    # Palette richness: ideal 6..24 distinct colors.
    if used_colors < 3:
        pal_score = 0.0
    elif used_colors < 6:
        pal_score = used_colors / 6.0
    elif used_colors <= 28:
        pal_score = 1.0
    else:
        pal_score = max(0.5, 1.0 - (used_colors - 28) / 40.0)

    # Foreground coverage: transparent sprites ideal 15%-85%; full-frame scenes ideal >=95%.
    if transparent:
        if 0.12 <= fg_ratio <= 0.88:
            fg_score = 1.0
        elif fg_ratio < 0.12:
            fg_score = fg_ratio / 0.12
        else:
            fg_score = max(0.2, 1.0 - (fg_ratio - 0.88) / 0.12)
    else:
        fg_score = min(1.0, fg_ratio / 0.95)

    # Drawing operation richness (prevents lazy 3-shape stubs).
    target_ops = 14 if width <= 32 else 24
    op_score = min(1.0, res.op_count / float(target_ops))

    # Detail density: crisp pixel art has 0.08..0.38 transition density.
    ed = _edge_density(arr)
    if 0.08 <= ed <= 0.42:
        detail_score = 1.0
    elif ed < 0.08:
        detail_score = ed / 0.08
    else:
        detail_score = max(0.3, 1.0 - (ed - 0.42) * 2.0)

    speckle = _speckle_ratio(arr)
    clean_score = max(0.0, 1.0 - max(0.0, speckle - 0.12) * 2.0)

    craft = (
        0.25 * pal_score
        + 0.25 * fg_score
        + 0.20 * op_score
        + 0.20 * detail_score
        + 0.10 * clean_score
    )

    if clip_score is not None:
        vis = max(0.0, min(1.0, float(clip_score)))
        composite = 0.20 + 0.30 * craft + 0.50 * vis
    else:
        composite = 0.25 + 0.75 * craft

    return res, CanvasCraftMetrics(
        exec_ok=True,
        op_count=res.op_count,
        palette_colors=used_colors,
        foreground_ratio=fg_ratio,
        edge_density=ed,
        speckle_ratio=speckle,
        craft_score=craft,
        composite_reward=composite,
        error="",
    )
