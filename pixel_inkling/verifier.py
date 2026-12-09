"""Deterministic pixel-art verifier and shaped reward scoring for eval & RL.

Computes:
- Strict format & dimension validity (`strict_valid`)
- Shaped structural reward (`structural_score` in [0, 1]) for Offline GRPO / DPO:
  - Row width accuracy fraction
  - Height accuracy
  - Palette discipline (non-trivial colors, no bloated noisy palettes)
  - Foreground coverage (not blank, not solid flat block)
  - Low isolated-speckle ("mixel" noise) ratio
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pixel_inkling.codec import PixelArtParseResult, decode_px1


@dataclass(frozen=True)
class VerificationMetrics:
    strict_valid: bool
    parseable: bool
    width_accuracy: float
    height_accuracy: float
    palette_count: int
    foreground_ratio: float
    speckle_ratio: float
    structural_score: float
    composite_reward: float
    error_count: int


def _compute_speckle_ratio(grid: np.ndarray) -> float:
    """Fraction of opaque pixels whose 4-neighbors all have a different RGBA value."""
    h, w, _ = grid.shape
    opaque = grid[:, :, 3] > 0
    n_opaque = int(np.sum(opaque))
    if n_opaque == 0:
        return 1.0

    # Pack RGBA into uint32 for fast vectorized neighbor comparison.
    packed = (
        (grid[:, :, 0].astype(np.uint32) << 24)
        | (grid[:, :, 1].astype(np.uint32) << 16)
        | (grid[:, :, 2].astype(np.uint32) << 8)
        | grid[:, :, 3].astype(np.uint32)
    )
    has_same_neighbor = np.zeros((h, w), dtype=bool)
    has_same_neighbor[1:, :] |= packed[1:, :] == packed[:-1, :]
    has_same_neighbor[:-1, :] |= packed[:-1, :] == packed[1:, :]
    has_same_neighbor[:, 1:] |= packed[:, 1:] == packed[:, :-1]
    has_same_neighbor[:, :-1] |= packed[:, :-1] == packed[:, 1:]

    isolated = opaque & ~has_same_neighbor
    return float(np.sum(isolated)) / float(n_opaque)


def verify_px1(
    text: str,
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_colors: int | None = None,
    visual_alignment_score: float | None = None,
) -> tuple[PixelArtParseResult, VerificationMetrics]:
    """Verify a PX1 generation and compute deterministic + optional visual reward."""
    parsed = decode_px1(
        text,
        expected_width=expected_width,
        expected_height=expected_height,
        max_colors=max_colors,
        lenient_render=True,
    )

    if parsed.grid is None or parsed.expected_rows == 0:
        return parsed, VerificationMetrics(
            strict_valid=False,
            parseable=False,
            width_accuracy=0.0,
            height_accuracy=0.0,
            palette_count=0,
            foreground_ratio=0.0,
            speckle_ratio=1.0,
            structural_score=0.0,
            composite_reward=0.0,
            error_count=len(parsed.errors),
        )

    height = parsed.height
    width_acc = min(1.0, parsed.row_width_matches / max(1, height))
    height_err = abs(parsed.parsed_rows - height)
    height_acc = max(0.0, 1.0 - height_err / max(1, height))

    opaque_mask = parsed.grid[:, :, 3] > 0
    fg_ratio = float(np.mean(opaque_mask))
    # Healthy sprites have foreground between 5% and 98% (or 100% for full-frame scenes).
    fg_score = 1.0 if 0.05 <= fg_ratio <= 1.0 else (fg_ratio / 0.05)

    # Count distinct opaque colors actually used.
    if np.any(opaque_mask):
        used_colors = len(np.unique(parsed.grid[opaque_mask, :3].reshape(-1, 3), axis=0))
    else:
        used_colors = 0

    # Reward palettes with 3..32 distinct opaque colors.
    if used_colors < 2:
        palette_score = 0.0
    elif used_colors < 4:
        palette_score = 0.6
    elif used_colors <= 36:
        palette_score = 1.0
    else:
        palette_score = max(0.5, 1.0 - (used_colors - 36) / 64.0)

    speckle_ratio = _compute_speckle_ratio(parsed.grid)
    cleanliness_score = max(0.0, 1.0 - max(0.0, speckle_ratio - 0.12) * 1.5)

    # Penalize degenerate vertical-stripe copying across non-empty consecutive rows.
    non_empty_rows = [y for y in range(height) if np.any(opaque_mask[y])]
    if len(non_empty_rows) >= 4:
        same_adj = sum(
            1
            for a, b in zip(non_empty_rows[:-1], non_empty_rows[1:], strict=True)
            if np.array_equal(parsed.grid[a], parsed.grid[b])
        )
        copy_ratio = same_adj / max(1, len(non_empty_rows) - 1)
        row_diversity_score = max(0.0, 1.0 - max(0.0, copy_ratio - 0.35) * 1.5)
    else:
        row_diversity_score = 0.5

    structural_score = (
        0.35 * width_acc
        + 0.22 * height_acc
        + 0.13 * fg_score
        + 0.12 * palette_score
        + 0.10 * cleanliness_score
        + 0.08 * row_diversity_score
    )

    # Strict validity bonus + visual alignment (CLIP cosine similarity scaled to [0, 1]).
    strict_bonus = 0.25 if parsed.strict_valid else 0.0
    if visual_alignment_score is not None:
        vis = max(0.0, min(1.0, float(visual_alignment_score)))
        composite = 0.40 * structural_score + 0.20 * (1.0 if parsed.strict_valid else 0.0) + 0.40 * vis
    else:
        composite = 0.75 * structural_score + strict_bonus

    metrics = VerificationMetrics(
        strict_valid=parsed.strict_valid,
        parseable=True,
        width_accuracy=width_acc,
        height_accuracy=height_acc,
        palette_count=used_colors,
        foreground_ratio=fg_ratio,
        speckle_ratio=speckle_ratio,
        structural_score=structural_score,
        composite_reward=composite,
        error_count=len(parsed.errors),
    )
    return parsed, metrics
