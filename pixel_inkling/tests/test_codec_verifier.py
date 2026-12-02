"""Unit tests for PX1 codec, renderer, and deterministic verifier across 32x32, 64x64, and 128x128."""

from __future__ import annotations

import numpy as np
from PIL import Image

from pixel_inkling.codec import decode_px1, encode_px1, render_rgba
from pixel_inkling.verifier import verify_px1


def _make_synthetic_sprite(size: int) -> Image.Image:
    """Create a realistic multi-color sprite with transparent border, outline, shading, and eyes."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    r_outer = int(size * 0.36)
    r_inner = int(size * 0.30)

    yy, xx = np.ogrid[:size, :size]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2

    # Dark outline
    arr[dist2 <= r_outer**2] = (24, 20, 37, 255)
    # Main body (teal)
    arr[dist2 <= r_inner**2] = (44, 182, 125, 255)
    # Top-left highlight
    hl = (dist2 <= int(r_inner * 0.85) ** 2) & (xx < cx) & (yy < cy)
    arr[hl] = (124, 240, 185, 255)
    # Bottom-right shadow
    sh = (dist2 <= r_inner**2) & (xx > cx) & (yy > cy)
    arr[sh] = (24, 110, 82, 255)
    # Eyes
    eye_r = max(1, size // 16)
    eye_y = cy - size // 12
    for eye_x in (cx - size // 8, cx + size // 8):
        eye_mask = ((xx - eye_x) ** 2 + (yy - eye_y) ** 2) <= eye_r**2
        arr[eye_mask] = (255, 255, 255, 255)
    return Image.fromarray(arr, mode="RGBA")


def test_roundtrip_multi_resolution() -> None:
    for size in (16, 32, 64, 128):
        sprite = _make_synthetic_sprite(size)
        px1 = encode_px1(sprite, max_colors=16)
        parsed = decode_px1(px1, expected_width=size, expected_height=size, lenient_render=False)

        assert parsed.strict_valid, f"Failed strict decode at {size}x{size}: {parsed.errors}"
        assert parsed.grid is not None
        assert parsed.grid.shape == (size, size, 4)
        np.testing.assert_array_equal(parsed.grid, np.asarray(sprite, dtype=np.uint8))

        rendered = render_rgba(parsed.grid, scale=2)
        assert rendered.size == (size * 2, size * 2)


def test_verifier_valid_vs_broken() -> None:
    sprite = _make_synthetic_sprite(64)
    px1 = encode_px1(sprite, max_colors=16)

    _, valid_metrics = verify_px1(px1, expected_width=64, expected_height=64, visual_alignment_score=0.85)
    assert valid_metrics.strict_valid is True
    assert valid_metrics.width_accuracy == 1.0
    assert valid_metrics.height_accuracy == 1.0
    assert valid_metrics.palette_count == 5
    assert valid_metrics.structural_score > 0.95
    assert valid_metrics.composite_reward > 0.90

    # Broken output (missing tag)
    _, bad_metrics = verify_px1("Here is a cool sprite!", expected_width=64, expected_height=64)
    assert bad_metrics.strict_valid is False
    assert bad_metrics.parseable is False
    assert bad_metrics.composite_reward == 0.0

    # Slightly wrong width on one row -> lenient render still works, strict_valid is False
    mutated = px1.replace("00:.64", "00:.60", 1)
    parsed, partial_metrics = verify_px1(mutated, expected_width=64, expected_height=64)
    assert partial_metrics.strict_valid is False
    assert partial_metrics.parseable is True
    assert parsed.grid is not None
    assert 0.0 < partial_metrics.structural_score < valid_metrics.structural_score

    # Out-of-order row index -> strict_valid must fail
    bad_idx = px1.replace("00:", "05:", 1)
    _, idx_metrics = verify_px1(bad_idx, expected_width=64, expected_height=64)
    assert idx_metrics.strict_valid is False

    # Exceeding max_colors -> strict_valid must fail
    _, color_metrics = verify_px1(px1, expected_width=64, expected_height=64, max_colors=2)
    assert color_metrics.strict_valid is False
