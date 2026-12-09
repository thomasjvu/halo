"""Unit tests for the Pixel-Inkling tri-resolution PixelCanvas studio pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from pixel_inkling.anim_and_edit import execute_anim_script, verify_edit_pair
from pixel_inkling.canvas import execute_canvas_script, extract_python_code
from pixel_inkling.canvas_verifier import verify_canvas_script


SAMPLE_32_SPRITE = """```python
c.set_palette({
    "o": "#1a1426",
    "r": "#c93038",
    "h": "#ff7a70",
    "d": "#781822",
    "g": "#ffd24c",
    "s": "#9ab3c7",
    "w": "#eef6ff",
})
c.ellipse(6, 7, 20, 21, "r", outline="o")
c.ellipse(9, 10, 10, 9, "h")
c.ellipse(13, 18, 10, 8, "d")
c.rect(11, 4, 10, 4, "g", outline="o")
c.pixel(13, 13, "w")
c.pixel(19, 13, "w")
c.line(8, 26, 24, 26, "s")
c.auto_outline("o")
```"""


SAMPLE_128_SCENE = """```python
c.set_palette({
    "s0": "#121833",
    "s1": "#2a3b73",
    "s2": "#6b5ca5",
    "m": "#ffe8a3",
    "g0": "#1f3a2e",
    "g1": "#356648",
    "c": "#4d5669",
    "l": "#f5d76e",
})
c.gradient_v(0, 74, ["s0", "s1", "s2"])
c.circle(96, 26, 12, "m")
c.rect(0, 74, 128, 54, "g0")
c.dither_rect(0, 74, 128, 18, "g0", "g1")
c.rect(42, 40, 44, 48, "c")
c.rect(58, 62, 12, 26, "s0")
c.rect(48, 50, 6, 8, "l")
c.rect(74, 50, 6, 8, "l")
```"""


SAMPLE_ANIM = """```python
c.set_palette({
    "o": "#141020",
    "b": "#3b82f6",
    "h": "#93c5fd",
    "d": "#1d4ed8",
    "w": "#ffffff",
    "g": "#facc15",
})
dy = [0, -2, 0, 2][frame % 4]
c.ellipse(7, 10 + dy, 18, 16, "b", outline="o")
c.ellipse(10, 12 + dy, 8, 6, "h")
c.ellipse(14, 18 + dy, 8, 6, "d")
c.pixel(13, 16 + dy, "w")
c.pixel(19, 16 + dy, "w")
c.pixel(14 + frame * 2, 6, "g")
c.auto_outline("o")
```"""


def test_extract_python_code_from_fence() -> None:
    code = extract_python_code(SAMPLE_32_SPRITE)
    assert "c.set_palette" in code
    assert "```" not in code


def test_sandbox_blocks_unsafe_imports_and_builtins() -> None:
    for bad in [
        "import os\nos.system('echo pwned')",
        "__import__('subprocess').check_output(['id'])",
        "open('/etc/passwd').read()",
        "exec('x = 1')",
    ]:
        res = execute_canvas_script(bad, width=32, height=32)
        assert not res.ok, f"Unsafe script unexpectedly succeeded: {bad}"


def test_canvas_32_and_128_execution_and_verification() -> None:
    res32, metrics32 = verify_canvas_script(SAMPLE_32_SPRITE, width=32, height=32, transparent=True)
    assert res32.ok, res32.error
    assert res32.image is not None and res32.image.size == (32, 32)
    assert metrics32.palette_colors >= 5
    assert metrics32.craft_score > 0.3

    res128, metrics128 = verify_canvas_script(SAMPLE_128_SCENE, width=128, height=128, transparent=False)
    assert res128.ok, res128.error
    assert res128.image is not None and res128.image.size == (128, 128)
    assert metrics128.palette_colors >= 6
    assert metrics128.craft_score > 0.3


def test_animation_and_edit_verifiers() -> None:
    ares = execute_anim_script(SAMPLE_ANIM, width=32, height=32, transparent=True)
    assert ares.ok, ares.error
    assert len(ares.frames) == 4
    assert ares.avg_motion > 0.01

    edited = SAMPLE_32_SPRITE.replace("#c93038", "#22c55e").replace("#ff7a70", "#86efac")
    ok, craft, diff_ratio, err = verify_edit_pair(
        extract_python_code(SAMPLE_32_SPRITE),
        extract_python_code(edited),
        width=32,
        height=32,
        transparent=True,
    )
    assert ok, err
    assert craft > 0.3
    assert 0.02 <= diff_ratio <= 0.8


def test_whitecircle_policies_and_eval_banks() -> None:
    root = Path(__file__).resolve().parents[1]
    policies = json.loads((root / "whitecircle_policies.json").read_text(encoding="utf-8"))
    assert set(policies.keys()) == {"code_safety", "pixel_craft", "studio_modes"}
    total_policies = sum(len(v) for v in policies.values())
    assert total_policies == 8

    eval55 = [json.loads(ln) for ln in (root / "eval_banks" / "eval_prompts_55.jsonl").read_text().splitlines() if ln.strip()]
    eval128 = [json.loads(ln) for ln in (root / "eval_banks" / "eval_prompts_128.jsonl").read_text().splitlines() if ln.strip()]
    evallpc = [json.loads(ln) for ln in (root / "eval_banks" / "eval_prompts_lpc.jsonl").read_text().splitlines() if ln.strip()]
    assert len(eval55) == 55
    assert len(eval128) == 20
    assert len(evallpc) == 20
    assert len({r["prompt"] for r in eval55}) == 55
