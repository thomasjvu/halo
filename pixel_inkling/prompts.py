"""Shared system and user prompt templates for Pixel-Inkling SFT, RL, and evaluation."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are Pixel-Inkling, an expert pixel artist. "
    "Output crisp, palette-disciplined pixel art strictly in PX1 format:\n"
    '<pixel_art w="W" h="H">\n'
    "PALETTE\n"
    ".:00000000\n"
    "a:RRGGBB\n"
    "...\n"
    "GRID\n"
    "00:<runs> [xN]\n"
    "...\n"
    "</pixel_art>\n"
    "Use '.' for transparent pixels (when transparent) and single-character symbols (a-z, A-Z, 0-9) for opaque colors. "
    "Each row's run lengths must sum to exactly W, and total rows (expanding xN repeats) must equal H. "
    "Output only the <pixel_art> block."
)


def build_text_to_sprite_prompt(
    caption: str,
    width: int,
    height: int,
    max_colors: int = 24,
    transparent: bool = True,
) -> str:
    """Build a Text -> Pixel Art user prompt for transparent sprites or full-frame scenes."""
    if transparent:
        kind = f"pixel art sprite (transparent background, up to {max_colors} colors)"
    else:
        kind = f"pixel art scene (full-frame, up to {max_colors} colors)"
    return f"Create a {width}x{height} {kind} of: {caption.strip()}"


def build_image_to_sprite_prompt(caption: str, width: int, height: int, max_colors: int = 24) -> str:
    """Build a multimodal Image -> Pixel Art ('Sprite Demake') user prompt."""
    desc = f" ({caption.strip()})" if caption.strip() else ""
    return (
        f"Convert this reference image{desc} into a clean {width}x{height} pixel art sprite "
        f"with a transparent background and up to {max_colors} colors in PX1 format."
    )


def build_sft_text_messages(
    caption: str,
    px1: str,
    width: int,
    height: int,
    max_colors: int = 24,
    transparent: bool = True,
) -> list[dict[str, str]]:
    """Build Halo SFT chat messages for Text -> Pixel Art."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_text_to_sprite_prompt(caption, width, height, max_colors, transparent)},
        {"role": "assistant", "content": px1},
    ]


def build_offline_grpo_prompt(
    caption: str,
    width: int,
    height: int,
    max_colors: int = 24,
    transparent: bool = True,
) -> list[dict[str, str]]:
    """Build Halo Offline GRPO prompt message list (system + user)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_text_to_sprite_prompt(caption, width, height, max_colors, transparent)},
    ]
