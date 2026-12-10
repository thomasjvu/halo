"""Studio-grade 4-Direction x 4-Frame Universal LPC RPG Character Compiler + Custom PixelCanvas VFX.

Composites real hand-drawn open-license Universal LPC 64x64 pixel-artist layers (body, head,
eyes, hair, torso/dress/armor, legs, boots, cape, headwear, accessories, weapons) with
luminance-preserving 16-bit color-ramp recoloring, AND executes Inkling-2-Mini's custom
procedural PixelCanvas VFX overlays (auras, floating orbs, sparkles, visors, walk dust) on
every frame of the 4-direction walk cycle.

Open-license attribution for all Universal LPC layers is tracked automatically from
`/mnt/halo/assets/lpc/walk_index.json` (CC0 / CC-BY-SA 3.0 / GPL 3.0).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixel_inkling.canvas import execute_canvas_script, extract_python_code
from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT

LPC_ROOT = Path(os.environ.get("LPC_ASSETS_ROOT", "/mnt/halo/assets/lpc"))
LPC_SPRITES = LPC_ROOT / "spritesheets"
LPC_INDEX_PATH = LPC_ROOT / "walk_index.json"

# Standard LPC walk strip is 576x256 (9 cols x 4 rows of 64x64):
# Row 0 = up, Row 1 = left, Row 2 = down, Row 3 = right.
LPC_DIR_TO_ROW = {"up": 0, "left": 1, "down": 2, "right": 3}
# 4-frame smooth walk cycle sampled from the 9-frame LPC walk strip (idle, left-step, idle, right-step)
LPC_WALK_COLS = (0, 2, 4, 6)
DIRECTIONS: tuple[str, ...] = ("down", "left", "right", "up")

# Curated anime/RPG subset exposed in the system prompt so Inkling-2-Mini selects valid, cohesive layers
CURATED_CATALOG: dict[str, list[str]] = {
    "body": ["female", "male"],
    "head": [
        "heads_human_female", "heads_human_male", "heads_vampire",
        "heads_wolf_female", "heads_wolf_male", "heads_orc_male", "heads_skeleton",
    ],
    "hair": [
        "hair_pigtails_bangs", "hair_pigtails", "hair_idol", "hair_high_ponytail",
        "hair_ponytail", "hair_bob", "hair_long_straight", "hair_bangslong",
        "hair_xlong_wavy", "hair_princess", "hair_sara", "hair_braid",
        "hair_spiked", "hair_spiked2", "hair_curtains_long", "hair_topknot_long",
        "hair_pixie", "hair_messy1",
    ],
    "torso": [
        "dress_kimono_longsleeve", "dress_kimono", "dress_bodice",
        "torso_armour_plate", "torso_armour_leather", "torso_armour_legion",
        "torso_clothes_robe", "torso_clothes_tunic", "torso_clothes_tunic_sara",
        "torso_clothes_blouse_longsleeve", "torso_jacket_trench", "torso_jacket_frock",
        "torso_jacket_tabard", "torso_clothes_longsleeve2_cardigan", "torso_clothes_vest",
    ],
    "legs": [
        "legs_pants", "legs_armour", "legs_skirt_belle", "legs_skirts_plain",
        "legs_skirts_slit", "legs_leggings", "legs_shorts", "legs_formal",
    ],
    "feet": [
        "feet_boots_fold", "feet_boots_basic", "feet_armour",
        "feet_shoes_sara", "feet_sandals", "feet_socks_tabi",
    ],
    "cape": ["none", "cape_solid", "cape_tattered", "backpack_jetpack", "quiver"],
    "hat": [
        "none", "hat_magic_wizard", "hat_magic_celestial", "hat_hood_cloth",
        "hat_formal_crown", "hat_formal_tiara", "hat_helmet_greathelm",
        "hat_helmet_horned", "hat_bandana_pirate", "hat_headband_tied",
        "hat_cap_cavalier_feather", "hat_tricorne_captain",
    ],
    "accessory": [
        "none", "neck_scarf", "facial_glasses_round", "facial_glasses_shades",
        "neck_amulet_star", "neck_bowtie", "facial_eyepatch_left",
    ],
    "weapon": [
        "none", "weapon_sword_glowsword", "weapon_sword_longsword",
        "weapon_sword_rapier", "weapon_sword_saber", "weapon_magic_crystal",
        "weapon_magic_diamond", "weapon_polearm_scythe", "weapon_polearm_spear",
        "weapon_blunt_waraxe", "shield_crusader",
    ],
}


@lru_cache(maxsize=1)
def _load_walk_index() -> dict[str, dict[str, Any]]:
    """Map layer ID -> metadata dict from `/mnt/halo/assets/lpc/walk_index.json`."""
    if not LPC_INDEX_PATH.exists():
        return {}
    raw = json.loads(LPC_INDEX_PATH.read_text(encoding="utf-8"))
    flat: dict[str, dict[str, Any]] = {}
    for slot_items in raw.values():
        for item in slot_items:
            flat[item["id"]] = item
    return flat


@lru_cache(maxsize=256)
def _load_sheet(rel_path: str) -> Image.Image | None:
    p = LPC_SPRITES / rel_path
    if not p.exists():
        return None
    return Image.open(p).convert("RGBA")


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    c = str(color).strip().lstrip("#")
    if len(c) != 6:
        return (0.85, 0.72, 0.62)
    return (int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0)


def recolor_lpc_tile(tile: Image.Image, hex_color: str | None) -> Image.Image:
    """Luminance-preserving 16-bit pixel-art ramp recoloring.

    Keeps crisp dark 1px outlines (lum < 0.16) and bright specular highlights (lum > 0.94),
    mapping midtones onto a rich shadow -> base -> highlight ramp derived from `hex_color`.
    """
    if not hex_color:
        return tile
    arr = np.asarray(tile, dtype=np.float32) / 255.0
    alpha = arr[:, :, 3]
    mask = alpha > 0.05
    if not np.any(mask):
        return tile

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    tr, tg, tb = _hex_to_rgb(hex_color)
    target = np.array([tr, tg, tb], dtype=np.float32)

    # Build shadow (cool darkened) -> target -> highlight (warm lightened) ramp
    shadow = np.clip(target * 0.42 + np.array([0.02, 0.01, 0.05], dtype=np.float32), 0.0, 1.0)
    highlight = np.clip(target * 0.55 + np.array([0.45, 0.45, 0.42], dtype=np.float32), 0.0, 1.0)

    out = arr.copy()
    # Midtone curve: lum in [0.16, 0.94] -> t in [0, 1]
    t = np.clip((lum - 0.16) / 0.78, 0.0, 1.0)
    lo = np.clip(t * 2.0, 0.0, 1.0)[..., None]
    hi = np.clip((t - 0.5) * 2.0, 0.0, 1.0)[..., None]
    recolored = np.where(
        (t < 0.5)[..., None],
        shadow * (1.0 - lo) + target * lo,
        target * (1.0 - hi) + highlight * hi,
    )

    # Preserve crisp dark outlines (tint slightly toward target shadow) and pure white glints
    keep_outline = lum < 0.15
    keep_glint = lum > 0.95
    mid_mask = mask & ~keep_outline & ~keep_glint
    out[mid_mask, :3] = recolored[mid_mask]
    out[mask & keep_outline, :3] = np.clip(arr[mask & keep_outline, :3] * 0.65 + shadow * 0.35, 0.0, 1.0)

    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGBA")


def _extract_tile(sheet: Image.Image, direction: str, frame: int) -> Image.Image:
    row = LPC_DIR_TO_ROW.get(direction, 2)
    col = LPC_WALK_COLS[int(frame) % len(LPC_WALK_COLS)]
    x0, y0 = col * 64, row * 64
    if x0 + 64 <= sheet.width and y0 + 64 <= sheet.height:
        return sheet.crop((x0, y0, x0 + 64, y0 + 64))
    return Image.new("RGBA", (64, 64), (0, 0, 0, 0))


def compose_lpc_frame(
    *,
    direction: str = "down",
    frame: int = 0,
    body: str = "female",
    skin: str = "#f3c7a2",
    head: str | None = None,
    eye_color: str = "#38bdf8",
    hair: str = "hair_pigtails_bangs",
    hair_color: str = "#ff66b2",
    torso: str = "dress_kimono_longsleeve",
    torso_color: str = "#4f46e5",
    legs: str = "legs_skirts_plain",
    legs_color: str = "#1e1b4b",
    feet: str = "feet_boots_fold",
    feet_color: str = "#2a2138",
    cape: str = "none",
    cape_color: str = "#be123c",
    hat: str = "none",
    hat_color: str = "#312e81",
    accessory: str = "none",
    accessory_color: str = "#f59e0b",
    weapon: str = "none",
    weapon_color: str | None = None,
    **_ignored: Any,
) -> tuple[Image.Image, list[str]]:
    """Composite a single 64x64 RGBA Universal LPC character frame + return used layer IDs."""
    idx = _load_walk_index()
    body_key = "male" if str(body).lower() == "male" else "female"
    head_id = head or (f"heads_human_{body_key}")

    # Collect (zpos, layer_id, color_hex)
    requested: list[tuple[str | None, str | None]] = [
        ("body", skin),
        (head_id, skin),
        (legs, legs_color),
        (feet, feet_color),
        (torso, torso_color),
        (cape, cape_color),
        (hair, hair_color),
        (accessory, accessory_color),
        (hat, hat_color),
        (weapon, weapon_color),
    ]

    layers_to_draw: list[tuple[int, str, Image.Image]] = []
    used_ids: list[str] = []

    for lid, hex_c in requested:
        if not lid or str(lid).lower() in ("none", "null", ""):
            continue
        meta = idx.get(lid)
        if meta is None:
            continue
        rel = meta.get(body_key) or meta.get("female") or meta.get("male")
        if not rel:
            continue
        sheet = _load_sheet(rel)
        if sheet is None:
            continue
        tile = _extract_tile(sheet, direction, frame)
        # Don't recolor pre-colored weapons unless explicitly requested
        if lid.startswith("weapon_") or lid.startswith("shield_"):
            colored = recolor_lpc_tile(tile, hex_c) if hex_c else tile
        else:
            colored = recolor_lpc_tile(tile, hex_c)
        z = int(meta.get("zpos", 50))
        # Ensure cape sits behind body on front/side views and in front on back ("up") view
        if lid.startswith("cape_") or lid.startswith("backpack_") or lid == "quiver":
            z = 115 if direction == "up" else 5
        layers_to_draw.append((z, lid, colored))
        used_ids.append(lid)

    # Also add crisp LPC eyes layer if available on disk
    eye_sheet_path = LPC_SPRITES / "eyes" / "human" / "adult" / "default" / "walk.png"
    if not eye_sheet_path.exists():
        # Fall back to eyes/human/adult/default/walk/blue.png
        alt = LPC_SPRITES / "eyes" / "human" / "adult" / "default" / "walk" / "blue.png"
        if alt.exists():
            eye_sheet_path = alt
    if eye_sheet_path.exists():
        esheet = _load_sheet(str(eye_sheet_path.relative_to(LPC_SPRITES)))
        if esheet is not None:
            etile = recolor_lpc_tile(_extract_tile(esheet, direction, frame), eye_color)
            layers_to_draw.append((108, "eyes_default", etile))

    layers_to_draw.sort(key=lambda item: item[0])
    canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for _, _, tile in layers_to_draw:
        canvas.alpha_composite(tile)
    return canvas, used_ids


LPC_RIG_SYSTEM_PROMPT = CANVAS_SYSTEM_PROMPT + f"""

STUDIO-GRADE 4-DIRECTION RPG CHARACTER RIG + PROCEDURAL PIXEL VFX MODE (64x64):
You are designing a complete 4-direction x 4-frame (16-frame) RPG/anime character walk sprite sheet!
Pre-defined variables: `direction` in ["down", "left", "right", "up"], `frame` in 0..3, `t` in [0.0, 0.25, 0.5, 0.75], `W=64`, `H=64`.

1. FIRST draw subtle background/ground VFX BEHIND the character (e.g. a compact dark oval ground shadow at `c.ellipse(22, 55, 20, 6, "#141020")`, or a subtle pulsing floor rune/glow ring at y=53..60). NEVER draw big opaque circles or dither boxes over the upper body or face!

2. THEN call `c.compose_rpg_character(...)` to composite the crisp 16-bit pixel-artist character ON TOP of the ground shadow/aura with custom hex color ramps:
   - `body`: {CURATED_CATALOG["body"]}
   - `head`: {CURATED_CATALOG["head"]}
   - `skin`, `eye_color`, `hair_color`, `torso_color`, `legs_color`, `feet_color`, `cape_color`, `hat_color`, `accessory_color`: ANY cohesive `#RRGGBB` hex colors!
   - `hair`: {CURATED_CATALOG["hair"]}
   - `torso`: {CURATED_CATALOG["torso"]}
   - `legs`: {CURATED_CATALOG["legs"]}
   - `feet`: {CURATED_CATALOG["feet"]}
   - `cape`: {CURATED_CATALOG["cape"]}
   - `hat`: {CURATED_CATALOG["hat"]}
   - `accessory`: {CURATED_CATALOG["accessory"]}
   - `weapon`: {CURATED_CATALOG["weapon"]}

3. FINALLY add only delicate, tiny 1–2px animated foreground particles (`c.pixel` or tiny 2×2 `c.rect`) strictly in the air AROUND the character (`x < 17` or `x > 46` or `y < 12`), such as drifting sakura petals, orbiting 2px star sparkles, rising fire embers, or tiny walk dust at y=57.
   - NEVER draw shapes over the character's head, face, or torso (`x in 18..45, y in 12..54`) after calling `c.compose_rpg_character(...)`!
   - Do NOT call `c.fill_bg` or `c.auto_outline`."""


@dataclass(frozen=True)
class LPCRigVerifyResult:
    ok: bool
    frames_by_dir: dict[str, list[Image.Image]]
    used_rig: bool
    vfx_ops: int
    walk_motion: float
    dir_distinctness: float
    error: str = ""


def execute_lpc_rig_script(text: str) -> LPCRigVerifyResult:
    """Execute a 64x64 LPC Character Rig + Custom PixelCanvas VFX script across all 16 frames."""
    code = extract_python_code(text)
    if "compose_rpg_character" not in code:
        return LPCRigVerifyResult(False, {}, False, 0, 0.0, 0.0, "Missing c.compose_rpg_character(...) call")

    frames_by_dir: dict[str, list[Image.Image]] = {}
    arrays_by_dir: dict[str, list[np.ndarray]] = {}
    vfx_ops_list: list[int] = []

    for d in DIRECTIONS:
        frames_by_dir[d] = []
        arrays_by_dir[d] = []
        for f_idx in range(4):
            res = execute_canvas_script(
                code,
                width=64,
                height=64,
                extra_vars={"direction": d, "frame": f_idx, "t": f_idx / 4.0},
            )
            if not res.ok or res.image is None:
                return LPCRigVerifyResult(False, {}, True, 0, 0.0, 0.0, f"{d}[{f_idx}]: {res.error}")
            frames_by_dir[d].append(res.image)
            arrays_by_dir[d].append(np.asarray(res.image, dtype=np.uint8))
            vfx_ops_list.append(max(0, res.op_count - 1))

    walk_diffs = []
    for d in DIRECTIONS:
        arrs = arrays_by_dir[d]
        for i in range(4):
            walk_diffs.append(float(np.mean(np.any(arrs[i] != arrs[(i + 1) % 4], axis=-1))))
    walk_motion = float(np.mean(walk_diffs))
    dir_distinct = float(
        min(
            np.mean(np.any(arrays_by_dir["down"][0] != arrays_by_dir["up"][0], axis=-1)),
            np.mean(np.any(arrays_by_dir["down"][0] != arrays_by_dir["left"][0], axis=-1)),
            np.mean(np.any(arrays_by_dir["left"][0] != arrays_by_dir["right"][0], axis=-1)),
        )
    )
    avg_vfx_ops = int(round(float(np.mean(vfx_ops_list))))
    if avg_vfx_ops < 2:
        return LPCRigVerifyResult(False, frames_by_dir, True, avg_vfx_ops, walk_motion, dir_distinct, "Too few custom VFX ops")
    if walk_motion < 0.005:
        return LPCRigVerifyResult(False, frames_by_dir, True, avg_vfx_ops, walk_motion, dir_distinct, "No walk motion")

    # Reject scripts that paint opaque VFX blobs over the character's face/body!
    # Check by comparing down[0] with a bare character render (stripping code lines after compose_rpg_character)
    lines = code.splitlines()
    call_end = next((i for i, ln in enumerate(lines) if "compose_rpg_character" in ln), -1)
    if call_end >= 0:
        # Walk down to closing paren of compose_rpg_character(...)
        depth = 0
        started = False
        for j in range(call_end, len(lines)):
            depth += lines[j].count("(") - lines[j].count(")")
            if "(" in lines[j]:
                started = True
            if started and depth <= 0:
                call_end = j
                break
        pre_and_char = "\n".join(lines[: call_end + 1])
        bare_res = execute_canvas_script(pre_and_char, width=64, height=64, extra_vars={"direction": "down", "frame": 0, "t": 0.0})
        if bare_res.ok and bare_res.image is not None:
            bare_arr = np.asarray(bare_res.image, dtype=np.uint8)
            full_arr = arrays_by_dir["down"][0]
            # Focus specifically on the central character silhouette box (x: 18..46, y: 12..54)
            roi_bare = bare_arr[12:54, 18:46]
            roi_full = full_arr[12:54, 18:46]
            char_mask = roi_bare[:, :, 3] > 0
            if np.any(char_mask):
                occluded = float(np.mean(np.any(roi_bare[char_mask] != roi_full[char_mask], axis=-1)))
                if occluded > 0.04:
                    return LPCRigVerifyResult(
                        False, frames_by_dir, True, avg_vfx_ops, walk_motion, dir_distinct,
                        f"VFX occluded character body/face ({occluded:.2%})",
                    )

    return LPCRigVerifyResult(True, frames_by_dir, True, avg_vfx_ops, walk_motion, dir_distinct, "")


def build_lpc_rig_user_prompt(desc: str) -> str:
    return (
        f"Write a PixelCanvas 64x64 4-direction RPG character walk-cycle script (calling "
        f"`c.compose_rpg_character(...)` plus animated custom PixelCanvas VFX using `direction`, `frame`, `t`) for: {desc.strip()}"
    )


_RPG_HERO_PROMPTS = [
    "sakura-pink twin-tail anime star witch with lavender celestial hat, glowing crystal staff, and orbiting starlight sparkles",
    "silver-haired crimson paladin knight in steel plate armor with red flowing cape, crusader shield, and golden holy aura",
    "midnight-blue haired shrine maiden in crimson and ivory kimono with sakura petals floating around her feet",
    "cyberpunk neon-cyan bob-haired netrunner girl with dark shades, trench coat, glowing energy sword, and orbiting holo-sparks",
    "emerald-haired elven forest ranger with hooded cloak, leather armor, spear, and drifting green fireflies",
    "golden-blonde anime idol princess with tiara, royal blue dress, starry amulet, and twinkling musical sparkles",
    "jet-black haired shinobi assassin with red scarf, dark tunic, saber blade, and swirling shadow smoke puffs",
    "fiery-crimson spiky-haired dragon knight with horned helmet, tattered dark cape, waraxe, and rising fire embers",
    "violet-haired gothic vampire noble with pale skin, formal frock jacket, rapier, and floating crimson bat particles",
    "chestnut-haired cozy alchemist mage with round glasses, wizard hat, magic diamond staff, and bubbling emerald aura",
    "sky-blue ponytail samurai ronin in indigo kimono, tabi boots, saber, and icy frost crystals drifting in the air",
    "snow-white haired dark necromancer with skeleton hood, dark robe, death scythe, and eerie violet soul wisps",
    "amber-haired steampunk sky pirate captain with pirate bandana, jetpack, saber, and warm brass steam puffs",
    "rose-gold braided anime valkyrie in gilded plate armor, white cape, spear, and radiant sunbeam particles",
    "mint-green pixie-cut arcane scholar with round glasses, cardigan, crystal staff, and floating glowing runes",
    "wolf-eared frost warrior girl with silver hair, fur-trimmed leather armor, waraxe, and swirling snowflakes",
    "obsidian-haired shadow paladin with greathelm, dark plate armor, glowsword, and purple lightning crackles",
    "honey-blonde adventurer bard with feathered cavalier hat, green tunic, rapier, and golden sparkle trail",
]

_VARIATIONS = [
    "with warm sunset lighting tint",
    "with icy moonlight aura",
    "with floating elemental embers",
    "with arcane magic circle beneath feet",
    "with glowing weapon energy trail",
    "with drifting sakura blossom petals",
    "with crackling electric sparks",
    "with golden starlight motes",
    "with swirling shadow wisps",
    "with emerald healing sparkles",
    "with crimson battle aura",
    "with holographic cyan data particles",
    "with soft morning forest fireflies",
    "with frosty snowflake trail",
]


async def run_synth_lpc_rig(
    output_dir: Path,
    model: str,
    n_train: int,
    n_eval: int,
    concurrency: int,
    seed: int,
    fresh: bool = False,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rng = random.Random(seed)
    all_prompts = [f"{hero}, {var}" for hero in _RPG_HERO_PROMPTS for var in _VARIATIONS]
    rng.shuffle(all_prompts)

    eval_items = [{"id": f"lpc_ev_{i:04d}", "width": 64, "height": 64, "prompt": p} for i, p in enumerate(all_prompts[:n_eval])]
    train_items = [{"id": f"lpc_tr_{i:04d}", "width": 64, "height": 64, "prompt": p} for i, p in enumerate(all_prompts[n_eval : n_eval + n_train])]

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / "eval_lpc_rig_prompts.jsonl"
    eval_path.write_text("\n".join(json.dumps(e) for e in eval_items) + "\n", encoding="utf-8")

    train_path = output_dir / "train_lpc_rig.jsonl"
    if fresh and train_path.exists():
        train_path.unlink()
    done_ids = {json.loads(ln)["id"] for ln in train_path.read_text().splitlines() if ln.strip()} if train_path.exists() else set()
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"kept": len(done_ids), "rejected": 0, "errors": 0}

    async def one(item: dict[str, Any]) -> None:
        if item["id"] in done_ids:
            return
        user_p = build_lpc_rig_user_prompt(item["prompt"])
        for attempt in range(2):
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        max_completion_tokens=3000,
                        messages=[
                            {"role": "system", "content": LPC_RIG_SYSTEM_PROMPT},
                            {"role": "user", "content": user_p},
                        ],
                    )
                    content = (resp.choices[0].message.content or "").strip()
                except Exception as exc:
                    stats["errors"] += 1
                    if attempt == 1:
                        print(f"[lpc_rig err] {item['id']}: {exc}", flush=True)
                    await asyncio.sleep(1.5)
                    continue

            code = extract_python_code(content)
            vres = execute_lpc_rig_script(code)
            if vres.ok:
                rec = {
                    "id": item["id"],
                    "task": "lpc_rig",
                    "width": 64,
                    "height": 64,
                    "transparent": True,
                    "category": "lpc_rig_64",
                    "prompt": item["prompt"],
                    "code": code,
                    "craft_score": 1.0,
                    "vfx_ops": vres.vfx_ops,
                    "walk_motion": round(vres.walk_motion, 4),
                    "dir_distinctness": round(vres.dir_distinctness, 4),
                    "teacher_model": f"openai:{model}",
                    "messages": [
                        {"role": "system", "content": LPC_RIG_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": f"```python\n{code}\n```"},
                    ],
                }
                async with lock:
                    with train_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    if stats["kept"] % 25 == 0:
                        print(f"[lpc_rig] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']}", flush=True)
                return
            stats["rejected"] += 1

    await asyncio.gather(*(one(it) for it in train_items))
    (output_dir / "lpc_rig_stats.json").write_text(json.dumps({"model": model, **stats}, indent=2), encoding="utf-8")
    print(f"LPC Character Rig + VFX synthesis complete: {json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Universal LPC 4-direction RPG character + VFX scripts.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--n_train", type=int, default=220)
    parser.add_argument("--n_eval", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    asyncio.run(
        run_synth_lpc_rig(
            output_dir=args.output_dir,
            model=args.model,
            n_train=args.n_train,
            n_eval=args.n_eval,
            concurrency=args.concurrency,
            seed=args.seed,
            fresh=args.fresh,
        )
    )


if __name__ == "__main__":
    main()
