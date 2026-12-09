"""4-Frame Pixel-Art Animation (GIF) and Interactive Sprite Editing verifier & OpenAI synthesizer.

Animations reuse the exact PixelCanvas DSL with `frame` (0..3) and `t` (0.0, 0.25, 0.5, 0.75)
injected into the restricted sandbox, compiling deterministically to crisp looping GIFs.

Edits take an existing PixelCanvas script + natural-language edit instruction and produce a
modified PixelCanvas script verified for execution, craft, and meaningful visual delta.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixel_inkling.canvas import execute_canvas_script, extract_python_code
from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT
from pixel_inkling.canvas_verifier import verify_canvas_script

ANIM_SYSTEM_PROMPT = CANVAS_SYSTEM_PROMPT + """

ANIMATION MODE:
You are drawing a seamless 4-frame looping pixel-art animation.
Two extra variables are pre-defined in the environment for every frame:
- `frame` (integer: 0, 1, 2, or 3)
- `t` (float: 0.0, 0.25, 0.5, or 0.75; use `math.sin(2 * math.pi * t)` for smooth bobbing/swaying)
Keep the subject's core silhouette stable while animating motion cleanly across all 4 frames (bobbing 1-2px, flickering flames, wagging tail, flapping wings, sparkling gems, falling snow/rain, glowing pulse, or waving cape)."""

EDIT_SYSTEM_PROMPT = CANVAS_SYSTEM_PROMPT + """

EDIT MODE:
You will be given an existing PixelCanvas Python script and an edit instruction.
Preserve the subject's core identity and layout while faithfully applying the requested visual edit (palette/theme change, lighting/weather, new accessories, glow/effects, or material swap).
Output ONLY the complete updated ```python ... ``` code block."""


@dataclass(frozen=True)
class AnimVerifyResult:
    ok: bool
    frames: list[Image.Image]
    avg_craft: float
    avg_motion: float
    error: str = ""


def execute_anim_script(
    text: str,
    width: int = 32,
    height: int = 32,
    transparent: bool = True,
    num_frames: int = 4,
) -> AnimVerifyResult:
    """Execute a 4-frame PixelCanvas animation script and verify craft + smooth inter-frame motion."""
    code = extract_python_code(text)
    frames: list[Image.Image] = []
    crafts: list[float] = []
    arrays: list[np.ndarray] = []

    for f_idx in range(num_frames):
        res = execute_canvas_script(
            code,
            width=width,
            height=height,
            extra_vars={"frame": f_idx, "t": f_idx / float(num_frames), "NUM_FRAMES": num_frames},
        )
        if not res.ok or res.image is None:
            return AnimVerifyResult(ok=False, frames=[], avg_craft=0.0, avg_motion=0.0, error=f"frame {f_idx}: {res.error}")
        _, m = verify_canvas_script(
            code if False else "",  # craft computed directly below via array helper
            width=width,
            height=height,
            transparent=transparent,
        )
        # Re-run craft scoring cleanly on the rendered frame via a small inline calculation.
        arr = np.asarray(res.image, dtype=np.uint8)
        opaque = arr[:, :, 3] > 0
        fg_ratio = float(np.mean(opaque))
        used_colors = len(np.unique(arr[opaque, :3].reshape(-1, 3), axis=0)) if np.any(opaque) else 0
        pal_score = min(1.0, used_colors / 6.0) if used_colors <= 28 else 0.7
        fg_score = 1.0 if (not transparent and fg_ratio >= 0.92) or (transparent and 0.12 <= fg_ratio <= 0.88) else 0.5
        op_score = min(1.0, res.op_count / float(14 if width <= 32 else 24))
        frame_craft = 0.35 * pal_score + 0.35 * fg_score + 0.30 * op_score
        crafts.append(frame_craft)
        frames.append(res.image)
        arrays.append(arr)

    diffs = []
    for i in range(num_frames):
        a = arrays[i]
        b = arrays[(i + 1) % num_frames]
        diffs.append(float(np.mean(np.any(a != b, axis=-1))))
    avg_motion = float(sum(diffs) / len(diffs))

    if avg_motion < 0.004:
        return AnimVerifyResult(
            ok=False, frames=frames, avg_craft=float(np.mean(crafts)), avg_motion=avg_motion, error="Static animation (no motion)"
        )
    if avg_motion > 0.55:
        return AnimVerifyResult(
            ok=False, frames=frames, avg_craft=float(np.mean(crafts)), avg_motion=avg_motion, error="Excessive flicker/chaos"
        )

    return AnimVerifyResult(
        ok=True,
        frames=frames,
        avg_craft=float(np.mean(crafts)),
        avg_motion=avg_motion,
        error="",
    )


def save_gif(frames: list[Image.Image], out_path: Path, scale: int = 4, duration_ms: int = 180) -> Path:
    """Save crisp nearest-neighbor looping animated GIF."""
    upscaled = [
        im.resize((im.width * scale, im.height * scale), resample=Image.Resampling.NEAREST).convert("RGBA")
        for im in frames
    ]
    # Composite onto dark studio backdrop for clean GIF palette quantization without alpha artifacts.
    rgb_frames = []
    for im in upscaled:
        bg = Image.new("RGBA", im.size, (24, 26, 34, 255))
        rgb_frames.append(Image.alpha_composite(bg, im).convert("P", palette=Image.Palette.ADAPTIVE))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb_frames[0].save(
        out_path,
        save_all=True,
        append_images=rgb_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )
    return out_path


def verify_edit_pair(
    base_code: str,
    edited_code: str,
    width: int,
    height: int,
    transparent: bool,
) -> tuple[bool, float, float, str]:
    """Verify an edited PixelCanvas script executes cleanly, keeps high craft, and visibly changes the image."""
    base_res = execute_canvas_script(base_code, width=width, height=height)
    edit_res, edit_m = verify_canvas_script(edited_code, width=width, height=height, transparent=transparent)
    if not base_res.ok or base_res.image is None:
        return False, 0.0, 0.0, f"Base broken: {base_res.error}"
    if not edit_res.ok or edit_res.image is None:
        return False, 0.0, 0.0, f"Edit broken: {edit_m.error}"

    a = np.asarray(base_res.image, dtype=np.uint8)
    b = np.asarray(edit_res.image, dtype=np.uint8)
    diff_ratio = float(np.mean(np.any(a != b, axis=-1)))
    if diff_ratio < 0.02:
        return False, edit_m.craft_score, diff_ratio, "Edit made almost no visual change"
    if diff_ratio > 0.90:
        return False, edit_m.craft_score, diff_ratio, "Edit discarded original sprite completely"
    return True, edit_m.craft_score, diff_ratio, ""


_ANIM_ACTIONS_32 = [
    ("glowing campfire with crackling orange flames and rising embers", True),
    ("bouncing blue slime squishing and stretching with shiny highlight", True),
    ("cute orange tabby cat blinking green eyes and wagging its tail", True),
    ("bubbling crimson health potion flask with rising sparkles", True),
    ("spinning golden coin gleaming with moving specular shine", True),
    ("flickering iron dungeon torch with dancing fire", True),
    ("flapping tiny red dragon hovering with small fire puff", True),
    ("pulsing arcane crystal shard levitating up and down", True),
    ("steaming bowl of ramen with curling white steam wisps", True),
    ("friendly white ghost bobbing softly in a tiny witch hat", True),
    ("glowing bomb with a sizzling sparking fuse", True),
    ("swimming golden koi fish waving its fins", True),
    ("beating ruby pixel heart pulsing with sparkle", True),
    ("retro rocket ship blasting animated orange exhaust flames", True),
    ("buzzing golden bee flapping wings up and down", True),
    ("open treasure chest shimmering with twinkling gold coins", True),
    ("spinning emerald windmill blades on a tiny mill", True),
    ("magical wizard book floating with glowing runes", True),
    ("waving knight banner flag fluttering in the wind", True),
    ("blinking retro CRT computer monitor with scrolling green lines", True),
    ("hopping plump green frog blinking on a lily pad", True),
    ("sparkling enchanted broadsword with energy glints along the blade", True),
    ("swaying potted sunflower gently nodding in a breeze", True),
    ("bubbling witch cauldron with rising green magic bubbles", True),
    ("tiny robot bouncing with blinking cyan LED eyes", True),
]
_ANIM_VARIANTS_32 = [
    "retro 16-bit", "crimson", "emerald", "sapphire", "golden", "frosty", "neon", "enchanted",
    "autumn", "shadow", "celestial", "steampunk", "pastel", "volcanic",
]

_ANIM_SCENES_64 = [
    ("medieval knight standing with fluttering cape and gleaming sword", True),
    ("fantasy wizard channeling a swirling glowing orb atop their staff", True),
    ("majestic dragon hovering with flapping wings and flickering flame", True),
    ("cozy wooden cottage with rising chimney smoke and twinkling lantern", True),
    ("cyberpunk mech robot with pulsing glowing core and blinking visor", True),
    ("sailing pirate ship bobbing on animated waves with billowing sails", True),
    ("snowy mountain cabin at sunset with falling snowflakes and chimney smoke", False),
    ("cyberpunk neon city skyline at night with blinking signs and falling rain", False),
    ("tropical beach at sunset with rolling turquoise waves and swaying palms", False),
    ("enchanted forest clearing at midnight with drifting glowing fireflies", False),
    ("volcanic lava cavern with bubbling magma glow and rising embers", False),
    ("starry northern village under shimmering waving aurora borealis", False),
    ("Japanese cherry blossom shrine with drifting pink petals", False),
    ("floating sky island with flowing animated waterfall into clouds", False),
    ("lighthouse on a rocky cliff with sweeping golden beacon beam", False),
]
_ANIM_MOODS_64 = [
    "vibrant 16-bit", "twilight", "golden hour", "moonlit", "stormy", "frosty",
    "emerald", "crimson", "arcane", "celestial", "cyberpunk", "autumn", "pastel", "ancient",
]

_EDIT_INSTRUCTIONS = [
    "Recolor this into a frost-ice theme (icy cyan, glacier blue, and snow-white highlights) and add tiny frost sparkles.",
    "Transform this into a fiery volcanic theme (molten orange, crimson, and charcoal) with glowing ember pixels.",
    "Give it a royal enchanted emerald-and-gold palette with magical twinkling stars around it.",
    "Switch the lighting to moody midnight moonlight (deep indigo shadows and pale silver rim highlights).",
    "Add a glowing golden aura and floating magic sparkles around the subject.",
    "Transform the materials into gleaming antique gold and polished ruby.",
    "Make it a spooky Halloween haunted version (violet, toxic green glow, and dark shadows).",
    "Add gentle falling snow pixels and frost caps on the top edges.",
    "Give it a vibrant cyberpunk neon pink and electric cyan colorway with glowing accents.",
    "Add richer pixel-art shading, deeper shadows on the right side, and brighter specular highlights on the top-left.",
]


def build_anim_user_prompt(desc: str, width: int, height: int, transparent: bool) -> str:
    kind = "transparent 4-frame looping pixel art sprite animation" if transparent else "full-frame 4-frame looping 16-bit pixel art scene animation"
    return f"Write a PixelCanvas animation script (W={width}, H={height}, using `frame` in 0..3 and `t`) to draw a crisp {width}x{height} {kind} of: {desc.strip()}"


def build_edit_user_prompt(base_code: str, instruction: str, width: int, height: int, transparent: bool) -> str:
    kind = "transparent pixel art sprite" if transparent else "full-frame 16-bit pixel art scene"
    return (
        f"Edit this {width}x{height} {kind} PixelCanvas script.\n\n"
        f"Original script:\n```python\n{base_code.strip()}\n```\n\n"
        f"Edit instruction: {instruction.strip()}"
    )


async def run_synth_animations(
    output_dir: Path,
    model: str,
    n_32: int,
    n_64: int,
    eval_32: int,
    eval_64: int,
    concurrency: int,
    seed: int,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rng = random.Random(seed)

    pool_32 = [
        {"width": 32, "height": 32, "transparent": tr, "category": "anim_32", "prompt": f"a {v} {desc}"}
        for v, (desc, tr) in itertools.product(_ANIM_VARIANTS_32, _ANIM_ACTIONS_32)
    ]
    pool_64 = [
        {"width": 64, "height": 64, "transparent": tr, "category": "anim_64", "prompt": f"a {m} {desc}"}
        for m, (desc, tr) in itertools.product(_ANIM_MOODS_64, _ANIM_SCENES_64)
    ]
    rng.shuffle(pool_32)
    rng.shuffle(pool_64)

    eval_items = pool_32[:eval_32] + pool_64[:eval_64]
    train_items = pool_32[eval_32 : eval_32 + n_32] + pool_64[eval_64 : eval_64 + n_64]
    rng.shuffle(train_items)

    for i, it in enumerate(train_items):
        it["id"] = f"anim_tr_{i:04d}"
    for i, it in enumerate(eval_items):
        it["id"] = f"anim_ev_{i:04d}"

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_anim.jsonl"
    eval_path = output_dir / "eval_anim_prompts.jsonl"
    eval_path.write_text("\n".join(json.dumps(e) for e in eval_items) + "\n", encoding="utf-8")

    done_ids = {json.loads(ln)["id"] for ln in train_path.read_text().splitlines() if ln.strip()} if train_path.exists() else set()
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"kept": len(done_ids), "rejected": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}

    async def one(item: dict[str, Any]) -> None:
        if item["id"] in done_ids:
            return
        w, h, tr = int(item["width"]), int(item["height"]), bool(item["transparent"])
        user_p = build_anim_user_prompt(item["prompt"], w, h, tr)
        for attempt in range(2):
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        max_completion_tokens=2500,
                        messages=[
                            {"role": "system", "content": ANIM_SYSTEM_PROMPT},
                            {"role": "user", "content": user_p},
                        ],
                    )
                    content = (resp.choices[0].message.content or "").strip()
                    if resp.usage:
                        stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
                        stats["completion_tokens"] += resp.usage.completion_tokens or 0
                except Exception as exc:
                    stats["errors"] += 1
                    if attempt == 1:
                        print(f"[anim err] {item['id']}: {exc}", flush=True)
                    await asyncio.sleep(1.5)
                    continue

            code = extract_python_code(content)
            vres = execute_anim_script(code, width=w, height=h, transparent=tr)
            if vres.ok and vres.avg_craft >= 0.72:
                rec = {
                    "id": item["id"],
                    "task": "animate",
                    "width": w,
                    "height": h,
                    "transparent": tr,
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "code": code,
                    "craft_score": round(vres.avg_craft, 4),
                    "avg_motion": round(vres.avg_motion, 4),
                    "teacher_model": f"openai:{model}",
                    "messages": [
                        {"role": "system", "content": ANIM_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": f"```python\n{code}\n```"},
                    ],
                }
                async with lock:
                    with train_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    if stats["kept"] % 25 == 0:
                        print(f"[anim] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']}", flush=True)
                return
            stats["rejected"] += 1

    await asyncio.gather(*(one(it) for it in train_items))
    (output_dir / "anim_stats.json").write_text(json.dumps({"model": model, **stats}, indent=2), encoding="utf-8")
    print(f"Animation synthesis complete: {json.dumps(stats, indent=2)}", flush=True)


async def run_synth_edits(
    source_jsonl: Path,
    output_dir: Path,
    model: str,
    n_edits: int,
    eval_edits: int,
    concurrency: int,
    seed: int,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    src_rows = [json.loads(ln) for ln in source_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(seed)
    rng.shuffle(src_rows)

    selected = src_rows[: n_edits + eval_edits]
    eval_src = selected[:eval_edits]
    train_src = selected[eval_edits:]

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_edit.jsonl"
    eval_path = output_dir / "eval_edit_prompts.jsonl"

    eval_records = []
    for i, r in enumerate(eval_src):
        instr = _EDIT_INSTRUCTIONS[i % len(_EDIT_INSTRUCTIONS)]
        eval_records.append(
            {
                "id": f"edit_ev_{i:04d}",
                "width": int(r["width"]),
                "height": int(r["height"]),
                "transparent": bool(r.get("transparent", True)),
                "base_prompt": r["prompt"],
                "base_code": r["code"],
                "instruction": instr,
            }
        )
    eval_path.write_text("\n".join(json.dumps(e) for e in eval_records) + "\n", encoding="utf-8")

    done_ids = {json.loads(ln)["id"] for ln in train_path.read_text().splitlines() if ln.strip()} if train_path.exists() else set()
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"kept": len(done_ids), "rejected": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}

    async def one(i: int, r: dict[str, Any]) -> None:
        item_id = f"edit_tr_{i:04d}"
        if item_id in done_ids:
            return
        w, h, tr = int(r["width"]), int(r["height"]), bool(r.get("transparent", True))
        instr = _EDIT_INSTRUCTIONS[(i + seed) % len(_EDIT_INSTRUCTIONS)]
        user_p = build_edit_user_prompt(r["code"], instr, w, h, tr)
        for attempt in range(2):
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        max_completion_tokens=2500,
                        messages=[
                            {"role": "system", "content": EDIT_SYSTEM_PROMPT},
                            {"role": "user", "content": user_p},
                        ],
                    )
                    content = (resp.choices[0].message.content or "").strip()
                    if resp.usage:
                        stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
                        stats["completion_tokens"] += resp.usage.completion_tokens or 0
                except Exception as exc:
                    stats["errors"] += 1
                    if attempt == 1:
                        print(f"[edit err] {item_id}: {exc}", flush=True)
                    await asyncio.sleep(1.5)
                    continue

            edited_code = extract_python_code(content)
            ok, craft, diff_ratio, _ = verify_edit_pair(r["code"], edited_code, w, h, tr)
            if ok and craft >= 0.72:
                rec = {
                    "id": item_id,
                    "task": "edit",
                    "width": w,
                    "height": h,
                    "transparent": tr,
                    "category": f"edit_{w}",
                    "prompt": f"{r['prompt']} — {instr}",
                    "code": edited_code,
                    "craft_score": round(craft, 4),
                    "diff_ratio": round(diff_ratio, 4),
                    "teacher_model": f"openai:{model}",
                    "messages": [
                        {"role": "system", "content": EDIT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": f"```python\n{edited_code}\n```"},
                    ],
                }
                async with lock:
                    with train_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    if stats["kept"] % 25 == 0:
                        print(f"[edit] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']}", flush=True)
                return
            stats["rejected"] += 1

    await asyncio.gather(*(one(i, r) for i, r in enumerate(train_src)))
    (output_dir / "edit_stats.json").write_text(json.dumps({"model": model, **stats}, indent=2), encoding="utf-8")
    print(f"Edit synthesis complete: {json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Pixel-Inkling 4-frame animations and sprite edits via OpenAI.")
    parser.add_argument("mode", choices=["animate", "edit"])
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--source_jsonl", type=Path, default=None, help="Required for edit mode")
    parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--n_32", type=int, default=300)
    parser.add_argument("--n_64", type=int, default=180)
    parser.add_argument("--n_edits", type=int, default=450)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()

    if args.mode == "animate":
        asyncio.run(
            run_synth_animations(
                output_dir=args.output_dir,
                model=args.model,
                n_32=args.n_32,
                n_64=args.n_64,
                eval_32=12,
                eval_64=12,
                concurrency=args.concurrency,
                seed=args.seed,
            )
        )
    else:
        if args.source_jsonl is None:
            raise SystemExit("--source_jsonl is required for edit mode")
        asyncio.run(
            run_synth_edits(
                source_jsonl=args.source_jsonl,
                output_dir=args.output_dir,
                model=args.model,
                n_edits=args.n_edits,
                eval_edits=20,
                concurrency=args.concurrency,
                seed=args.seed,
            )
        )


if __name__ == "__main__":
    main()
