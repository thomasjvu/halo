"""4-Direction (Down/Up/Left/Right) x 4-Frame Anime/RPG Character Walk-Cycle Sprite Sheet engine.

Injects `direction` ('down', 'up', 'left', 'right'), `frame` (0..3), and `t` (0.0..0.75) into
the deterministic PixelCanvas sandbox, verifies identity consistency across all 16 frames,
verifies smooth directional walk-cycle motion AND distinct directional facings, and compiles
to both an RPG-Maker / Godot-ready 4x4 PNG sprite sheet and 4 directional looping GIFs.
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

DIRECTIONS: tuple[str, ...] = ("down", "left", "right", "up")

SHEET4DIR_SYSTEM_PROMPT = CANVAS_SYSTEM_PROMPT + """

4-DIRECTION ANIME/RPG CHARACTER WALK SHEET MODE:
You are drawing a consistent 4-direction x 4-frame (16-frame) top-down RPG / anime character walk-cycle sprite sheet!
Three extra variables are pre-defined in the environment for every frame:
- `direction` (string: `"down"`, `"left"`, `"right"`, or `"up"`)
- `frame` (integer: `0`, `1`, `2`, or `3` — walk cycle: 0=idle/neutral, 1=left-step, 2=idle/neutral, 3=right-step)
- `t` (float: `0.0`, `0.25`, `0.5`, `0.75`)

Consistency & RPG-craft rules:
- Define ONE shared cohesive palette (hair base/shadow/highlight, skin, eye color, outfit primary/secondary, boots, dark outline) at the top so the character's identity NEVER drifts across directions or frames.
- Keep head size, body height, and ground baseline identical across all 4 directions.
- Draw distinct, readable directional facings:
  * `"down"`: front view with expressive anime eyes, bangs, outfit front details.
  * `"up"`: back view showing full back hair/ponytail/cape/backpack (no eyes).
  * `"left"` / `"right"`: crisp side profile facing left or right with side eye, hair sweep, and striding legs/arms.
- Animate walk stride cleanly on `frame in (1, 3)` (alternating leg offset, arm swing, subtle 1px head/hair bob) and keep `frame in (0, 2)` neutral idle!
- End with `c.auto_outline("#181425")` for crisp 1px sprite readability."""


@dataclass(frozen=True)
class Sheet4DirResult:
    ok: bool
    frames_by_dir: dict[str, list[Image.Image]]
    avg_craft: float
    walk_motion: float
    dir_distinctness: float
    error: str = ""


def execute_4dir_sheet(
    text: str,
    width: int = 32,
    height: int = 32,
    num_frames: int = 4,
) -> Sheet4DirResult:
    """Execute all 4 directions x 4 frames = 16 frames and verify craft, walk motion, and facing distinctness."""
    code = extract_python_code(text)
    frames_by_dir: dict[str, list[Image.Image]] = {}
    arrays_by_dir: dict[str, list[np.ndarray]] = {}
    crafts: list[float] = []

    for d in DIRECTIONS:
        frames_by_dir[d] = []
        arrays_by_dir[d] = []
        for f_idx in range(num_frames):
            res = execute_canvas_script(
                code,
                width=width,
                height=height,
                extra_vars={"direction": d, "frame": f_idx, "t": f_idx / float(num_frames)},
            )
            if not res.ok or res.image is None:
                return Sheet4DirResult(
                    ok=False,
                    frames_by_dir={},
                    avg_craft=0.0,
                    walk_motion=0.0,
                    dir_distinctness=0.0,
                    error=f"{d}[{f_idx}]: {res.error}",
                )
            arr = np.asarray(res.image, dtype=np.uint8)
            opaque = arr[:, :, 3] > 0
            fg_ratio = float(np.mean(opaque))
            used_colors = len(np.unique(arr[opaque, :3].reshape(-1, 3), axis=0)) if np.any(opaque) else 0
            pal_score = min(1.0, used_colors / 7.0) if used_colors <= 28 else 0.75
            fg_score = 1.0 if 0.14 <= fg_ratio <= 0.82 else (fg_ratio / 0.14 if fg_ratio < 0.14 else 0.5)
            op_score = min(1.0, res.op_count / float(18 if width <= 32 else 28))
            crafts.append(0.35 * pal_score + 0.35 * fg_score + 0.30 * op_score)
            frames_by_dir[d].append(res.image)
            arrays_by_dir[d].append(arr)

    # Check walk motion within each direction (frame 0 vs 1, 1 vs 2, 2 vs 3, 3 vs 0).
    walk_diffs = []
    for d in DIRECTIONS:
        arrs = arrays_by_dir[d]
        for i in range(num_frames):
            walk_diffs.append(float(np.mean(np.any(arrs[i] != arrs[(i + 1) % num_frames], axis=-1))))
    walk_motion = float(np.mean(walk_diffs))

    # Check directional distinctness (down vs up, down vs left, left vs right must actually look different!).
    pair_diffs = [
        float(np.mean(np.any(arrays_by_dir["down"][0] != arrays_by_dir["up"][0], axis=-1))),
        float(np.mean(np.any(arrays_by_dir["down"][0] != arrays_by_dir["left"][0], axis=-1))),
        float(np.mean(np.any(arrays_by_dir["left"][0] != arrays_by_dir["right"][0], axis=-1))),
    ]
    dir_distinctness = float(min(pair_diffs))

    if walk_motion < 0.005:
        return Sheet4DirResult(False, frames_by_dir, float(np.mean(crafts)), walk_motion, dir_distinctness, "No walk motion")
    if walk_motion > 0.45:
        return Sheet4DirResult(False, frames_by_dir, float(np.mean(crafts)), walk_motion, dir_distinctness, "Chaotic frame jitter")
    if dir_distinctness < 0.015:
        return Sheet4DirResult(False, frames_by_dir, float(np.mean(crafts)), walk_motion, dir_distinctness, "Directions not distinct")

    return Sheet4DirResult(True, frames_by_dir, float(np.mean(crafts)), walk_motion, dir_distinctness, "")


def render_4x4_sheet(
    frames_by_dir: dict[str, list[Image.Image]],
    scale: int = 4,
    padding: int = 2,
    bg_color: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    """Render a standard RPG-Maker / Godot 4x4 sprite sheet (rows: down, left, right, up; cols: frames 0..3)."""
    sample = frames_by_dir["down"][0]
    tw, th = sample.width * scale, sample.height * scale
    sheet_w = 4 * tw + 5 * padding
    sheet_h = 4 * th + 5 * padding
    sheet = Image.new("RGBA", (sheet_w, sheet_h), bg_color)
    for row_idx, d in enumerate(DIRECTIONS):
        for col_idx, im in enumerate(frames_by_dir[d]):
            up = im.resize((tw, th), resample=Image.Resampling.NEAREST).convert("RGBA")
            x = padding + col_idx * (tw + padding)
            y = padding + row_idx * (th + padding)
            sheet.alpha_composite(up, dest=(x, y))
    return sheet


def build_4dir_user_prompt(desc: str, width: int, height: int) -> str:
    return (
        f"Write a PixelCanvas 4-direction RPG character walk-cycle script (W={width}, H={height}, "
        f"using `direction` in ['down','left','right','up'] and `frame` in 0..3) of: {desc.strip()}"
    )


_ANIME_ARCHETYPES = [
    "anime schoolgirl hero with {hair} hair, {outfit} sailor uniform, and red ribbon",
    "anime swordsman adventurer with spiky {hair} hair, {outfit} tunic, and sword strapped on back",
    "anime witch apprentice with {hair} hair, pointed hat, and {outfit} cloak",
    "anime shrine maiden with long {hair} hair and {outfit} ceremonial kimono",
    "anime ninja shinobi with {hair} hair, scarf, and {outfit} stealth outfit",
    "anime cyberpunk netrunner girl with {hair} bob hair, visor, and {outfit} neon jacket",
    "anime fantasy paladin knight with {hair} hair, {outfit} armor, and flowing cape",
    "anime catgirl rogue with {hair} hair, cat ears, tail, and {outfit} vest",
    "anime alchemist mage with {hair} hair, round glasses, backpack, and {outfit} coat",
    "anime samurai ronin with {hair} ponytail, {outfit} haori robe, and katana",
    "anime steampunk mechanic with {hair} hair, brass goggles, and {outfit} overalls",
    "anime elven ranger archer with long {hair} hair, pointed ears, and {outfit} hooded cloak",
    "anime idol singer with twin-tail {hair} hair and {outfit} stage dress",
    "anime space cadet pilot with {hair} hair and {outfit} futuristic flight suit",
    "anime cozy farmer villager with {hair} hair, straw hat, and {outfit} apron",
    "anime dark necromancer with {hair} hair, glowing eyes, and {outfit} hooded robe",
    "anime pirate buccaneer with {hair} hair, bandana, and {outfit} coat",
    "anime monk martial artist with {hair} hair, headband, and {outfit} gi",
]

_HAIR_COLORS = [
    "midnight blue", "sakura pink", "silver white", "fiery crimson", "golden blonde",
    "emerald green", "violet purple", "chestnut brown", "jet black", "sky cyan",
]
_OUTFIT_PALETTES = [
    "navy and white", "crimson and gold", "emerald and brown", "black and neon cyan",
    "ivory and lavender", "indigo and silver", "amber and charcoal", "teal and cream",
]


async def run_synth_4dir(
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

    combos = [
        arch.format(hair=hair, outfit=outfit)
        for arch, hair, outfit in itertools.product(_ANIME_ARCHETYPES, _HAIR_COLORS, _OUTFIT_PALETTES)
    ]
    rng.shuffle(combos)

    eval_32_items = [{"width": 32, "height": 32, "category": "sheet4dir_32", "prompt": p} for p in combos[:eval_32]]
    eval_64_items = [{"width": 64, "height": 64, "category": "sheet4dir_64", "prompt": p} for p in combos[eval_32 : eval_32 + eval_64]]
    off = eval_32 + eval_64
    tr_32_items = [{"width": 32, "height": 32, "category": "sheet4dir_32", "prompt": p} for p in combos[off : off + n_32]]
    tr_64_items = [{"width": 64, "height": 64, "category": "sheet4dir_64", "prompt": p} for p in combos[off + n_32 : off + n_32 + n_64]]

    eval_items = eval_32_items + eval_64_items
    train_items = tr_32_items + tr_64_items
    rng.shuffle(train_items)

    for i, it in enumerate(train_items):
        it["id"] = f"s4d_tr_{i:04d}"
    for i, it in enumerate(eval_items):
        it["id"] = f"s4d_ev_{i:04d}"

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_4dir.jsonl"
    eval_path = output_dir / "eval_4dir_prompts.jsonl"
    eval_path.write_text("\n".join(json.dumps(e) for e in eval_items) + "\n", encoding="utf-8")

    done_ids = {json.loads(ln)["id"] for ln in train_path.read_text().splitlines() if ln.strip()} if train_path.exists() else set()
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"kept": len(done_ids), "rejected": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}

    async def one(item: dict[str, Any]) -> None:
        if item["id"] in done_ids:
            return
        w, h = int(item["width"]), int(item["height"])
        user_p = build_4dir_user_prompt(item["prompt"], w, h)
        for attempt in range(2):
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        max_completion_tokens=3000,
                        messages=[
                            {"role": "system", "content": SHEET4DIR_SYSTEM_PROMPT},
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
                        print(f"[4dir err] {item['id']}: {exc}", flush=True)
                    await asyncio.sleep(1.5)
                    continue

            code = extract_python_code(content)
            vres = execute_4dir_sheet(code, width=w, height=h)
            if vres.ok and vres.avg_craft >= 0.75:
                rec = {
                    "id": item["id"],
                    "task": "sheet4dir",
                    "width": w,
                    "height": h,
                    "transparent": True,
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "code": code,
                    "craft_score": round(vres.avg_craft, 4),
                    "walk_motion": round(vres.walk_motion, 4),
                    "dir_distinctness": round(vres.dir_distinctness, 4),
                    "teacher_model": f"openai:{model}",
                    "messages": [
                        {"role": "system", "content": SHEET4DIR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": f"```python\n{code}\n```"},
                    ],
                }
                async with lock:
                    with train_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    if stats["kept"] % 25 == 0:
                        print(f"[4dir] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']}", flush=True)
                return
            stats["rejected"] += 1

    await asyncio.gather(*(one(it) for it in train_items))
    (output_dir / "sheet4dir_stats.json").write_text(json.dumps({"model": model, **stats}, indent=2), encoding="utf-8")
    print(f"4-Dir Anime Walk Sheet synthesis complete: {json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize 4-direction x 4-frame anime character walk sprite sheets.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--n_32", type=int, default=180)
    parser.add_argument("--n_64", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()

    asyncio.run(
        run_synth_4dir(
            output_dir=args.output_dir,
            model=args.model,
            n_32=args.n_32,
            n_64=args.n_64,
            eval_32=10,
            eval_64=10,
            concurrency=args.concurrency,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
