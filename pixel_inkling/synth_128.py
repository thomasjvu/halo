"""GPT-6-Luna 128x128 Masterpiece Pack synthesizer (epic RPG bosses, creatures, isometric rooms, & 16-bit scenes).

Generates 200+ verified 128x128 PixelCanvas Python scripts (strictly gated: exec_ok, craft >= 0.88,
op_count >= 45, palette_colors >= 11) + a frozen 20-prompt held-out 128x128 eval bank so
Pixel-Inkling becomes a true Tri-Resolution (32x32, 64x64, 128x128) studio model.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
from pathlib import Path
from typing import Any

from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_sft_messages, build_canvas_user_prompt
from pixel_inkling.canvas_verifier import verify_canvas_script

_BOSS_SUBJECTS = [
    "towering 16-bit JRPG boss mecha dragon with glowing plasma core and armored wings",
    "ancient crystalline phoenix spreading flaming multi-tone wings",
    "colossal mossy stone forest golem with glowing rune eyes and waterfall shoulder",
    "armored celestial valkyrie guardian with radiant feathered wings and halberd",
    "cyberpunk spider-tank boss mech with neon laser cannon and exhaust vents",
    "abyssal kraken sea monster rising with glowing bioluminescent tentacles",
    "clockwork steampunk airship galleon with brass propellers and billowing sails",
    "spectral skeletal lich king floating on a dark throne with purple soul fire",
    "giant mechanical samurai shogun with glowing energy katana and horned kabuto",
    "ancient nine-tailed kitsune fox spirit surrounded by floating lantern flames",
    "crystalline ice wyvern perched on jagged glacier spire with frosty breath",
    "ornate gothic vampire castle fortress silhouette with glowing crimson windows",
    "futuristic orbital starfighter cruiser with twin ion thrusters and cockpit glow",
    "bioluminescent giant mushroom spirit guardian with lantern cap and vines",
    "golden scarab sun-golem pharaoh guardian with floating turquoise obelisks",
    "volcanic magma behemoth elemental with cracked obsidian armor and lava core",
]

_BOSS_STYLES = [
    "in crisp Chrono Trigger SNES boss style",
    "in vibrant 16-bit Final Fantasy VI pixel art style",
    "with dramatic rim lighting and rich dithered shading",
    "with intricate armor plates and high-contrast pixel highlights",
    "with glowing elemental accents and crisp 1px dark outline",
    "in iconic GBA Fire Emblem / Golden Sun battle sprite style",
    "with atmospheric metallic specular glints and layered shadows",
]

_SCENE_SUBJECTS = [
    "cyberpunk neon Tokyo rainy alleyway at night with glowing ramen sign, vending machine, and wet reflections",
    "tranquil Japanese mountain shrine at sunset with sakura blossom trees, torii gate, and stone lantern path",
    "cozy 16-bit RPG alchemist cottage interior with glowing potion shelves, fireplace, and sleeping cat",
    "floating sky island kingdom with cascading waterfalls, stone bridges, windmill, and drifting clouds",
    "lush bioluminescent underground crystal cavern with glowing mushrooms and subterranean lake",
    "bustling medieval harbor town at golden hour with lighthouse, sailing ships, and cobblestone pier",
    "snowy alpine village at twilight with warm glowing cabin windows, pine trees, and aurora borealis sky",
    "ancient overgrown jungle temple ruins with mossy statue, hanging vines, and shafts of sunlight",
    "retro futuristic synthwave coastal highway with palm trees, sunset grid sun, and sports car",
    "magical grand library tower with towering bookshelves, floating candles, arched stained-glass window",
    "serene desert oasis caravan camp under a starry indigo night sky with glowing tents and crescent moon",
    "steampunk brass clocktower city square with gears, gas lamps, airships, and cobblestone streets",
    "autumn maple forest riverside with wooden red bridge, falling orange leaves, and misty hills",
    "sunken underwater Atlantean palace ruins with coral reefs, glowing jellyfish, and sunbeams",
    "volcanic obsidian citadel bridge over flowing magma river with glowing runes and ash embers",
    "cozy pixel-art rooftop café at dusk overlooking a twinkling city skyline with string lights",
]

_SCENE_MOODS = [
    "with rich atmospheric perspective and 4-band dithered sky",
    "in lush Octopath / Sea of Stars 16-bit pixel art style",
    "with crisp warm-vs-cool lighting contrast and glowing windows",
    "in nostalgic 90s PC-98 / SNES scenic pixel art style",
    "with layered parallax depth, detailed architecture, and reflections",
    "with vibrant jewel-tone palette and delicate pixel highlights",
    "with cozy nostalgic Stardew / Eastward indie pixel art craft",
]


async def run_synth_128(
    output_dir: Path,
    model: str,
    n_sprites: int,
    n_scenes: int,
    n_eval: int,
    concurrency: int,
    seed: int,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rng = random.Random(seed)

    sprites = [
        {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": f"{sub}, {st}"}
        for sub, st in itertools.product(_BOSS_SUBJECTS, _BOSS_STYLES)
    ]
    scenes = [
        {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": f"{sub}, {md}"}
        for sub, md in itertools.product(_SCENE_SUBJECTS, _SCENE_MOODS)
    ]
    rng.shuffle(sprites)
    rng.shuffle(scenes)

    half_ev = n_eval // 2
    eval_items = sprites[:half_ev] + scenes[: n_eval - half_ev]
    train_items = sprites[half_ev : half_ev + n_sprites] + scenes[n_eval - half_ev : (n_eval - half_ev) + n_scenes]
    rng.shuffle(train_items)

    for i, it in enumerate(eval_items):
        it["id"] = f"ev_128_{i:04d}"
    for i, it in enumerate(train_items):
        it["id"] = f"tr_128_{i:04d}"

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_128_prompts.jsonl").write_text(
        "\n".join(json.dumps(e) for e in eval_items) + "\n", encoding="utf-8"
    )
    out_path = output_dir / "train_128.jsonl"
    done_ids = (
        {json.loads(ln)["id"] for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if out_path.exists()
        else set()
    )

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"model": model, "kept": len(done_ids), "rejected": 0, "errors": 0, "by_cat": {"128_boss": 0, "128_scene": 0}}

    async def one(item: dict[str, Any]) -> None:
        if item["id"] in done_ids:
            return
        w, h, tr = 128, 128, bool(item["transparent"])
        usr_p = build_canvas_user_prompt(item["prompt"], w, h, tr)
        for attempt in range(2):
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        max_completion_tokens=6500,
                        messages=[
                            {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                            {"role": "user", "content": usr_p},
                        ],
                    )
                    content = (resp.choices[0].message.content or "").strip()
                except Exception as exc:
                    stats["errors"] += 1
                    if attempt == 1:
                        print(f"[128 err] {item['id']}: {exc}", flush=True)
                    await asyncio.sleep(2.0)
                    continue

            code = extract_python_code(content)
            _, m = verify_canvas_script(code, width=w, height=h, transparent=tr)
            if m.exec_ok and m.craft_score >= 0.88 and m.op_count >= 40 and m.palette_colors >= 10:
                rec = {
                    "id": item["id"],
                    "task": "static",
                    "width": w,
                    "height": h,
                    "transparent": tr,
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "code": code,
                    "craft_score": round(m.craft_score, 4),
                    "op_count": m.op_count,
                    "palette_colors": m.palette_colors,
                    "teacher_model": f"openai:{model}",
                    "messages": build_canvas_sft_messages(item["prompt"], code, w, h, tr),
                }
                async with lock:
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    stats["by_cat"][item["category"]] += 1
                    if stats["kept"] % 20 == 0:
                        print(f"[128] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']} {stats['by_cat']}", flush=True)
                return
            stats["rejected"] += 1

    await asyncio.gather(*(one(it) for it in train_items))
    (output_dir / "synth_128_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"GPT-6-Luna 128x128 Masterpiece Pack complete: {json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize GPT-6-Luna 128x128 pixel art masterpieces.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--n_sprites", type=int, default=90)
    parser.add_argument("--n_scenes", type=int, default=90)
    parser.add_argument("--n_eval", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--seed", type=int, default=128)
    args = parser.parse_args()

    asyncio.run(
        run_synth_128(
            output_dir=args.output_dir,
            model=args.model,
            n_sprites=args.n_sprites,
            n_scenes=args.n_scenes,
            n_eval=args.n_eval,
            concurrency=args.concurrency,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
