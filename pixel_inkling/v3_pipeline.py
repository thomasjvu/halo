"""Pixel-Inkling v3 Golden Masterpiece Pipeline:
1. CLIP-audits & purifies the existing 2,694-row SFT dataset on GPU (drops low-CLIP visual noise).
2. Synthesizes 500 eval-disjoint compact-loop gpt-6-luna masterpieces (64px landscapes, 128px bosses/scenes,
   32/64 crisp sprites, and zero-occlusion Universal LPC 4-dir RPG rigs).
3. Runs 2-pass Vision-Critique Self-Refinement on low-CLIP training candidates + identity-preserving polish
   pairs, simultaneously upgrading the Golden v3 SFT set AND tripling the Multimodal SFT-VLM dataset to ~600 pairs.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixel_inkling.anim_and_edit import execute_anim_script
from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT, build_canvas_user_prompt
from pixel_inkling.canvas_verifier import verify_canvas_script
from pixel_inkling.codec import render_rgba
from pixel_inkling.lpc_rig import (
    LPC_RIG_SYSTEM_PROMPT,
    build_lpc_rig_user_prompt,
    execute_lpc_rig_script,
)
from pixel_inkling.visual_refine import (
    VISUAL_REFINE_SYSTEM_PROMPT,
    build_visual_refine_user_text,
    render_inspection_png,
)

# ---------------------------------------------------------------------------
# Strict eval-disjoint v3 prompt banks (zero overlap with eval_prompts_55/128/lpc)
# ---------------------------------------------------------------------------

V3_LANDSCAPE_64_BIOMES = [
    ("sunlit Mediterranean cliffside harbor with whitewashed houses, terracotta roofs, bobbing wooden sailboats, and sparkling azure sea", "64_landscape"),
    ("bioluminescent twilight coral reef with glowing brain coral, sea anemones, swaying kelp forests, and schools of tropical fish", "64_landscape"),
    ("dramatic thunderstorm over moss-covered ancient Mayan stepped pyramid with forked lightning, rain streaks, and misty jungle canopy", "64_landscape"),
    ("golden hour autumn Japanese torii gate reflecting in a tranquil koi pond framed by crimson maple trees and stone lanterns", "64_landscape"),
    ("cozy snowed-in alpine train station at dusk with warm glowing windows, steam locomotive, pine forest, and aurora borealis sky", "64_landscape"),
    ("neon-drenched cyberpunk night market alleyway with hanging paper lanterns, steaming ramen stall, wet reflections, and hover-bike", "64_landscape"),
    ("enchanted glowing mushroom cavern with crystal stalactites, underground turquoise waterfall, wooden rope bridge, and floating spores", "64_landscape"),
    ("sun-bleached desert oasis at sunset with palm trees, sandstone archway ruins, camel caravan silhouettes, and purple twilight dunes", "64_landscape"),
    ("floating steampunk sky islands connected by suspension bridges, spinning brass windmills, drifting cumulus clouds, and airship", "64_landscape"),
    ("misty Scottish highland loch at dawn with ruined lakeside stone castle, wooden rowboat, heather hills, and pink sunrise reflection", "64_landscape"),
    ("volcanic obsidian forge fortress perched above glowing lava falls with iron drawbridge, rising embers, and smoky crimson sky", "64_landscape"),
    ("starry midnight lighthouse on rocky coastal cliff sweeping a golden light beam across foaming waves and a distant sailing ship", "64_landscape"),
    ("lush sunken library ruins overgrown with flowering vines, shafts of sunlight breaking through a domed skylight, and mossy bookshelves", "64_landscape"),
    ("bustling medieval cobblestone village square at twilight with half-timbered tavern, glowing market stalls, stone fountain, and warm lantern light", "64_landscape"),
    ("frozen arctic research outpost under vivid emerald northern lights with snowcat vehicle, radio dish, and icy mountain ridge", "64_landscape"),
    ("tranquil cherry blossom riverbank in spring with arched red wooden bridge, drifting pink petals, and snow-capped mountain peak behind", "64_landscape"),
    ("witch's hillside cottage under a giant harvest moon with smoking stone chimney, pumpkin patch, crooked fence, and fluttering bats", "64_landscape"),
    ("deep space orbital dockyard overlooking a ringed gas giant planet with illuminated hangar bays, docking shuttle, and dense starfield", "64_landscape"),
    ("tropical volcano bay at noon with turquoise lagoon, thatched beach huts, palm trees, coral shallows, and wisps of volcanic steam", "64_landscape"),
    ("gothic cathedral courtyard in gentle snowfall with glowing stained-glass rose window, wrought-iron lamp posts, and stone gargoyles", "64_landscape"),
]

V3_LANDSCAPE_LIGHTING = [
    "at crisp golden sunrise with warm rim highlights",
    "under a dramatic violet-amber sunset sky",
    "at starry midnight with glowing lantern reflections",
    "in bright turquoise midday sunlight with puffy clouds",
    "under moody stormy teal skies with bright highlights",
    "in soft pastel dawn mist with atmospheric depth",
    "under glowing twilight skies with rich warm-cool contrast",
    "with crisp 16-bit SNES dithered sky gradients and clear foreground silhouette",
]

V3_128_BOSSES = [
    "colossal 16-bit JRPG ironclock mechanical dragon boss with brass gears, glowing sapphire chest reactor, and articulated plated wings",
    "ancient obsidian lich king boss floating on a runic throne with tattered royal crimson cloak, horned bone crown, and dual emerald soul orbs",
    "giant bioluminescent abyssal kraken boss rising from dark swirling waves with glowing cyan suction cups, golden crown, and trident",
    "armored celestial seraphim paladin boss with six radiant golden feathered wings, halo crest, and blazing twin broadswords",
    "volcanic magma colossus golem boss with cracked basalt torso, glowing molten lava veins, obsidian shoulder spikes, and flaming fists",
    "cyberpunk orbital spider-mech boss with six hydraulic legs, neon magenta optic visor, twin railgun pods, and energy shield core",
    "frostbite glacial wyrm serpent boss coiled around jagged ice crystals with crystalline mane, glowing cyan eyes, and frosty breath",
    "emerald forest ent guardian boss with ancient gnarled oak bark, glowing moss beard, blooming cherry branches, and spirit lantern",
    "crimson samurai oni shogun boss in ornate lacquered kabuto armor with golden crescent crest, billowing war banner, and glowing katana",
    "astral starlight phoenix empress boss with shimmering indigo-to-gold gradient feathers, cosmic tail trails, and orbiting crystal stars",
    "clockwork steampunk sky-galleon dreadnought boss with rotating bronze propellers, glowing furnace core, and broadside cannons",
    "crystalline prism hydra boss with three faceted amethyst-and-cyan heads, rainbow refracted highlights, and jagged crystal collar",
    "sandstorm pharaoh sphinx guardian boss in gilded lapis armor with glowing emerald eyes, sun-disk headdress, and floating stone obelisks",
    "storm-forged thunder valkyrie boss wielding an electrified halberd with crackling blue lightning arcs and billowing silver cape",
    "alchemical plague-mask homunculus boss with brass vial harness, glowing neon-green flasks, and swirling toxic smoke tendrils",
    "deep-sea coral leviathan turtle boss carrying a miniature glowing temple ruin on its shell with turquoise barnacles and kelp",
]

V3_128_SCENES = [
    "16-bit Chrono Trigger style rainy neon Tokyo alley at midnight with glowing red ramen lanterns, puddle reflections, vending machine, and cat",
    "16-bit SNES floating sky sanctuary with marble colonnade, waterfall pouring into clouds, golden sunbeams, and soaring birds",
    "16-bit cozy alchemist shop interior with glowing multi-colored potion shelves, bubbling cauldron, arched stained window, and sleeping cat",
    "16-bit snowy Nordic fjord village at twilight with warm lit timber cabins, moored Viking longships, pine forest, and green aurora sky",
    "16-bit vibrant underwater sunken Atlantis ruins with glowing pearl pillars, coral arches, darting fish, and sunbeams from surface",
    "16-bit bustling steampunk grand central train hall with arched glass roof, brass clockface, billowing steam locomotive, and gas lamps",
    "16-bit autumn maple canyon wooden suspension bridge over a foaming river with glowing stone shrine lanterns and drifting red leaves",
    "16-bit gothic vampire castle balcony overlooking misty moonlit pine mountains with candelabra, red velvet drapes, and stained glass",
    "16-bit sunlit Mediterranean seaside bazaar with striped fabric awnings, fruit crates, terracotta roofs, and sailboats in turquoise bay",
    "16-bit bioluminescent enchanted fairy glade at night with giant glowing blue mushrooms, stone well, fireflies, and moonlit brook",
    "16-bit cyberpunk rooftop noodle bar overlooking holographic skyscrapers, flying traffic lanes, rain streaks, and glowing kanji signs",
    "16-bit desert caravan oasis under the Milky Way with warm campfire, ornate silk tents, date palms, and reflected starlight in pool",
    "16-bit volcanic dwarven forge hall with flowing lava channels, massive anvil, glowing runes on stone pillars, and hanging chain braziers",
    "16-bit tranquil Japanese zen garden courtyard in spring with cherry blossom tree, raked sand ripples, koi bridge, and wooden veranda",
    "16-bit orbital starship bridge viewport overlooking a luminous ringed planet, glowing holo-consoles, and twinkling nebula",
    "16-bit lush treehouse elf village woven into giant redwood canopies with hanging rope bridges, warm leaf lanterns, and misty valley",
]

V3_128_MODIFIERS = [
    "in rich 16-bit SNES RPG art style with strong focal contrast and dithered lighting",
    "with dramatic rim lighting, layered foreground-midground-background depth, and crisp silhouette",
    "with vibrant jewel-tone color ramps, clean dark outlines, and intricate pixel highlights",
    "in studio-grade 16-bit pixel art style with unmistakable subject geometry and rich textures",
    "with warm-vs-cool atmospheric shading, crisp dithering, and high-contrast focal details",
]

V3_SPRITE_SUBJECTS = [
    ("glowing ruby fire sword with ornate golden crossguard and leather grip", 32, True),
    ("faceted sapphire mana potion bottle with cork stopper, glowing liquid, and sparkles", 32, True),
    ("cute plump orange tabby cat wearing a tiny purple wizard hat", 32, True),
    ("retro crimson arcade joystick cabinet with glowing neon screen and buttons", 32, True),
    ("golden royal treasure chest overflowing with emeralds, rubies, and gold coins", 32, True),
    ("chubby frost-blue baby dragon curled around a glowing ice crystal", 32, True),
    ("steaming ramen bowl with narutomaki fishcake, soft-boiled egg, nori, and chopsticks", 32, True),
    ("winged silver valkyrie helmet with azure sapphire brow gem and crisp highlights", 32, True),
    ("enchanted oak wizard staff topped with a levitating glowing amethyst crystal", 32, True),
    ("smiling red-capped toadstool mushroom spirit with leaf cape and lantern", 32, True),
    ("steampunk brass pocket watch with exposed golden gears and glowing cyan dial", 32, True),
    ("fluffy white samoyed puppy wearing a red adventurer bandana", 32, True),
    ("gleaming knight's kite shield with golden phoenix crest and riveted iron rim", 32, True),
    ("neon-cyan holographic sci-fi plasma rifle with glowing energy cells", 32, True),
    ("ancient leather-bound spellbook glowing with floating golden runes", 32, True),
    ("vibrant red-and-gold koi fish leaping through sparkling blue water droplets", 32, True),
    ("detailed 16-bit armored crimson dragon knight holding a blazing greatsword and kite shield", 64, True),
    ("detailed 16-bit steampunk brass airship cruiser with billowing canvas balloon and propellers", 64, True),
    ("detailed 16-bit whimsical witch's mushroom treehouse with glowing windows, chimney, and ladder", 64, True),
    ("detailed 16-bit futuristic cyberpunk sports car with glowing neon cyan underglow and gullwing doors", 64, True),
    ("detailed 16-bit fierce emerald forest dragon coiled around an ancient mossy runestone", 64, True),
    ("detailed 16-bit retro wooden pirate galleon with billowing white sails, skull flag, and cannons", 64, True),
    ("detailed 16-bit cozy steaming Japanese ramen food cart with red lanterns and striped awning", 64, True),
    ("detailed 16-bit ornate medieval stone watchtower with fluttering blue pennant and wooden drawbridge", 64, True),
    ("detailed 16-bit glowing crystal golem guardian with floating amethyst shards and golden runes", 64, True),
    ("detailed 16-bit adorable red panda alchemist carrying glowing potion flasks and leather satchel", 64, True),
]

V3_SPRITE_STYLES = [
    "classic 16-bit SNES style",
    "vibrant GBA pixel-art style",
    "crisp indie roguelike style",
    "luminous fantasy RPG icon style",
]

V3_LPC_HEROES = [
    "crimson-haired samurai ronin in indigo kimono with katana and drifting cherry blossom petals",
    "azure-haired celestial star mage in royal navy robe with crystal staff and orbiting golden stars",
    "emerald-haired forest ranger girl in hooded moss cloak with spear and swirling green fireflies",
    "silver-haired frost paladin in steel plate armor with blue cape, glowsword, and falling snowflakes",
    "obsidian-haired shadow assassin in dark trench coat with twin daggers and rising violet shadow wisps",
    "amber-haired steampunk mechanic with goggles, brass leather vest, saber, and warm steam puffs",
    "violet-haired gothic vampire noble in formal frock jacket with rapier and drifting crimson embers",
    "honey-blonde royal knight in gilded armor with crimson cape, crusader shield, and holy sunbeam sparkles",
    "neon-cyan bob-haired cyberpunk netrunner with dark shades, black coat, energy blade, and holo-sparks",
    "snow-white haired shrine maiden in crimson-ivory kimono with staff and glowing sacred talisman motes",
    "flame-orange spiky-haired berserker in fur-trimmed armor with waraxe and rising magma sparks",
    "teal-haired ocean corsair captain with pirate bandana, coat, cutlass, and sparkling sea-foam droplets",
    "rose-pink braided valkyrie warrior in silver-gold armor with white cape, spear, and radiant feather motes",
    "mint-green haired arcane scholar with round glasses, cardigan, spell staff, and floating cyan runes",
    "golden-haired desert nomad prince in ivory-turquoise robe with scimitar and shimmering golden sand motes",
    "midnight-blue haired necromancer with skeleton hood, dark cloak, death scythe, and eerie soul flames",
]

V3_LPC_VFX_SUFFIXES = [
    "with a crisp arcane magic circle beneath feet",
    "with glowing elemental embers rising from the ground",
    "with swirling starry halo sparks around the edges",
    "with frosty crystal motes drifting past the boots",
    "with shimmering emerald healing sparkles near feet",
]


def _load_frozen_eval_prompts() -> set[str]:
    eval_dir = Path(__file__).resolve().parent / "eval_banks"
    frozen: set[str] = set()
    for fname in ("eval_prompts_55.jsonl", "eval_prompts_128.jsonl", "eval_prompts_lpc.jsonl"):
        p = eval_dir / fname
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    frozen.add(json.loads(ln)["prompt"].strip().lower())
    return frozen


def _render_row_for_clip(row: dict[str, Any]) -> tuple[Image.Image | None, str]:
    task = row.get("task", "static")
    w, h = int(row.get("width", 64)), int(row.get("height", 64))
    transparent = bool(row.get("transparent", True))
    code = row.get("code", "")
    if not code and row.get("messages"):
        code = extract_python_code(row["messages"][-1]["content"])
    prompt = row.get("prompt", "")

    if task == "animate":
        ares = execute_anim_script(code, width=w, height=h, transparent=transparent)
        if not ares.ok or not ares.frames:
            return None, prompt
        arr = np.asarray(ares.frames[0], dtype=np.uint8)
        return render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128)), prompt

    if task == "lpc_rig":
        lres = execute_lpc_rig_script(code)
        if not lres.ok or not lres.frames_by_dir:
            return None, prompt
        arr = np.asarray(lres.frames_by_dir["down"][0], dtype=np.uint8)
        return render_rgba(arr, scale=4, background=(128, 128, 128)), f"16-bit pixel art RPG character sprite: {prompt}"

    res, _ = verify_canvas_script(code, width=w, height=h, transparent=transparent)
    if not res.ok or res.image is None:
        return None, prompt
    arr = np.asarray(res.image, dtype=np.uint8)
    return render_rgba(arr, scale=max(1, 256 // max(w, h)), background=(128, 128, 128)), prompt


def run_clip_audit(input_jsonl: Path, output_scored_jsonl: Path, output_purified_jsonl: Path) -> None:
    import torch  # noqa: PLC0415

    from pixel_inkling.eval_pixel_inkling import CLIPScorer  # noqa: PLC0415

    rows = [json.loads(ln) for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    scored: list[dict[str, Any]] = []
    by_bucket: dict[str, list[float]] = defaultdict(list)

    for i, row in enumerate(rows):
        img, clip_prompt = _render_row_for_clip(row)
        cval = float(scorer.score(img, clip_prompt)) if img is not None else 0.0
        row_out = dict(row)
        row_out["clip_score"] = round(cval, 4)
        code = row.get("code", "") or extract_python_code(row["messages"][-1]["content"])
        row_out["code_lines"] = len(code.splitlines())
        scored.append(row_out)

        bucket = f"{row.get('task', 'static')}_{row.get('width', 64)}_{row.get('teacher_model', 'unk')}"
        by_bucket[bucket].append(cval)
        if (i + 1) % 300 == 0 or (i + 1) == len(rows):
            print(f"[clip audit {i+1}/{len(rows)}] mean_clip={np.mean([r['clip_score'] for r in scored]):.4f}", flush=True)

    output_scored_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_scored_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in scored) + "\n", encoding="utf-8")

    # Purify: drop low-CLIP visual noise + overly verbose scripts (>88 lines) that teach truncation
    purified: list[dict[str, Any]] = []
    dropped_counts: dict[str, int] = defaultdict(int)
    for r in scored:
        task = r.get("task", "static")
        w = int(r.get("width", 64))
        cval = float(r["clip_score"])
        lines = int(r["code_lines"])
        teacher = str(r.get("teacher_model", ""))

        # Minimum CLIP quality gate by task/resolution
        if task == "static" and w <= 32:
            min_clip = 0.56
        elif task == "static" and w == 64:
            min_clip = 0.54 if "gpt-6-luna" not in teacher else 0.48
        elif task == "static" and w >= 128:
            min_clip = 0.44
        elif task == "lpc_rig":
            min_clip = 0.46
        else:
            min_clip = 0.46

        max_lines = 110 if w >= 128 else 86
        if cval < min_clip:
            dropped_counts[f"low_clip_{task}_{w}"] += 1
            continue
        if lines > max_lines:
            dropped_counts[f"too_long_{task}_{w}"] += 1
            continue
        purified.append(r)

    output_purified_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in purified) + "\n", encoding="utf-8")
    summary = {
        "total_in": len(rows),
        "purified_out": len(purified),
        "dropped_total": len(rows) - len(purified),
        "dropped_reasons": dict(dropped_counts),
        "mean_clip_before": round(float(np.mean([r["clip_score"] for r in scored])), 4),
        "mean_clip_after": round(float(np.mean([r["clip_score"] for r in purified])), 4) if purified else 0.0,
        "by_bucket": {k: {"n": len(v), "mean_clip": round(float(np.mean(v)), 4)} for k, v in sorted(by_bucket.items())},
    }
    output_purified_jsonl.with_suffix(".stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


async def _call_gpt_luna_text(
    client: Any,
    model: str,
    system: str,
    user: str,
    max_tokens: int = 4500,
) -> str:
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_completion_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


async def _call_gpt_luna_vision(
    client: Any,
    model: str,
    system: str,
    user_text: str,
    img: Image.Image,
    max_tokens: int = 4500,
) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        max_completion_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


async def run_synth_v3(
    output_jsonl: Path,
    model: str = "gpt-6-luna",
    n_land64: int = 160,
    n_128: int = 160,
    n_sprites: int = 100,
    n_lpc: int = 80,
    concurrency: int = 24,
    seed: int = 2026,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required")
    client = AsyncOpenAI(api_key=api_key, timeout=180.0)
    rng = random.Random(seed)
    frozen_eval = _load_frozen_eval_prompts()

    jobs: list[dict[str, Any]] = []
    seen_prompts: set[str] = set(frozen_eval)

    # 1. Hard 64x64 landscapes (compact loops <= 65 lines)
    for i in range(n_land64):
        biome, cat = V3_LANDSCAPE_64_BIOMES[i % len(V3_LANDSCAPE_64_BIOMES)]
        light = V3_LANDSCAPE_LIGHTING[(i // len(V3_LANDSCAPE_64_BIOMES) + rng.randint(0, 7)) % len(V3_LANDSCAPE_LIGHTING)]
        prompt = f"{biome}, {light}"
        if prompt.lower() in seen_prompts:
            prompt = f"{biome}, {light} (variant {i})"
        seen_prompts.add(prompt.lower())
        jobs.append({"id": f"v3_land64_{i:04d}", "task": "static", "category": cat, "width": 64, "height": 64, "transparent": False, "prompt": prompt})

    # 2. 128x128 bosses & scenes
    for i in range(n_128):
        is_boss = i % 2 == 0
        pool = V3_128_BOSSES if is_boss else V3_128_SCENES
        subj = pool[(i // 2) % len(pool)]
        mod = V3_128_MODIFIERS[(i // (2 * len(pool)) + rng.randint(0, 4)) % len(V3_128_MODIFIERS)]
        prompt = f"{subj}, {mod}"
        if prompt.lower() in seen_prompts:
            prompt = f"{subj}, {mod} #{i}"
        seen_prompts.add(prompt.lower())
        jobs.append({
            "id": f"v3_128_{i:04d}",
            "task": "static",
            "category": "128_boss" if is_boss else "128_scene",
            "width": 128,
            "height": 128,
            "transparent": is_boss,
            "prompt": prompt,
        })

    # 3. Crisp 32x32 & 64x64 iconic sprites
    for i in range(n_sprites):
        subj, sz, tr = V3_SPRITE_SUBJECTS[i % len(V3_SPRITE_SUBJECTS)]
        st = V3_SPRITE_STYLES[(i // len(V3_SPRITE_SUBJECTS)) % len(V3_SPRITE_STYLES)]
        prompt = f"{subj}, {st}"
        if prompt.lower() in seen_prompts:
            prompt = f"{subj}, {st} (edition {i})"
        seen_prompts.add(prompt.lower())
        jobs.append({
            "id": f"v3_spr_{i:04d}",
            "task": "static",
            "category": f"{sz}_sprite" if sz == 64 else "32_item",
            "width": sz,
            "height": sz,
            "transparent": tr,
            "prompt": prompt,
        })

    # 4. Zero-occlusion Universal LPC 4-dir RPG rigs
    for i in range(n_lpc):
        hero = V3_LPC_HEROES[i % len(V3_LPC_HEROES)]
        vfx = V3_LPC_VFX_SUFFIXES[(i // len(V3_LPC_HEROES)) % len(V3_LPC_VFX_SUFFIXES)]
        prompt = f"{hero}, {vfx}"
        if prompt.lower() in seen_prompts:
            prompt = f"{hero}, {vfx} ({i})"
        seen_prompts.add(prompt.lower())
        jobs.append({
            "id": f"v3_lpc_{i:04d}",
            "task": "lpc_rig",
            "category": "lpc_rig",
            "width": 64,
            "height": 64,
            "transparent": True,
            "prompt": prompt,
        })

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if output_jsonl.exists():
        for ln in output_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])
    pending = [j for j in jobs if j["id"] not in done_ids]
    print(f"Synthesizing {len(pending)}/{len(jobs)} v3 Golden Masterpiece items via {model}...", flush=True)

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"kept": len(done_ids), "rejected": 0, "errors": 0}

    compact_hint = (
        "\n\nSTYLE & COMPACTNESS REQUIREMENTS (STRICT):\n"
        "- Write clean, concise Python using `for` loops for repeated patterns (stars, windows, trees, waves, bricks, sparkles).\n"
        "- Keep total code under 65 lines (under 85 lines for 128x128) while maximizing unmistakable visual richness, 3-tone shading ramps, dithering, and crisp silhouettes.\n"
        "- NEVER pass unused arguments like `t` into `c.compose_rpg_character(...)`.\n"
        "- Output ONLY a single ```python ... ``` code block."
    )

    async def one(job: dict[str, Any]) -> None:
        task = job["task"]
        w, h, tr = int(job["width"]), int(job["height"]), bool(job["transparent"])
        prompt = job["prompt"]

        if task == "lpc_rig":
            sys_p = LPC_RIG_SYSTEM_PROMPT
            usr_p = build_lpc_rig_user_prompt(prompt)
            # Training message stays cleanly aligned with eval prompt (no extra hint leakage)
            train_usr_p = usr_p
            gen_usr_p = usr_p + "\nRemember: NEVER pass `t` to `c.compose_rpg_character(...)`, draw aura/shadow BEFORE `compose_rpg_character`, and keep body/face occlusion <= 4%."
        else:
            sys_p = CANVAS_SYSTEM_PROMPT
            train_usr_p = build_canvas_user_prompt(prompt, w, h, tr)
            gen_usr_p = train_usr_p + compact_hint

        async with sem:
            for attempt in range(2):
                try:
                    raw = await _call_gpt_luna_text(
                        client,
                        model,
                        sys_p,
                        gen_usr_p,
                        max_tokens=5500 if w >= 128 else 4200,
                    )
                except Exception as exc:
                    stats["errors"] += 1
                    if attempt == 1:
                        print(f"[v3 synth err] {job['id']}: {exc}", flush=True)
                    await asyncio.sleep(2.0)
                    continue

                code = extract_python_code(raw)
                n_lines = len(code.splitlines())
                if task == "lpc_rig":
                    lres = execute_lpc_rig_script(code)
                    if not lres.ok:
                        continue
                    craft = min(1.0, 0.7 + 0.03 * lres.vfx_ops)
                else:
                    if n_lines > (105 if w >= 128 else 78):
                        continue
                    res, m = verify_canvas_script(code, width=w, height=h, transparent=tr)
                    if not res.ok or m.craft_score < 0.78 or m.palette_colors < (8 if w >= 64 else 6):
                        continue
                    craft = float(m.craft_score)

                record = {
                    "id": job["id"],
                    "task": task,
                    "width": w,
                    "height": h,
                    "transparent": tr,
                    "category": job["category"],
                    "prompt": prompt,
                    "code": code,
                    "craft_score": round(craft, 4),
                    "teacher_model": model,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": train_usr_p},
                        {"role": "assistant", "content": f"```python\n{code}\n```"},
                    ],
                }
                async with lock:
                    with output_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stats["kept"] += 1
                    if stats["kept"] % 25 == 0:
                        print(f"[v3 synth] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']}", flush=True)
                return
            stats["rejected"] += 1

    await asyncio.gather(*(one(j) for j in pending))
    output_jsonl.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"v3 Golden Masterpiece synthesis complete: {json.dumps(stats)}", flush=True)


async def _vision_refine_candidates(
    candidates: list[dict[str, Any]],
    model: str,
    img_dir: Path,
    concurrency: int = 20,
) -> list[dict[str, Any]]:
    from openai import AsyncOpenAI  # noqa: PLC0415

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required")
    client = AsyncOpenAI(api_key=api_key, timeout=180.0)
    sem = asyncio.Semaphore(concurrency)
    out: list[dict[str, Any]] = []
    lock = asyncio.Lock()

    async def refine_one(idx: int, row: dict[str, Any]) -> None:
        w, h = int(row["width"]), int(row["height"])
        tr = bool(row.get("transparent", True))
        prompt = row["prompt"]
        t1_code = row["code"]
        res1, m1 = verify_canvas_script(t1_code, width=w, height=h, transparent=tr)
        if not res1.ok or res1.image is None:
            return
        insp_img = render_inspection_png(res1.image, w, h)
        user_text = build_visual_refine_user_text(prompt, w, h, tr, t1_code, error="")
        gen_user_text = user_text + (
            "\n\nGOAL: Make the Turn-2 render unmistakably recognizable, richly shaded, and compact (under 75 lines, using loops). "
            "If Turn-1 is already strong, preserve its silhouette and add refined highlights, shading depth, and crisp micro-details without breaking anything."
        )
        async with sem:
            try:
                raw = await _call_gpt_luna_vision(
                    client, model, VISUAL_REFINE_SYSTEM_PROMPT, gen_user_text, insp_img, max_tokens=5000
                )
            except Exception as exc:
                print(f"[v3 vref err] {row['id']}: {exc}", flush=True)
                return
            t2_code = extract_python_code(raw)
            if len(t2_code.splitlines()) > (105 if w >= 128 else 82):
                return
            res2, m2 = verify_canvas_script(t2_code, width=w, height=h, transparent=tr)
            if not res2.ok or res2.image is None or m2.craft_score < 0.78:
                return
            critique = raw.split("```", 1)[0].strip()
            if not critique:
                critique = "Visual critique: Refined silhouette clarity, shading ramps, and focal detail."
            img_path = img_dir / f"v3_vref_{idx:04d}_{row['id']}.png"
            insp_img.save(img_path)
            async with lock:
                out.append({
                    "row": row,
                    "t1_craft": float(m1.craft_score),
                    "t2_craft": float(m2.craft_score),
                    "t2_code": t2_code,
                    "critique": critique,
                    "img_path": str(img_path),
                    "train_user_text": user_text,
                    "assistant_text": f"{critique}\n\n```python\n{t2_code}\n```",
                })
                if len(out) % 25 == 0:
                    print(f"[v3 vref] generated {len(out)}/{len(candidates)} Turn-2 vision upgrades", flush=True)

    await asyncio.gather(*(refine_one(i, r) for i, r in enumerate(candidates)))
    return out


def run_build_v3_golden_and_vlm(
    purified_old_jsonl: Path,
    new_v3_jsonl: Path,
    existing_vlm_jsonl: Path,
    output_sft_v3: Path,
    output_vlm_v3: Path,
    vlm_img_dir: Path,
    model: str = "gpt-6-luna",
    n_vision_upgrades: int = 360,
    seed: int = 42,
) -> None:
    import torch  # noqa: PLC0415

    from pixel_inkling.eval_pixel_inkling import CLIPScorer  # noqa: PLC0415

    rng = random.Random(seed)
    scorer = CLIPScorer(device="cuda" if torch.cuda.is_available() else "cpu")

    raw_old = [json.loads(ln) for ln in purified_old_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    old_rows = [
        r
        for r in raw_old
        if float(r.get("clip_score", 0.7)) >= (0.62 if r.get("task", "static") == "static" and int(r.get("width", 64)) <= 64 else 0.52)
        and len(r.get("code", "") or "") <= (7800 if int(r.get("width", 64)) >= 128 else 4800)
    ]
    new_rows = [json.loads(ln) for ln in new_v3_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Score all new v3 rows with CLIP ViT-L/14-336
    for r in new_rows:
        img, clip_prompt = _render_row_for_clip(r)
        r["clip_score"] = round(float(scorer.score(img, clip_prompt)), 4) if img is not None else 0.0
    print(
        f"New v3 rows ({len(new_rows)}) Pass-1 mean CLIP = {np.mean([r['clip_score'] for r in new_rows]):.4f}",
        flush=True,
    )

    # Select candidates for 2-Pass Vision-Critique self-refinement:
    # 75% lowest-CLIP static items from new_v3 + hard 64/128 old rows, 25% already-strong items (identity-preserving polish!)
    static_new = [r for r in new_rows if r.get("task") == "static"]
    static_new_sorted = sorted(static_new, key=lambda x: x["clip_score"])
    n_low = int(n_vision_upgrades * 0.75)
    n_polish = n_vision_upgrades - n_low
    cands = static_new_sorted[:n_low] + static_new_sorted[-n_polish:]
    # Deduplicate by id
    seen = set()
    uniq_cands = []
    for c in cands:
        if c["id"] not in seen:
            seen.add(c["id"])
            uniq_cands.append(c)

    vlm_img_dir.mkdir(parents=True, exist_ok=True)
    upgrades = asyncio.run(_vision_refine_candidates(uniq_cands, model=model, img_dir=vlm_img_dir))

    # CLIP-verify every Turn-2 upgrade and keep strictly better (or high-CLIP polish >= 0.74)!
    upgraded_by_id: dict[str, dict[str, Any]] = {}
    new_vlm_rows: list[dict[str, Any]] = []
    t1_clips, t2_clips = [], []

    for up in upgrades:
        row = up["row"]
        w, h, tr = int(row["width"]), int(row["height"]), bool(row.get("transparent", True))
        t1_clip = float(row["clip_score"])
        res2, _ = verify_canvas_script(up["t2_code"], width=w, height=h, transparent=tr)
        if not res2.ok or res2.image is None:
            continue
        arr2 = np.asarray(res2.image, dtype=np.uint8)
        rgb2 = render_rgba(arr2, scale=max(1, 256 // max(w, h)), background=(128, 128, 128))
        t2_clip = float(scorer.score(rgb2, row["prompt"]))

        improved = t2_clip >= t1_clip + 0.015
        polish_ok = t1_clip >= 0.72 and t2_clip >= t1_clip - 0.015 and up["t2_craft"] >= up["t1_craft"] - 0.02
        if not (improved or polish_ok):
            continue

        t1_clips.append(t1_clip)
        t2_clips.append(t2_clip)

        # Save into Halo Native SFT-VLM dataset
        new_vlm_rows.append({
            "id": f"v3_vlm_{row['id']}",
            "width": w,
            "height": h,
            "prompt": row["prompt"],
            "t1_clip": round(t1_clip, 4),
            "t2_clip": round(t2_clip, 4),
            "messages": [
                {"role": "system", "content": VISUAL_REFINE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": up["img_path"]},
                        {"type": "text", "text": up["train_user_text"]},
                    ],
                },
                {"role": "assistant", "content": up["assistant_text"]},
            ],
        })

        # Upgrade the SFT row itself whenever Turn-2 strictly beat Turn-1!
        if t2_clip > t1_clip:
            new_r = dict(row)
            new_r["code"] = up["t2_code"]
            new_r["clip_score"] = round(t2_clip, 4)
            new_r["craft_score"] = round(up["t2_craft"], 4)
            new_r["messages"] = [
                row["messages"][0],
                row["messages"][1],
                {"role": "assistant", "content": f"```python\n{up['t2_code']}\n```"},
            ]
            upgraded_by_id[row["id"]] = new_r

    # Combine purified old rows + upgraded new v3 rows (keeping only high-CLIP new rows!)
    final_new: list[dict[str, Any]] = []
    for r in new_rows:
        r_best = upgraded_by_id.get(r["id"], r)
        min_c = 0.48 if (r_best.get("task") == "lpc_rig" or int(r_best.get("width", 64)) >= 128) else 0.56
        if float(r_best.get("clip_score", 0.0)) >= min_c:
            final_new.append(r_best)

    # Upsample high-value v3 64_landscape, 128px, and LPC rig rows 2x so Stage-1 v3 SFT shifts decisively toward them!
    sft_v3: list[dict[str, Any]] = list(old_rows)
    for r in final_new:
        sft_v3.append(r)
        if r.get("category") in ("64_landscape", "128_boss", "128_scene", "lpc_rig"):
            sft_v3.append(r)
    rng.shuffle(sft_v3)

    # Merge existing VLM pairs + new CLIP-verified v3 VLM pairs
    old_vlm = [json.loads(ln) for ln in existing_vlm_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()] if existing_vlm_jsonl.exists() else []
    vlm_v3 = old_vlm + new_vlm_rows
    rng.shuffle(vlm_v3)

    output_sft_v3.parent.mkdir(parents=True, exist_ok=True)
    output_sft_v3.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_v3) + "\n", encoding="utf-8")
    output_vlm_v3.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in vlm_v3) + "\n", encoding="utf-8")

    stats = {
        "purified_old_rows": len(old_rows),
        "new_v3_kept_rows": len(final_new),
        "new_v3_vision_upgraded": len(upgraded_by_id),
        "total_sft_v3_rows": len(sft_v3),
        "mean_sft_v3_clip": round(float(np.mean([float(r.get("clip_score", 0.0)) for r in sft_v3])), 4),
        "old_vlm_pairs": len(old_vlm),
        "new_v3_vlm_pairs": len(new_vlm_rows),
        "total_vlm_v3_pairs": len(vlm_v3),
        "vlm_t1_mean_clip": round(float(np.mean(t1_clips)), 4) if t1_clips else 0.0,
        "vlm_t2_mean_clip": round(float(np.mean(t2_clips)), 4) if t2_clips else 0.0,
    }
    output_sft_v3.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Built v3 Golden SFT + Multimodal VLM datasets:\n{json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pixel-Inkling v3 Golden Masterpiece Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("clip_audit")
    p_aud.add_argument("--input_jsonl", type=Path, required=True)
    p_aud.add_argument("--output_scored", type=Path, required=True)
    p_aud.add_argument("--output_purified", type=Path, required=True)

    p_syn = sub.add_parser("synth_v3")
    p_syn.add_argument("--output_jsonl", type=Path, required=True)
    p_syn.add_argument("--model", type=str, default="gpt-6-luna")
    p_syn.add_argument("--n_land64", type=int, default=160)
    p_syn.add_argument("--n_128", type=int, default=160)
    p_syn.add_argument("--n_sprites", type=int, default=100)
    p_syn.add_argument("--n_lpc", type=int, default=80)
    p_syn.add_argument("--concurrency", type=int, default=24)

    p_bld = sub.add_parser("build_golden_vlm")
    p_bld.add_argument("--purified_old", type=Path, required=True)
    p_bld.add_argument("--new_v3", type=Path, required=True)
    p_bld.add_argument("--existing_vlm", type=Path, required=True)
    p_bld.add_argument("--output_sft_v3", type=Path, required=True)
    p_bld.add_argument("--output_vlm_v3", type=Path, required=True)
    p_bld.add_argument("--vlm_img_dir", type=Path, required=True)
    p_bld.add_argument("--model", type=str, default="gpt-6-luna")
    p_bld.add_argument("--n_vision_upgrades", type=int, default=360)

    args = parser.parse_args()
    if args.cmd == "clip_audit":
        run_clip_audit(args.input_jsonl, args.output_scored, args.output_purified)
    elif args.cmd == "synth_v3":
        asyncio.run(
            run_synth_v3(
                args.output_jsonl,
                model=args.model,
                n_land64=args.n_land64,
                n_128=args.n_128,
                n_sprites=args.n_sprites,
                n_lpc=args.n_lpc,
                concurrency=args.concurrency,
            )
        )
    elif args.cmd == "build_golden_vlm":
        run_build_v3_golden_and_vlm(
            args.purified_old,
            args.new_v3,
            args.existing_vlm,
            args.output_sft_v3,
            args.output_vlm_v3,
            args.vlm_img_dir,
            model=args.model,
            n_vision_upgrades=args.n_vision_upgrades,
        )


if __name__ == "__main__":
    main()
