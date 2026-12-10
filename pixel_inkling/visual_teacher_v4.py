"""Visual-Loop Artist Teacher Synthesizer for PixelCanvas v2 (Pixel-Inkling v4).

Instead of blind 1-shot code synthesis, this pipeline runs a closed-loop visual art-direction cycle:
  Round 1: Generate initial PixelCanvas v2 script -> execute -> render 4x PNG.
  Round 2: Feed rendered PNG + script back to VLM Art Director -> critique + rewrite script -> render.
  Judge:   Score rendered PNG with a strict Pixel-Art Aesthetic Judge (1-10 + clipart check).
  Round 3: If score < threshold (default 8.0) or flagged as geometric clipart, run one final polish pass.

Produces BOTH:
  1. Single-shot cohesive PixelCanvas v2 SFT dataset (`train_v4_canvas_sft.jsonl`)
  2. Native Vision Self-Refinement SFT pairs (`train_v4_vlm_refine.jsonl` + PNGs)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from pixel_inkling.canvas import execute_canvas_script, extract_python_code
from pixel_inkling.canvas_prompts import (
    CANVAS_V2_SYSTEM_PROMPT,
    build_canvas_user_prompt,
    build_canvas_v2_sft_messages,
)
from pixel_inkling.canvas_verifier import verify_canvas_script


ART_DIRECTOR_SYSTEM = """You are a senior indie-game pixel art director (Celeste, Sea of Stars, Chrono Trigger, Owlboy).
You are reviewing a rendered PixelCanvas v2 pixel-art image alongside the Python script that drew it.

Your job is to transform geometric/amateur drafts into COHESIVE, BEAUTIFUL, STUDIO-GRADE pixel art:
1. Diagnose visual flaws concretely: flat geometric shapes (ovals/boxes/triangles), ugly stick limbs, lifeless 2-dot faces, muddy/clashing colors, harsh 50% checkerboards, empty/flat backgrounds, stiff symmetry, or missing prompt elements.
2. Rewrite the COMPLETE PixelCanvas v2 script to fix EVERY flaw:
   - Use cohesive hue-shifted 3-4 tone ramps (cool shadows, warm highlights).
   - Replace flat shapes with `c.shaded_ellipse`, `c.shaded_poly`, `c.shaded_rect`, `c.cluster` (for foliage/clouds/fur/rocks), and `c.curve` (for organic horns/tails/limbs/branches).
   - Use `c.stamp(x, y, grid, cmap)` for expressive pixel-art eyes, snouts, mouths, runes, windows, crowns, or fine details!
   - Use `c.bayer_gradient_v` for smooth skies/water, `c.glow` for warm/magical light sources + light spill onto adjacent surfaces, `c.rim_light` for crisp silhouette separation, and `c.sel_out()` (selective colored outlines) at the end of transparent sprites.
   - Keep code concise (under 110 lines, zero imports, zero `def` functions).

Output format:
Critique: <1-2 concise sentences of concrete visual fixes>
```python
<complete upgraded PixelCanvas v2 script>
```"""


AESTHETIC_JUDGE_SYSTEM = """You are a harsh, discerning pixel-art critic judging indie-game pixel art sprites and scenes.
Score the image honestly from 1 to 10. DO NOT inflate scores for geometric clipart!
- 1-4: Unrecognizable, broken, or crude MS-Paint clipart (bare ovals/rectangles, 2-dot smiley faces, identical triangle trees, harsh 50% checkerboard striping).
- 5-6: Recognizable subject, but stiff/geometric, flat shading, weak silhouette, or clashing colors.
- 7-8: Genuine cohesive pixel art — organic silhouette, believable shading/lighting, expressive details, harmonious hue-shifted palette, clean composition.
- 9-10: Studio-grade indie game art (Celeste / Sea of Stars / Stardew / Chrono Trigger feel).

Return ONLY strict JSON:
{
  "aesthetic_score": <float 1.0-10.0>,
  "cohesion": <float 1.0-10.0>,
  "prompt_match": <float 1.0-10.0>,
  "is_geometric_clipart": <true|false>,
  "critique": "<1-2 crisp sentences of specific visual flaws to fix next>"
}"""


def _composite_for_vision(img: Image.Image, transparent: bool, target_px: int = 384) -> Image.Image:
    """Upscale with NEAREST and composite transparent sprites onto a subtle soft checker so outlines are visible."""
    w, h = img.size
    scale = max(2, target_px // max(w, h))
    up = img.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)
    if not transparent:
        return up.convert("RGB")
    bg = Image.new("RGBA", up.size, (226, 230, 238, 255))
    # Subtle 16px neutral checker so both dark and light outlines read cleanly
    tile = 16
    px = bg.load()
    for y in range(up.size[1]):
        for x in range(up.size[0]):
            if ((x // tile) + (y // tile)) % 2 == 1:
                px[x, y] = (212, 217, 226, 255)
    bg.alpha_composite(up)
    return bg.convert("RGB")


def _img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _norm_tokens(text: str) -> set[str]:
    stop = {"a", "an", "the", "with", "and", "of", "in", "on", "at", "by", "to", "under", "over", "pixel", "art"}
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in stop}


def load_forbidden_eval_prompts(eval_banks_dir: Path) -> list[tuple[str, set[str]]]:
    forbidden: list[tuple[str, set[str]]] = []
    for p in sorted(eval_banks_dir.glob("fresh_prompts_*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            txt = str(row.get("prompt") or row.get("description") or "").strip()
            if txt:
                forbidden.append((txt.lower(), _norm_tokens(txt)))
    return forbidden


def is_overlapping_eval(prompt: str, forbidden: list[tuple[str, set[str]]]) -> bool:
    low = prompt.strip().lower()
    toks = _norm_tokens(low)
    for f_low, f_toks in forbidden:
        if low == f_low:
            return True
        if toks and f_toks:
            jacc = len(toks & f_toks) / max(1, len(toks | f_toks))
            if jacc >= 0.45:
                return True
    return False


# Rich, fresh artistic prompt pool spanning 32px items, 64px characters/creatures/scenes, and 128px bosses/dioramas.
V4_CURATED_PROMPTS: list[dict[str, Any]] = [
    # Pilot diversity first: 128 boss, 128 scene, 64 sprite, 128 boss, 128 scene, 32 item
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a mossy stone forest golem with glowing amber runes and sprouting ferns on its shoulders"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a cozy lakeside wooden cabin at twilight with warm glowing windows, pine trees, and reflections"},
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a cozy calico cat wizard wearing an oversized starry hat and holding a glowing lantern"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a crystal stag guardian with aurora light shimmering between its antlers"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "an ancient mossy torii gate at the edge of a misty cherry-blossom pond at dawn"},
    {"width": 32, "height": 32, "transparent": True, "category": "32_item", "prompt": "a faceted ruby heart potion in a corked glass phial with gold filigree"},
    # Remaining 128x128 Heroic Creatures & Bosses (transparent)
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a regal snow owl sage wearing a starry indigo cloak and holding a brass astrolabe"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a volcanic salamander knight wielding a glowing magma halberd"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "an ancient clockwork brass dragon with filigree wings and a glowing turquoise core"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a ghostly lantern whale floating with tattered spectral banners and sea stars"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a samurai beetle warlord in lacquered crimson carapace armor with twin katanas"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a mushroom monarch toad sitting on a mossy throne with glowing spore lanterns"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a celestial kitsune spirit with nine glowing white-and-gold tails"},
    {"width": 128, "height": 128, "transparent": True, "category": "128_boss", "prompt": "a deep-sea anglerfish leviathan with bioluminescent teal lures and coral fins"},
    # Remaining 128x128 Atmospheric Scenes (opaque)
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a sunlit Mediterranean cliffside village with terracotta roofs, cypress trees, and deep blue sea"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a rain-slicked neon ramen alley at night with glowing paper lanterns and puddles"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a floating sky-island windmill turning above golden sunset clouds with a cascading waterfall"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a snow-covered alpine train bridge crossing a misty gorge beneath a crescent moon"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a glowing crystal cavern with underground turquoise waterfalls and hanging stalactites"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a quiet lighthouse on basalt sea cliffs sweeping a warm beam across stormy twilight waves"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "an autumn witch cottage tucked inside a giant hollow oak tree with smoking chimney"},
    {"width": 128, "height": 128, "transparent": False, "category": "128_scene", "prompt": "a sunlit botanical greenhouse filled with lush tropical palms, orchids, and glass arches"},
    # Remaining 64x64 Expressive Sprites & Characters (transparent)
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a tiny moss-covered forest spirit holding a glowing dewdrop leaf"},
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a steampunk airship captain fox with brass goggles and a flowing red scarf"},
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a charming enchanted teapot cottage with steam rising from its spout"},
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a brave little frog paladin with a leaf shield and golden needle sword"},
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a glowing amethyst crystal cluster growing out of dark obsidian rock"},
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a vintage mint-green Vespa scooter with a wicker basket of baguettes"},
    {"width": 64, "height": 64, "transparent": True, "category": "64_sprite", "prompt": "a miniature bonsai cherry tree in a glazed cobalt ceramic pot"},
    # 64x64 Cozy Landscapes (opaque)
    {"width": 64, "height": 64, "transparent": False, "category": "64_landscape", "prompt": "a serene mountain lake at golden hour with pine silhouettes and drifting clouds"},
    {"width": 64, "height": 64, "transparent": False, "category": "64_landscape", "prompt": "a moonlit desert dune ridge with glowing campfires and palm silhouettes"},
    # Remaining 32x32 RPG Icons (transparent)
    {"width": 32, "height": 32, "transparent": True, "category": "32_item", "prompt": "a crescent moon silver dagger with a glowing sapphire pommel"},
    {"width": 32, "height": 32, "transparent": True, "category": "32_item", "prompt": "a steaming ceramic matcha cup on a wooden coaster with a cherry petal"},
    {"width": 32, "height": 32, "transparent": True, "category": "32_item", "prompt": "a glowing brass dungeon lantern with warm flickering fire inside"},
    {"width": 32, "height": 32, "transparent": True, "category": "32_item", "prompt": "a mossy ancient spellbook clasped with a glowing emerald jewel"},
]


async def _chat(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_completion_tokens: int = 3500,
    reasoning_effort: str = "low",
    json_mode: bool = False,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_completion_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    last_err = ""
    for attempt in range(5):
        try:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=120.0,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                await asyncio.sleep(min(20.0, 1.5 * (2**attempt)))
                continue
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:
            last_err = str(exc)
            await asyncio.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"OpenAI chat failed after retries: {last_err}")


def _parse_critique_and_code(text: str) -> tuple[str, str]:
    code = extract_python_code(text)
    before = text.split("```", 1)[0].strip()
    critique = re.sub(r"^Critique:\s*", "", before, flags=re.IGNORECASE).strip()
    if not critique:
        critique = "Refined shading, silhouette, hue-shifted palette, and fine pixel details."
    return critique[:400], code


async def _judge_image(
    client: httpx.AsyncClient,
    api_key: str,
    judge_model: str,
    img: Image.Image,
    prompt: str,
    w: int,
    h: int,
    transparent: bool,
) -> dict[str, Any]:
    vis = _composite_for_vision(img, transparent=transparent, target_px=384)
    uri = _img_to_data_uri(vis)
    raw = await _chat(
        client,
        api_key,
        judge_model,
        [
            {"role": "system", "content": AESTHETIC_JUDGE_SYSTEM},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Target prompt ({w}x{h} {'transparent sprite' if transparent else 'scene'}): {prompt}",
                    },
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            },
        ],
        max_completion_tokens=1200,
        reasoning_effort="low",
        json_mode=True,
    )
    try:
        parsed = json.loads(raw)
        return {
            "aesthetic_score": float(parsed.get("aesthetic_score", 5.0)),
            "cohesion": float(parsed.get("cohesion", 5.0)),
            "prompt_match": float(parsed.get("prompt_match", 5.0)),
            "is_geometric_clipart": bool(parsed.get("is_geometric_clipart", False)),
            "critique": str(parsed.get("critique", "")).strip(),
        }
    except Exception:
        return {
            "aesthetic_score": 5.0,
            "cohesion": 5.0,
            "prompt_match": 5.0,
            "is_geometric_clipart": True,
            "critique": "Judge JSON parse fallback.",
        }


async def process_one_prompt(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    api_key: str,
    item: dict[str, Any],
    *,
    artist_model: str,
    judge_model: str,
    max_rounds: int,
    target_score: float,
    img_dir: Path,
) -> dict[str, Any] | None:
    async with sem:
        item_id = item["id"]
        desc = item["prompt"]
        w, h = int(item["width"]), int(item["height"])
        transparent = bool(item.get("transparent", True))

        # --- Round 1: Initial PixelCanvas v2 draft ---
        user_msg = build_canvas_user_prompt(desc, w, h, transparent)
        draft_msgs = [
            {"role": "system", "content": CANVAS_V2_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        raw1 = await _chat(client, api_key, artist_model, draft_msgs, max_completion_tokens=3600, reasoning_effort="low")
        code1 = extract_python_code(raw1)
        res1 = execute_canvas_script(code1, w, h)
        if not res1.ok or res1.image is None:
            # One syntax/runtime self-heal retry
            heal_msgs = draft_msgs + [
                {"role": "assistant", "content": f"```python\n{code1}\n```"},
                {
                    "role": "user",
                    "content": f"That script failed with `{res1.error}`. Fix the bug and return ONLY a valid ```python ... ``` PixelCanvas v2 block.",
                },
            ]
            raw1 = await _chat(client, api_key, artist_model, heal_msgs, max_completion_tokens=3600, reasoning_effort="low")
            code1 = extract_python_code(raw1)
            res1 = execute_canvas_script(code1, w, h)
            if not res1.ok or res1.image is None:
                print(f"[{item_id}] Round 1 failed: {res1.error}", flush=True)
                return None

        j1 = await _judge_image(client, api_key, judge_model, res1.image, desc, w, h, transparent)
        _, v1 = verify_canvas_script(code1, w, h, transparent=transparent)

        history: list[dict[str, Any]] = [
            {
                "round": 1,
                "code": code1,
                "image": res1.image,
                "judge": j1,
                "craft": v1.craft_score,
                "critique_used": "",
            }
        ]

        cur_code = code1
        cur_img = res1.image
        cur_judge = j1

        # --- Rounds 2..max_rounds: Visual Art-Director Critique & Rewrite ---
        for rnd in range(2, max_rounds + 1):
            if cur_judge["aesthetic_score"] >= target_score and not cur_judge["is_geometric_clipart"]:
                break
            vis_uri = _img_to_data_uri(_composite_for_vision(cur_img, transparent=transparent, target_px=384))
            ref_msgs = [
                {"role": "system", "content": ART_DIRECTOR_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Prompt ({w}x{h} {'transparent sprite' if transparent else 'scene'}): {desc}\n"
                                f"Current critic score: {cur_judge['aesthetic_score']:.1f}/10. "
                                f"Critic notes: {cur_judge['critique']}\n\n"
                                f"Current PixelCanvas v2 script:\n```python\n{cur_code}\n```\n\n"
                                "Inspect the rendered image carefully and rewrite the script so it looks genuinely cohesive, expressive, and studio-grade."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": vis_uri}},
                    ],
                },
            ]
            raw_next = await _chat(client, api_key, artist_model, ref_msgs, max_completion_tokens=4200, reasoning_effort="low")
            crit_text, code_next = _parse_critique_and_code(raw_next)
            res_next = execute_canvas_script(code_next, w, h)
            if not res_next.ok or res_next.image is None:
                continue
            j_next = await _judge_image(client, api_key, judge_model, res_next.image, desc, w, h, transparent)
            _, v_next = verify_canvas_script(code_next, w, h, transparent=transparent)
            history.append(
                {
                    "round": rnd,
                    "code": code_next,
                    "image": res_next.image,
                    "judge": j_next,
                    "craft": v_next.craft_score,
                    "critique_used": crit_text,
                }
            )
            if j_next["aesthetic_score"] >= cur_judge["aesthetic_score"]:
                cur_code = code_next
                cur_img = res_next.image
                cur_judge = j_next

        # Pick best round overall
        best = max(history, key=lambda x: (not x["judge"]["is_geometric_clipart"], x["judge"]["aesthetic_score"], x["craft"]))
        draft = history[0]

        img_dir.mkdir(parents=True, exist_ok=True)
        draft_path = img_dir / f"{item_id}_r1.png"
        best_path = img_dir / f"{item_id}_best.png"
        draft["image"].save(draft_path)
        best["image"].save(best_path)

        # Save upscaled side-by-side comparison strip for fast human inspection
        w_s, h_s = _composite_for_vision(draft["image"], transparent, 256).size
        strip = Image.new("RGB", (w_s * 2 + 12, h_s), (245, 247, 251))
        strip.paste(_composite_for_vision(draft["image"], transparent, 256), (0, 0))
        strip.paste(_composite_for_vision(best["image"], transparent, 256), (w_s + 12, 0))
        strip.save(img_dir / f"{item_id}_compare.png")

        print(
            f"[{item_id}] r1={draft['judge']['aesthetic_score']:.1f} (clipart={draft['judge']['is_geometric_clipart']}) "
            f"-> best(r{best['round']})={best['judge']['aesthetic_score']:.1f} (clipart={best['judge']['is_geometric_clipart']}) "
            f"| {desc[:55]}",
            flush=True,
        )

        return {
            "id": item_id,
            "category": item.get("category", "custom"),
            "width": w,
            "height": h,
            "transparent": transparent,
            "prompt": desc,
            "draft_score": draft["judge"]["aesthetic_score"],
            "best_score": best["judge"]["aesthetic_score"],
            "best_round": best["round"],
            "is_geometric_clipart": best["judge"]["is_geometric_clipart"],
            "craft_score": best["craft"],
            "draft_code": draft["code"],
            "best_code": best["code"],
            "critique": best["critique_used"] or draft["judge"]["critique"],
            "draft_image_rel": str(draft_path.name),
            "best_image_rel": str(best_path.name),
            "messages": build_canvas_v2_sft_messages(desc, best["code"], w, h, transparent),
        }


def build_prompt_pool(
    count: int,
    eval_banks_dir: Path,
    extra_sources: list[Path],
    seed: int = 2026,
) -> list[dict[str, Any]]:
    forbidden = load_forbidden_eval_prompts(eval_banks_dir)
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()

    def try_add(row: dict[str, Any]) -> None:
        desc = str(row.get("prompt") or row.get("description") or "").strip()
        if not desc or desc.lower() in seen or is_overlapping_eval(desc, forbidden):
            return
        seen.add(desc.lower())
        pool.append(
            {
                "width": int(row.get("width", 64)),
                "height": int(row.get("height", 64)),
                "transparent": bool(row.get("transparent", True)),
                "category": str(row.get("category", "sprite")),
                "prompt": desc,
            }
        )

    for row in V4_CURATED_PROMPTS:
        try_add(row)

    # Pull diverse additional prompts from existing clean train pools (balanced across 128, 64, 32)
    extra_by_bucket: dict[str, list[dict[str, Any]]] = {"128": [], "64_scene": [], "64_sprite": [], "32": []}
    for src in extra_sources:
        if not src.exists():
            continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("task") not in (None, "", "static"):
                continue
            w = int(r.get("width", 64))
            tr = bool(r.get("transparent", True))
            if w >= 128:
                extra_by_bucket["128"].append(r)
            elif w >= 64 and not tr:
                extra_by_bucket["64_scene"].append(r)
            elif w >= 64:
                extra_by_bucket["64_sprite"].append(r)
            else:
                extra_by_bucket["32"].append(r)

    rng = random.Random(seed)
    for b in extra_by_bucket.values():
        rng.shuffle(b)

    # Round-robin fill with emphasis on 128px and 64px artistic scenes/sprites
    order = ["128", "128", "64_sprite", "64_scene", "32"]
    cursors = {k: 0 for k in extra_by_bucket}
    while len(pool) < count:
        progressed = False
        for k in order:
            if len(pool) >= count:
                break
            bucket = extra_by_bucket[k]
            while cursors[k] < len(bucket):
                cand = bucket[cursors[k]]
                cursors[k] += 1
                before = len(pool)
                try_add(cand)
                if len(pool) > before:
                    progressed = True
                    break
        if not progressed:
            break

    for i, item in enumerate(pool[:count]):
        item["id"] = f"v4_{item['category']}_{i:04d}"
    return pool[:count]


async def run_pipeline(args: argparse.Namespace) -> None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.output_dir / "imgs"
    sft_path = args.output_dir / "train_v4_canvas_sft.jsonl"
    vlm_path = args.output_dir / "train_v4_vlm_refine.jsonl"
    all_path = args.output_dir / "all_v4_records.jsonl"

    extra_sources = [Path(p) for p in args.extra_sources] if args.extra_sources else []
    pool = build_prompt_pool(args.count, args.eval_banks_dir, extra_sources, seed=args.seed)

    # Resume support: skip already-completed IDs
    done_ids: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    if all_path.exists():
        for ln in all_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_ids.add(rec["id"])
                existing_records.append(rec)

    todo = [item for item in pool if item["id"] not in done_ids]
    print(
        f"Visual-Loop Teacher v4: {len(todo)} prompts to generate ({len(done_ids)} resumed) | "
        f"artist={args.artist_model}, judge={args.judge_model}, rounds={args.max_rounds}, conc={args.concurrency}",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.monotonic()
    new_records: list[dict[str, Any]] = []

    async with httpx.AsyncClient() as client:
        tasks = [
            process_one_prompt(
                sem,
                client,
                api_key,
                item,
                artist_model=args.artist_model,
                judge_model=args.judge_model,
                max_rounds=args.max_rounds,
                target_score=args.target_score,
                img_dir=img_dir,
            )
            for item in todo
        ]
        with all_path.open("a", encoding="utf-8") as f_all:
            for coro in asyncio.as_completed(tasks):
                rec = await coro
                if rec is not None:
                    new_records.append(rec)
                    f_all.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f_all.flush()

    all_records = existing_records + new_records

    # Write filtered SFT dataset + VLM self-refinement pairs
    kept_sft = 0
    kept_vlm = 0
    with sft_path.open("w", encoding="utf-8") as f_sft, vlm_path.open("w", encoding="utf-8") as f_vlm:
        for rec in all_records:
            if rec["best_score"] >= args.min_keep_score and not rec["is_geometric_clipart"]:
                f_sft.write(
                    json.dumps(
                        {
                            "id": rec["id"],
                            "task": "static",
                            "category": rec["category"],
                            "width": rec["width"],
                            "height": rec["height"],
                            "transparent": rec["transparent"],
                            "prompt": rec["prompt"],
                            "aesthetic_score": rec["best_score"],
                            "craft_score": rec["craft_score"],
                            "messages": rec["messages"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept_sft += 1

            # Keep VLM self-refinement pair whenever visual loop genuinely upgraded the image
            if (
                rec["best_round"] > 1
                and rec["best_score"] >= max(args.min_keep_score, rec["draft_score"] + 0.4)
                and not rec["is_geometric_clipart"]
            ):
                f_vlm.write(
                    json.dumps(
                        {
                            "id": f"{rec['id']}_refine",
                            "task": "visual_refine_v4",
                            "width": rec["width"],
                            "height": rec["height"],
                            "transparent": rec["transparent"],
                            "prompt": rec["prompt"],
                            "draft_score": rec["draft_score"],
                            "best_score": rec["best_score"],
                            "image_rel": rec["draft_image_rel"],
                            "messages": [
                                {"role": "system", "content": ART_DIRECTOR_SYSTEM},
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image"},
                                        {
                                            "type": "text",
                                            "text": (
                                                f"Prompt ({rec['width']}x{rec['height']} "
                                                f"{'transparent sprite' if rec['transparent'] else 'scene'}): {rec['prompt']}\n\n"
                                                f"Draft PixelCanvas v2 script:\n```python\n{rec['draft_code']}\n```\n\n"
                                                "Critique the rendered draft and rewrite the script into cohesive, studio-grade pixel art."
                                            ),
                                        },
                                    ],
                                },
                                {
                                    "role": "assistant",
                                    "content": f"Critique: {rec['critique']}\n```python\n{rec['best_code']}\n```",
                                },
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept_vlm += 1

    mean_r1 = sum(r["draft_score"] for r in all_records) / max(1, len(all_records))
    mean_best = sum(r["best_score"] for r in all_records) / max(1, len(all_records))
    clipart_r1 = sum(1 for r in all_records if r["draft_score"] < 6.0)
    clipart_best = sum(1 for r in all_records if r["is_geometric_clipart"])
    stats = {
        "total_completed": len(all_records),
        "kept_sft": kept_sft,
        "kept_vlm_refine": kept_vlm,
        "mean_draft_score": round(mean_r1, 3),
        "mean_best_score": round(mean_best, 3),
        "best_clipart_count": clipart_best,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.output_dir / "v4_synth_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nDONE! Stats:\n{json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--artist_model", type=str, default="gpt-6-luna")
    parser.add_argument("--judge_model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--max_rounds", type=int, default=2)
    parser.add_argument("--target_score", type=float, default=7.8)
    parser.add_argument("--min_keep_score", type=float, default=5.8)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--eval_banks_dir",
        type=Path,
        default=Path("/Users/area/white-circle-hackathon/halo-private/pixel_inkling/eval_banks"),
    )
    parser.add_argument("--extra_sources", nargs="*", default=[])
    args = parser.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
