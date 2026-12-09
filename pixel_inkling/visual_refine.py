"""Multimodal Visual Self-Refinement dataset synthesis for Inkling-2-Mini's native vision tower.

Pipeline (zero eval contamination — uses strictly training prompts):
  1. Generate a quick rough Turn-1 PixelCanvas sketch for training prompts (32x32 + 64x64).
  2. Render Turn-1 to a crisp upscaled 256x256 PNG (saved under /mnt/halo/data/pixel_canvas_v1/refine_imgs/).
  3. Feed [Turn-1 PNG] + Turn-1 code + target prompt into OpenAI gpt-5.4-mini Vision to produce:
       - Concise visual critique pointing out pixel-art flaws visible in the rendered image
       - Complete upgraded Turn-2 PixelCanvas Python script
  4. Verify Turn-2 executes cleanly in the PixelCanvas sandbox and strictly improves craft, detail, and palette richness.
  5. Emit Halo-native SFT-VLM JSONL (`{"type": "image", "path": "..."}`) ready for `scripts/training/sft.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_prompts import CANVAS_SYSTEM_PROMPT
from pixel_inkling.canvas_verifier import verify_canvas_script
from pixel_inkling.codec import render_rgba

VISUAL_REFINE_SYSTEM_PROMPT = CANVAS_SYSTEM_PROMPT + """

MULTIMODAL VISUAL SELF-REFINEMENT MODE:
You are inspecting the ACTUAL rendered pixel-art PNG produced by a Turn-1 PixelCanvas script.
1. First write a brief 1–2 sentence `Visual critique:` identifying specific visual flaws you see in the rendered image (flat shading, blocky silhouette, missing iconic details, weak contrast, sparse composition, or clipping).
2. Then write a complete, significantly upgraded ```python ... ``` PixelCanvas script that fixes every flaw with richer multi-tone shading, cleaner proportions, better highlights/dithering, and crisp pixel-art readability."""


def build_visual_refine_user_text(prompt: str, width: int, height: int, transparent: bool, draft_code: str, error: str = "") -> str:
    bg_note = (
        "TRANSPARENT background (do NOT call fill_bg)."
        if transparent
        else "FULL-FRAME opaque background (paint sky/ground with gradient_v/fill_bg)."
    )
    err_note = f"\nTurn-1 Execution Error: {error}\n" if error else ""
    return (
        f"Inspect the rendered Turn-1 pixel art image above for target prompt:\n"
        f"\"{prompt}\" (W={width}, H={height}, {bg_note})\n{err_note}\n"
        f"Turn-1 PixelCanvas code:\n```python\n{draft_code.strip()}\n```\n\n"
        f"Write a short `Visual critique:` of the rendered image, then output an upgraded ```python ... ``` PixelCanvas script."
    )


def _img_to_b64_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_inspection_png(img: Image.Image | None, width: int, height: int) -> Image.Image:
    """Render a crisp 256x256 inspection PNG on a subtle dark-checker studio background."""
    scale = max(2, 256 // max(width, height))
    out_w, out_h = width * scale, height * scale
    bg = Image.new("RGBA", (out_w, out_h), (34, 36, 46, 255))
    arr_bg = np.asarray(bg, dtype=np.uint8).copy()
    tile = 16
    yy, xx = np.indices((out_h, out_w))
    mask = ((xx // tile) + (yy // tile)) % 2 == 1
    arr_bg[mask] = (44, 47, 60, 255)
    canvas = Image.fromarray(arr_bg, mode="RGBA")
    if img is not None:
        fg = img.resize((out_w, out_h), resample=Image.Resampling.NEAREST).convert("RGBA")
        canvas.alpha_composite(fg)
    return canvas.convert("RGB")


async def run_synth_visual_refine(
    source_jsonl: Path,
    output_dir: Path,
    model: str,
    n_items: int,
    concurrency: int,
    seed: int,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rows = [json.loads(ln) for ln in source_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    selected = rows[:n_items]

    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "refine_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "train_vlm_refine.jsonl"

    done_ids = (
        {json.loads(ln)["id"] for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if out_jsonl.exists()
        else set()
    )
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"kept": len(done_ids), "rejected": 0, "errors": 0}

    async def process_one(idx: int, row: dict[str, Any]) -> None:
        item_id = f"vref_{idx:04d}"
        if item_id in done_ids:
            return
        w, h = int(row["width"]), int(row["height"])
        transparent = bool(row.get("transparent", True))
        prompt = row["prompt"]

        # Step 1: Produce a rough, sparse Turn-1 sketch (7-12 simple primitives)
        sketch_prompt = (
            f"Write a VERY rough, minimal first-draft PixelCanvas sketch (W={w}, H={h}, "
            f"{'transparent background' if transparent else 'opaque background'}) of: {prompt}. "
            f"Use only 4–5 colors and 7–11 simple basic primitives (no fine shading or details yet). "
            f"Return only a ```python ... ``` block."
        )
        async with sem:
            try:
                r1 = await client.chat.completions.create(
                    model=model,
                    max_completion_tokens=700,
                    messages=[
                        {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                        {"role": "user", "content": sketch_prompt},
                    ],
                )
                draft_code = extract_python_code((r1.choices[0].message.content or "").strip())
            except Exception as exc:
                stats["errors"] += 1
                print(f"[vref draft err] {item_id}: {exc}", flush=True)
                return

        exec1, m1 = verify_canvas_script(draft_code, width=w, height=h, transparent=transparent)
        if not exec1.ok or exec1.image is None:
            stats["rejected"] += 1
            return

        inspect_img = render_inspection_png(exec1.image, w, h)
        img_path = img_dir / f"{item_id}.png"
        inspect_img.save(img_path, format="PNG")
        data_uri = _img_to_b64_uri(inspect_img)
        user_text = build_visual_refine_user_text(prompt, w, h, transparent, draft_code)

        # Step 2: Vision-guided critique + full PixelCanvas rewrite
        async with sem:
            try:
                r2 = await client.chat.completions.create(
                    model=model,
                    max_completion_tokens=2400,
                    messages=[
                        {"role": "system", "content": VISUAL_REFINE_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_uri}},
                                {"type": "text", "text": user_text},
                            ],
                        },
                    ],
                )
                refined_raw = (r2.choices[0].message.content or "").strip()
            except Exception as exc:
                stats["errors"] += 1
                print(f"[vref vision err] {item_id}: {exc}", flush=True)
                return

        refined_code = extract_python_code(refined_raw)
        exec2, m2 = verify_canvas_script(refined_code, width=w, height=h, transparent=transparent)
        if not exec2.ok or exec2.image is None:
            stats["rejected"] += 1
            return

        # Require genuine visual upgrade: higher craft, more detail ops, richer palette, meaningful pixel delta
        arr1 = np.asarray(exec1.image, dtype=np.uint8)
        arr2 = np.asarray(exec2.image, dtype=np.uint8)
        diff_ratio = float(np.mean(np.any(arr1 != arr2, axis=-1)))
        improved = (
            m2.craft_score >= max(0.84, m1.craft_score + 0.03)
            and m2.op_count >= m1.op_count + 5
            and m2.palette_colors >= m1.palette_colors + 2
            and diff_ratio >= 0.04
        )
        if not improved:
            stats["rejected"] += 1
            return

        # Extract short critique prefix if present, ensure clean formatted assistant message
        critique = ""
        if "```" in refined_raw:
            critique = refined_raw.split("```", 1)[0].strip()
        if not critique.lower().startswith("visual critique:"):
            critique = f"Visual critique: {critique or 'The draft lacks multi-tone shading, crisp silhouette definition, and fine surface highlights; upgrading palette depth and pixel detail.'}"
        assistant_content = f"{critique}\n\n```python\n{refined_code}\n```"

        rec = {
            "id": item_id,
            "task": "vlm_refine",
            "width": w,
            "height": h,
            "transparent": transparent,
            "prompt": prompt,
            "draft_craft": round(m1.craft_score, 4),
            "refined_craft": round(m2.craft_score, 4),
            "draft_ops": m1.op_count,
            "refined_ops": m2.op_count,
            "diff_ratio": round(diff_ratio, 4),
            "image_path": str(img_path),
            "messages": [
                {"role": "system", "content": VISUAL_REFINE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "path": str(img_path)},
                        {"type": "text", "text": user_text},
                    ],
                },
                {"role": "assistant", "content": assistant_content},
            ],
        }
        async with lock:
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["kept"] += 1
            if stats["kept"] % 25 == 0:
                print(f"[vref] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']}", flush=True)

    await asyncio.gather(*(process_one(i, r) for i, r in enumerate(selected)))
    (output_dir / "vlm_refine_stats.json").write_text(json.dumps({"model": model, **stats}, indent=2), encoding="utf-8")
    print(f"Multimodal Visual Self-Refinement synthesis complete: {json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize multimodal visual self-refinement pairs for Inkling-2-Mini.")
    parser.add_argument("--source_jsonl", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--n_items", type=int, default=260)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()

    asyncio.run(
        run_synth_visual_refine(
            source_jsonl=args.source_jsonl,
            output_dir=args.output_dir,
            model=args.model,
            n_items=args.n_items,
            concurrency=args.concurrency,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
