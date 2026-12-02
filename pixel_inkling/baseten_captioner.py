"""Enrich pixel-art sprite captions using Baseten Model APIs (vision-capable open models).

Reads a PX1 JSONL dataset, renders each sprite to a crisp 4x upscaled PNG (data URI),
and calls Baseten's OpenAI-compatible Model API to produce detailed art-direction prompts
(subject, pose/viewpoint, color palette mood, shading/outline style).

Usage:
    export BASETEN_API_KEY=...
    python -m pixel_inkling.baseten_captioner \
        --input_jsonl ./data/pixel_inkling_v1/train_sft.jsonl \
        --output_jsonl ./data/pixel_inkling_v1/train_sft_captioned.jsonl \
        --model "Qwen/Qwen2.5-VL-72B-Instruct" \
        --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from pixel_inkling.codec import decode_px1, render_rgba
from pixel_inkling.prompts import build_sft_text_messages

BASETEN_BASE_URL = "https://inference.baseten.co/v1"

CAPTION_INSTRUCTION = (
    "Describe this pixel art sprite concisely in one rich sentence (12-28 words) "
    "for training a text-to-pixel-art model. Specify the subject, pose or angle, "
    "dominant color palette, and pixel-art shading/outline style. "
    "Do not mention resolution, background transparency, or the words 'pixel art'."
)


def _png_data_uri(px1_text: str, scale: int = 4) -> str | None:
    parsed = decode_px1(px1_text, lenient_render=True)
    if parsed.grid is None:
        return None
    img = render_rgba(parsed.grid, scale=scale, background=(40, 44, 52))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


async def caption_dataset(
    input_jsonl: Path,
    output_jsonl: Path,
    model: str,
    concurrency: int,
    max_items: int | None,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BASETEN_API_KEY environment variable is required.")

    client = AsyncOpenAI(api_key=api_key, base_url=BASETEN_BASE_URL)

    rows = [json.loads(ln) for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_items is not None:
        rows = rows[:max_items]

    # Resume support: skip already captioned IDs.
    done_ids: set[str] = set()
    if output_jsonl.exists():
        for ln in output_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])
        print(f"Resuming: {len(done_ids)} items already captioned in {output_jsonl}")

    sem = asyncio.Semaphore(concurrency)
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0, "failures": 0}
    write_lock = asyncio.Lock()

    async def process_one(row: dict[str, Any]) -> None:
        if row["id"] in done_ids:
            return
        px1 = row["messages"][-1]["content"]
        data_uri = _png_data_uri(px1, scale=4 if row["width"] <= 64 else 2)
        if data_uri is None:
            return

        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    max_tokens=96,
                    temperature=0.3,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": CAPTION_INSTRUCTION},
                                {"type": "image_url", "image_url": {"url": data_uri}},
                            ],
                        }
                    ],
                )
                caption = (resp.choices[0].message.content or "").strip()
                if resp.usage:
                    usage_totals["prompt_tokens"] += resp.usage.prompt_tokens or 0
                    usage_totals["completion_tokens"] += resp.usage.completion_tokens or 0
                usage_totals["requests"] += 1
            except Exception as exc:
                usage_totals["failures"] += 1
                print(f"[warn] {row['id']} failed: {exc}")
                return

        if not caption:
            return

        enriched = {
            **row,
            "baseten_caption": caption,
            "messages": build_sft_text_messages(
                caption=caption,
                px1=px1,
                width=row["width"],
                height=row["height"],
            ),
        }
        async with write_lock:
            output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with output_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    await asyncio.gather(*(process_one(r) for r in rows))
    usage_path = output_jsonl.with_suffix(".baseten_usage.json")
    usage_path.write_text(json.dumps({"model": model, **usage_totals}, indent=2), encoding="utf-8")
    print(f"Baseten captioning finished: {json.dumps(usage_totals, indent=2)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Caption pixel-art sprites via Baseten Model APIs.")
    parser.add_argument("--input_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-72B-Instruct")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max_items", type=int, default=None)
    args = parser.parse_args()

    asyncio.run(
        caption_dataset(
            input_jsonl=args.input_jsonl,
            output_jsonl=args.output_jsonl,
            model=args.model,
            concurrency=args.concurrency,
            max_items=args.max_items,
        )
    )


if __name__ == "__main__":
    main()
