"""Synthesize high-craft 32x32 & 64x64 PixelCanvas scripts via OpenRouter (or OpenAI-compatible API).

Executes every script live in the restricted PixelCanvas sandbox, rejects broken or low-craft
outputs, tracks exact OpenRouter token usage for the competition writeup, and outputs Halo SFT
JSONL + strictly disjoint held-out eval prompts JSONL.

Usage:
    export OPENROUTER_API_KEY=...
    python -m pixel_inkling.canvas_synthesizer \
        --output_dir /mnt/halo/data/pixel_canvas_v1 \
        --model google/gemini-3.8-flash \
        --n_32 700 --n_64_sprites 180 --n_64_landscapes 120 \
        --concurrency 16 --push_to_hub thomasjvu/pixel-inkling-canvas-v1 --private
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_prompts import (
    CANVAS_SYSTEM_PROMPT,
    build_canvas_sft_messages,
    build_canvas_user_prompt,
    generate_prompt_bank,
)
from pixel_inkling.canvas_verifier import verify_canvas_script

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


async def synthesize_all(
    output_dir: Path,
    model: str,
    base_url: str,
    api_key_env: str,
    n_32: int,
    n_64_sprites: int,
    n_64_landscapes: int,
    eval_32: int,
    eval_64_sprites: int,
    eval_64_landscapes: int,
    concurrency: int,
    min_craft: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from openai import AsyncOpenAI  # noqa: PLC0415

    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing environment variable {api_key_env}")

    extra_headers = {}
    if "openrouter.ai" in base_url:
        extra_headers = {
            "HTTP-Referer": "https://github.com/thomasjvu/halo",
            "X-Title": "Pixel-Inkling Halo Competition",
        }
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers)

    train_prompts, eval_prompts = generate_prompt_bank(
        n_32=n_32,
        n_64_sprites=n_64_sprites,
        n_64_landscapes=n_64_landscapes,
        eval_32=eval_32,
        eval_64_sprites=eval_64_sprites,
        eval_64_landscapes=eval_64_landscapes,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_sft.jsonl"
    eval_path = output_dir / "eval_prompts.jsonl"

    # Write held-out eval prompts right away (no teacher generations leak into eval).
    with eval_path.open("w", encoding="utf-8") as f:
        for ep in eval_prompts:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # Resume support: load any previously synthesized valid records.
    done_ids: set[str] = set()
    kept_rows: list[dict[str, Any]] = []
    if train_path.exists():
        for ln in train_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_ids.add(rec["id"])
                kept_rows.append(rec)
        print(f"Resuming: {len(done_ids)} valid examples already in {train_path}", flush=True)

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    stats = {"requests": 0, "kept": len(kept_rows), "rejected": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}

    async def synth_one(item: dict[str, Any]) -> None:
        if item["id"] in done_ids:
            return
        w, h = int(item["width"]), int(item["height"])
        transparent = bool(item["transparent"])
        user_prompt = build_canvas_user_prompt(item["prompt"], w, h, transparent)

        for attempt in range(2):
            async with sem:
                try:
                    extra_body = {"reasoning": {"effort": "low"}} if "openrouter.ai" in base_url else None
                    resp = await client.chat.completions.create(
                        model=model,
                        max_tokens=4096,
                        temperature=0.7 if attempt == 0 else 0.5,
                        extra_body=extra_body,
                        messages=[
                            {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                    content = (resp.choices[0].message.content or "").strip()
                    if resp.usage:
                        stats["prompt_tokens"] += resp.usage.prompt_tokens or 0
                        stats["completion_tokens"] += resp.usage.completion_tokens or 0
                    stats["requests"] += 1
                except Exception as exc:
                    stats["errors"] += 1
                    if attempt == 1:
                        print(f"[err] {item['id']}: {exc}", flush=True)
                    await asyncio.sleep(1.5)
                    continue

            code = extract_python_code(content)
            _, metrics = verify_canvas_script(code, width=w, height=h, transparent=transparent)
            if metrics.exec_ok and metrics.craft_score >= min_craft:
                record = {
                    "id": item["id"],
                    "width": w,
                    "height": h,
                    "transparent": transparent,
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "code": code,
                    "op_count": metrics.op_count,
                    "palette_colors": metrics.palette_colors,
                    "craft_score": round(metrics.craft_score, 4),
                    "teacher_model": model,
                    "messages": build_canvas_sft_messages(item["prompt"], code, w, h, transparent),
                }
                async with write_lock:
                    with train_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    kept_rows.append(record)
                    stats["kept"] += 1
                    if stats["kept"] % 25 == 0:
                        print(f"[progress] kept={stats['kept']} reqs={stats['requests']} rej={stats['rejected']} err={stats['errors']}", flush=True)
                return
            stats["rejected"] += 1

    await asyncio.gather(*(synth_one(it) for it in train_prompts))
    (output_dir / "synthesis_stats.json").write_text(
        json.dumps({"model": model, "base_url": base_url, **stats}, indent=2),
        encoding="utf-8",
    )
    print(f"Synthesis complete: {json.dumps(stats, indent=2)}", flush=True)
    return kept_rows, eval_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize verified 32x32 + 64x64 PixelCanvas SFT dataset.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="google/gemini-3.8-flash")
    parser.add_argument("--base_url", type=str, default=OPENROUTER_BASE_URL)
    parser.add_argument("--api_key_env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--n_32", type=int, default=700)
    parser.add_argument("--n_64_sprites", type=int, default=180)
    parser.add_argument("--n_64_landscapes", type=int, default=120)
    parser.add_argument("--eval_32", type=int, default=25)
    parser.add_argument("--eval_64_sprites", type=int, default=15)
    parser.add_argument("--eval_64_landscapes", type=int, default=15)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--min_craft", type=float, default=0.72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", type=str, default="")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    kept_rows, eval_prompts = asyncio.run(
        synthesize_all(
            output_dir=args.output_dir,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            n_32=args.n_32,
            n_64_sprites=args.n_64_sprites,
            n_64_landscapes=args.n_64_landscapes,
            eval_32=args.eval_32,
            eval_64_sprites=args.eval_64_sprites,
            eval_64_landscapes=args.eval_64_landscapes,
            concurrency=args.concurrency,
            min_craft=args.min_craft,
            seed=args.seed,
        )
    )

    if args.push_to_hub and kept_rows:
        from datasets import Dataset, DatasetDict  # noqa: PLC0415

        def _norm_eval(e: dict[str, Any]) -> dict[str, Any]:
            return {
                "id": e["id"],
                "width": int(e["width"]),
                "height": int(e["height"]),
                "transparent": bool(e["transparent"]),
                "category": e["category"],
                "prompt": e["prompt"],
                "code": "",
                "op_count": 0,
                "palette_colors": 0,
                "craft_score": 0.0,
                "teacher_model": "",
                "messages": [],
            }

        dd = DatasetDict(
            {
                "train": Dataset.from_list(kept_rows),
                "eval": Dataset.from_list([_norm_eval(e) for e in eval_prompts]),
            }
        )
        dd.push_to_hub(args.push_to_hub, private=args.private)
        print(f"Pushed dataset to https://huggingface.co/datasets/{args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
