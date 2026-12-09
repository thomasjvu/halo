"""Synthesize high-craft 32x32 & 64x64 PixelCanvas scripts via OpenRouter multi-model round-robin.

Spreads requests across multiple frontier models behind OpenRouter's single API with per-model
RPM pacing + 429 exponential backoff, executes every script live in the PixelCanvas sandbox,
rejects broken or low-craft scripts, and saves resumable Halo SFT JSONL + held-out eval prompts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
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


class RateLimiter:
    """Simple async interval pacer ensuring at most `rpm` requests per minute per model."""

    def __init__(self, rpm: float) -> None:
        self.interval = 60.0 / max(1.0, rpm)
        self._lock = asyncio.Lock()
        self._next_time = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                await asyncio.sleep(self._next_time - now)
                now = time.monotonic()
            self._next_time = now + self.interval


async def synthesize_all(
    output_dir: Path,
    models: list[str],
    base_url: str,
    api_key_env: str,
    n_32: int,
    n_64_sprites: int,
    n_64_landscapes: int,
    eval_32: int,
    eval_64_sprites: int,
    eval_64_landscapes: int,
    rpm_per_model: float,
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

    with eval_path.open("w", encoding="utf-8") as f:
        for ep in eval_prompts:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    done_ids: set[str] = set()
    kept_rows: list[dict[str, Any]] = []
    if train_path.exists():
        for ln in train_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_ids.add(rec["id"])
                kept_rows.append(rec)
        print(f"Resuming: {len(done_ids)} valid examples already in {train_path}", flush=True)

    limiters = {m: RateLimiter(rpm_per_model) for m in models}
    sems = {m: asyncio.Semaphore(6) for m in models}
    write_lock = asyncio.Lock()
    stats: dict[str, Any] = {
        "models": models,
        "requests": 0,
        "kept": len(kept_rows),
        "rejected": 0,
        "errors": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "by_model": {m: 0 for m in models},
    }

    async def synth_one(idx: int, item: dict[str, Any]) -> None:
        if item["id"] in done_ids:
            return
        w, h = int(item["width"]), int(item["height"])
        transparent = bool(item["transparent"])
        user_prompt = build_canvas_user_prompt(item["prompt"], w, h, transparent)

        for attempt in range(4):
            model = models[(idx + attempt) % len(models)]
            async with sems[model]:
                await limiters[model].acquire()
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
                    err_str = str(exc)
                    if "429" in err_str:
                        await asyncio.sleep(4.0 * (attempt + 1))
                    elif "402" in err_str or "Insufficient" in err_str:
                        print(f"[budget] Stopped on {item['id']}: {exc}", flush=True)
                        return
                    else:
                        if attempt == 3:
                            print(f"[err] {item['id']} ({model}): {exc}", flush=True)
                        await asyncio.sleep(2.0)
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
                    stats["by_model"][model] += 1
                    if stats["kept"] % 25 == 0:
                        print(
                            f"[progress] kept={stats['kept']} reqs={stats['requests']} "
                            f"rej={stats['rejected']} err={stats['errors']} by_model={stats['by_model']}",
                            flush=True,
                        )
                return
            stats["rejected"] += 1

    await asyncio.gather(*(synth_one(i, it) for i, it in enumerate(train_prompts)))
    (output_dir / "synthesis_stats.json").write_text(
        json.dumps({"base_url": base_url, **stats}, indent=2),
        encoding="utf-8",
    )
    print(f"Synthesis complete: {json.dumps(stats, indent=2)}", flush=True)
    return kept_rows, eval_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize verified 32x32 + 64x64 PixelCanvas SFT dataset.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        type=str,
        default="google/gemini-3.8-flash,google/gemini-3.7-flash,google/gemini-3.6-flash,openai/gpt-5.6-luna-pro",
        help="Comma-separated OpenRouter models for multi-teacher round-robin synthesis",
    )
    parser.add_argument("--base_url", type=str, default=OPENROUTER_BASE_URL)
    parser.add_argument("--api_key_env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--n_32", type=int, default=750)
    parser.add_argument("--n_64_sprites", type=int, default=275)
    parser.add_argument("--n_64_landscapes", type=int, default=225)
    parser.add_argument("--eval_32", type=int, default=25)
    parser.add_argument("--eval_64_sprites", type=int, default=15)
    parser.add_argument("--eval_64_landscapes", type=int, default=15)
    parser.add_argument("--rpm_per_model", type=float, default=16.0)
    parser.add_argument("--min_craft", type=float, default=0.78)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", type=str, default="")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    kept_rows, eval_prompts = asyncio.run(
        synthesize_all(
            output_dir=args.output_dir,
            models=models,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            n_32=args.n_32,
            n_64_sprites=args.n_64_sprites,
            n_64_landscapes=args.n_64_landscapes,
            eval_32=args.eval_32,
            eval_64_sprites=args.eval_64_sprites,
            eval_64_landscapes=args.eval_64_landscapes,
            rpm_per_model=args.rpm_per_model,
            min_craft=args.min_craft,
            seed=args.seed,
        )
    )

    if args.push_to_hub and kept_rows:
        from datasets import Dataset, DatasetDict  # noqa: PLC0415

        train_ds = Dataset.from_list(kept_rows)

        def _norm_eval(e: dict[str, Any]) -> dict[str, Any]:
            w, h, tr = int(e["width"]), int(e["height"]), bool(e["transparent"])
            return {
                "id": e["id"],
                "width": w,
                "height": h,
                "transparent": tr,
                "category": e["category"],
                "prompt": e["prompt"],
                "code": "",
                "op_count": 0,
                "palette_colors": 0,
                "craft_score": 0.0,
                "teacher_model": "",
                "messages": [
                    {"role": "system", "content": CANVAS_SYSTEM_PROMPT},
                    {"role": "user", "content": build_canvas_user_prompt(e["prompt"], w, h, tr)},
                ],
            }

        eval_ds = Dataset.from_list([_norm_eval(e) for e in eval_prompts], features=train_ds.features)
        dd = DatasetDict({"train": train_ds, "eval": eval_ds})
        dd.push_to_hub(args.push_to_hub, private=args.private)
        print(f"Pushed dataset to https://huggingface.co/datasets/{args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
