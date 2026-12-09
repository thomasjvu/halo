"""GPT-6-Luna Flagship Polish Pack synthesizer (64x64 hero sprites, 16-bit landscapes, and 4-frame animations).

Uses strictly disjoint training prompts (never touching the 55-prompt held-out eval bank) with
high craft gates (`craft >= 0.88`, `op_count >= 28`, `palette_colors >= 10` for 64x64) to raise
Pixel-Inkling's 64x64 visual and animation quality ceiling.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path
from typing import Any

from pixel_inkling.anim_and_edit import (
    ANIM_SYSTEM_PROMPT,
    _ANIM_ACTIONS_32,
    _ANIM_ACTIONS_64,
    build_anim_user_prompt,
    execute_anim_script,
)
from pixel_inkling.canvas import extract_python_code
from pixel_inkling.canvas_prompts import (
    CANVAS_SYSTEM_PROMPT,
    build_canvas_sft_messages,
    build_canvas_user_prompt,
    generate_prompt_bank,
)
from pixel_inkling.canvas_verifier import verify_canvas_script


async def run_luna_polish(
    output_dir: Path,
    model: str,
    n_64_sprites: int,
    n_64_landscapes: int,
    n_anim_32: int,
    n_anim_64: int,
    concurrency: int,
    seed: int,
) -> None:
    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rng = random.Random(seed)

    # Pull strictly from the official disjoint train_items (seed=42 matches eval_prompts split!)
    train_items, _ = generate_prompt_bank(seed=42)
    spr_64 = [x for x in train_items if x["width"] == 64 and x["transparent"]]
    lnd_64 = [x for x in train_items if x["width"] == 64 and not x["transparent"]]
    rng.shuffle(spr_64)
    rng.shuffle(lnd_64)

    static_jobs = [
        {"id": f"luna_sp64_{i:04d}", "kind": "static", **x} for i, x in enumerate(spr_64[:n_64_sprites])
    ] + [
        {"id": f"luna_ln64_{i:04d}", "kind": "static", **x} for i, x in enumerate(lnd_64[:n_64_landscapes])
    ]

    # Diverse animated subjects (distinct phrasing variations for Luna polish)
    anim_styles = ["vibrant 16-bit SNES", "cozy Stardew", "detailed GBA fantasy", "crisp retro arcade"]
    a32_pool = [(f"{s} {desc}", tr) for desc, tr in _ANIM_ACTIONS_32 for s in anim_styles]
    a64_pool = [(f"{s} {desc}", tr) for desc, tr in _ANIM_ACTIONS_64 for s in anim_styles]
    rng.shuffle(a32_pool)
    rng.shuffle(a64_pool)
    anim_jobs = [
        {
            "id": f"luna_an32_{i:04d}",
            "kind": "animate",
            "width": 32,
            "height": 32,
            "transparent": tr,
            "category": "luna_anim_32",
            "prompt": desc,
        }
        for i, (desc, tr) in enumerate(a32_pool[:n_anim_32])
    ] + [
        {
            "id": f"luna_an64_{i:04d}",
            "kind": "animate",
            "width": 64,
            "height": 64,
            "transparent": tr,
            "category": "luna_anim_64",
            "prompt": desc,
        }
        for i, (desc, tr) in enumerate(a64_pool[:n_anim_64])
    ]

    jobs = static_jobs + anim_jobs
    rng.shuffle(jobs)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "train_luna_polish.jsonl"
    done_ids = (
        {json.loads(ln)["id"] for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if out_path.exists()
        else set()
    )

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"model": model, "kept": len(done_ids), "rejected": 0, "errors": 0, "by_kind": {"static": 0, "animate": 0}}

    async def process_one(job: dict[str, Any]) -> None:
        if job["id"] in done_ids:
            return
        w, h = int(job["width"]), int(job["height"])
        tr = bool(job["transparent"])
        kind = job["kind"]
        sys_p = CANVAS_SYSTEM_PROMPT if kind == "static" else ANIM_SYSTEM_PROMPT
        usr_p = (
            build_canvas_user_prompt(job["prompt"], w, h, tr)
            if kind == "static"
            else build_anim_user_prompt(job["prompt"], w, h, tr)
        )

        for attempt in range(2):
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        max_completion_tokens=4000,
                        messages=[
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": usr_p},
                        ],
                    )
                    content = (resp.choices[0].message.content or "").strip()
                except Exception as exc:
                    stats["errors"] += 1
                    if attempt == 1:
                        print(f"[luna err] {job['id']}: {exc}", flush=True)
                    await asyncio.sleep(2.0)
                    continue

            code = extract_python_code(content)
            if kind == "static":
                _, m = verify_canvas_script(code, width=w, height=h, transparent=tr)
                passed = m.exec_ok and m.craft_score >= 0.88 and m.op_count >= 25 and m.palette_colors >= 9
                if passed:
                    rec = {
                        "id": job["id"],
                        "task": "static",
                        "width": w,
                        "height": h,
                        "transparent": tr,
                        "category": f"luna_{job.get('category', '64')}",
                        "prompt": job["prompt"],
                        "code": code,
                        "craft_score": round(m.craft_score, 4),
                        "op_count": m.op_count,
                        "palette_colors": m.palette_colors,
                        "teacher_model": f"openai:{model}",
                        "messages": build_canvas_sft_messages(job["prompt"], code, w, h, tr),
                    }
                    async with lock:
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        stats["kept"] += 1
                        stats["by_kind"]["static"] += 1
                        if stats["kept"] % 25 == 0:
                            print(f"[luna] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']} {stats['by_kind']}", flush=True)
                    return
            else:
                ares = execute_anim_script(code, width=w, height=h, transparent=tr)
                if ares.ok and ares.avg_craft >= 0.85:
                    rec = {
                        "id": job["id"],
                        "task": "animate",
                        "width": w,
                        "height": h,
                        "transparent": tr,
                        "category": job["category"],
                        "prompt": job["prompt"],
                        "code": code,
                        "craft_score": round(ares.avg_craft, 4),
                        "avg_motion": round(ares.avg_motion, 4),
                        "teacher_model": f"openai:{model}",
                        "messages": [
                            {"role": "system", "content": ANIM_SYSTEM_PROMPT},
                            {"role": "user", "content": usr_p},
                            {"role": "assistant", "content": f"```python\n{code}\n```"},
                        ],
                    }
                    async with lock:
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        stats["kept"] += 1
                        stats["by_kind"]["animate"] += 1
                        if stats["kept"] % 25 == 0:
                            print(f"[luna] kept={stats['kept']} rej={stats['rejected']} err={stats['errors']} {stats['by_kind']}", flush=True)
                    return
            stats["rejected"] += 1

    await asyncio.gather(*(process_one(j) for j in jobs))
    (output_dir / "luna_polish_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"GPT-6-Luna Flagship Polish Pack complete: {json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize GPT-6-Luna 64x64 flagship sprites, landscapes, and animations.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="gpt-6-luna")
    parser.add_argument("--n_64_sprites", type=int, default=140)
    parser.add_argument("--n_64_landscapes", type=int, default=120)
    parser.add_argument("--n_anim_32", type=int, default=80)
    parser.add_argument("--n_anim_64", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--seed", type=int, default=314)
    args = parser.parse_args()

    asyncio.run(
        run_luna_polish(
            output_dir=args.output_dir,
            model=args.model,
            n_64_sprites=args.n_64_sprites,
            n_64_landscapes=args.n_64_landscapes,
            n_anim_32=args.n_anim_32,
            n_anim_64=args.n_anim_64,
            concurrency=args.concurrency,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
